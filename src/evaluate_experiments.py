from pathlib import Path
from collections import defaultdict
from contextlib import redirect_stdout
import csv
import gc
import io
import json
import time

import cv2
import numpy as np
import torch

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from detector import Detector, CONFIGURATIONS, PROMPTS

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets/obstacle_v1"
RESULTS = ROOT / "results"
OUTPUT = ROOT / "runs/formal_evaluation"

OUTPUT.mkdir(parents=True, exist_ok=True)

EXPERIMENTS = [
    "B1", "B2", "P1", "P2",
    "W1", "W2", "W3", "W4"
]

CLASS_NAMES = {
    1: "pedestrian",
    2: "obstacle"
}

AP_CONFIDENCE = 0.001
REPORT_CONFIDENCE = 0.25
NMS_IOU = 0.7

DEVICE = 0

# =====================================
# 1. BUILD COCO GROUND TRUTH
# =====================================

def build_ground_truth():

    print("=== BUILDING EVALUATION GROUND TRUTH ===")

    with (RESULTS / "dataset_manifest.csv").open(
        "r", encoding="utf-8"
    ) as f:
        rows = [
            row for row in csv.DictReader(f)
            if row["split"] == "val"
        ]

    assert len(rows) == 1537

    images = []
    annotations = []
    records = []
    groups = defaultdict(list)

    for image_id, row in enumerate(rows, 1):

        image_path = ROOT / row["yolo_image"]

        frame = cv2.imread(str(image_path))

        assert frame is not None, image_path

        height, width = frame.shape[:2]

        images.append({
            "id": image_id,
            "file_name": row["yolo_image"],
            "width": width,
            "height": height
        })

        records.append({
            "id": image_id,
            "path": str(image_path),
            "condition": row["condition"],
            "width": width,
            "height": height
        })

        groups[row["condition"]].append(image_id)

        label_path = (
            DATASET / "labels/val" /
            (image_path.stem + ".txt")
        )

        for line in label_path.read_text(
            encoding="utf-8"
        ).splitlines():

            cls, x, y, w, h = map(
                float, line.split()
            )

            box_width = w * width
            box_height = h * height

            annotations.append({
                "id": len(annotations) + 1,
                "image_id": image_id,
                "category_id": int(cls) + 1,
                "bbox": [
                    (x - w / 2) * width,
                    (y - h / 2) * height,
                    box_width,
                    box_height
                ],
                "area": box_width * box_height,
                "iscrowd": 0
            })

    dataset = {
        "info": {
            "description": "ENGR4170 held-out evaluation"
        },
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": [
            {"id": key, "name": name}
            for key, name in CLASS_NAMES.items()
        ]
    }

    assert len(annotations) == 7972

    gt_path = OUTPUT / "ground_truth.json"

    gt_path.write_text(
        json.dumps(dataset),
        encoding="utf-8"
    )

    print("Evaluation images:", len(images))
    print("Ground-truth objects:", len(annotations))

    for condition, ids in sorted(groups.items()):
        print(f"  {condition}: {len(ids)}")

    return COCO(str(gt_path)), records, groups


# =====================================
# 2. COMPUTE EVALUATION METRICS
# =====================================

def valid_mean(values):

    values = values[values >= 0]

    return (
        float(values.mean())
        if values.size else None
    )


def fixed_threshold_metrics(entries):

    tp = 0
    fp = 0
    ground_truth = 0

    for entry in entries:

        scores = np.asarray(
            entry["dtScores"]
        )

        matches = np.asarray(
            entry["dtMatches"][0]
        )

        ignored = np.asarray(
            entry["dtIgnore"][0],
            dtype=bool
        )

        accepted = (
            (scores >= REPORT_CONFIDENCE)
            & ~ignored
        )

        tp += int(np.sum(
            accepted & (matches > 0)
        ))

        fp += int(np.sum(
            accepted & (matches == 0)
        ))

        ground_truth += int(np.sum(
            np.asarray(entry["gtIgnore"]) == 0
        ))

    fn = ground_truth - tp

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / ground_truth if ground_truth else 0.0

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn
    }


def evaluate_predictions(gt, dt, image_ids):

    evaluator = COCOeval(gt, dt, "bbox")

    evaluator.params.imgIds = image_ids
    evaluator.params.catIds = [1, 2]

    # Suppress repetitive COCO console output.
    with redirect_stdout(io.StringIO()):

        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()

    entries = [
        entry for entry in evaluator.evalImgs
        if entry is not None
        and entry["aRng"] == evaluator.params.areaRng[0]
    ]

    overall = fixed_threshold_metrics(entries)

    overall.update({
        "images": len(image_ids),
        "map50": float(evaluator.stats[1]),
        "map50_95": float(evaluator.stats[0]),
        "ar100": float(evaluator.stats[8])
    })

    precision_array = evaluator.eval["precision"]

    per_class = {}

    for index, category_id in enumerate(
        evaluator.params.catIds
    ):

        class_entries = [
            entry for entry in entries
            if entry["category_id"] == category_id
        ]

        metrics = fixed_threshold_metrics(
            class_entries
        )

        metrics["ap50"] = valid_mean(
            precision_array[0, :, index, 0, -1]
        )

        metrics["ap50_95"] = valid_mean(
            precision_array[:, :, index, 0, -1]
        )

        per_class[CLASS_NAMES[category_id]] = metrics

    overall["per_class"] = per_class

    return overall


# =====================================
# 3. RUN INDIVIDUAL EXPERIMENT
# =====================================

def evaluate_experiment(
    experiment_id, gt, records, groups
):

    print("\n" + "=" * 60)
    print("EVALUATING:", experiment_id)
    print("=" * 60, flush=True)

    detector = Detector(
        experiment_id,
        device=DEVICE
    )

    predictions = []
    latencies = []

    warmup = cv2.imread(records[0]["path"])

    for _ in range(3):
        detector.predict(
            warmup,
            confidence=AP_CONFIDENCE,
            iou=NMS_IOU
        )

    torch.cuda.synchronize(DEVICE)

    start = time.perf_counter()

    for index, record in enumerate(records, 1):

        frame = cv2.imread(record["path"])

        assert frame is not None, record["path"]

        torch.cuda.synchronize(DEVICE)

        inference_start = time.perf_counter()

        detections = detector.predict(
            frame,
            confidence=AP_CONFIDENCE,
            iou=NMS_IOU
        )

        torch.cuda.synchronize(DEVICE)

        latencies.append(
            (time.perf_counter() - inference_start)
            * 1000
        )

        for detection in detections:

            x1, y1, x2, y2 = detection.bbox

            if x2 <= x1 or y2 <= y1:
                continue

            predictions.append({
                "image_id": record["id"],
                "category_id": detection.class_id + 1,
                "bbox": [
                    float(x1),
                    float(y1),
                    float(x2 - x1),
                    float(y2 - y1)
                ],
                "score": detection.confidence
            })

        if index % 200 == 0 or index == len(records):

            print(
                f"  Images: {index:,}/{len(records):,}",
                flush=True
            )

    prediction_path = (
        OUTPUT / f"{experiment_id}_predictions.json"
    )

    prediction_path.write_text(
        json.dumps(predictions),
        encoding="utf-8"
    )

    # =====================================
    # 4. OVERALL AND ENVIRONMENTAL METRICS
    # =====================================

    if predictions:
        dt = gt.loadRes(predictions)
    else:
        dt = COCO()
        dt.dataset = {
            "images": gt.dataset["images"],
            "categories": gt.dataset["categories"],
            "annotations": []
        }
        dt.createIndex()

    overall = evaluate_predictions(
        gt, dt, [row["id"] for row in records]
    )

    environmental = {}

    for condition, ids in sorted(groups.items()):

        environmental[condition] = (
            evaluate_predictions(gt, dt, ids)
        )

    mean_latency = float(np.mean(latencies))

    method, image_size = CONFIGURATIONS[experiment_id]

    report = {
        "experiment_id": experiment_id,
        "method": method,
        "input_resolution": image_size,
        "evaluation_split": "held_out_test",
        "evaluation_images": len(records),
        "gpu": torch.cuda.get_device_name(DEVICE),
        "ap_confidence_threshold": AP_CONFIDENCE,
        "report_confidence_threshold": REPORT_CONFIDENCE,
        "matching_iou": 0.5,
        "nms_iou": NMS_IOU,
        "prompts": PROMPTS if method == "prompt" else None,
        "overall": overall,
        "environmental": environmental,
        "mean_latency_ms": mean_latency,
        "p95_latency_ms": float(
            np.percentile(latencies, 95)
        ),
        "inference_throughput_fps": (
            1000 / mean_latency
        ),
        "evaluation_duration_seconds": (
            time.perf_counter() - start
        )
    }

    result_dir = RESULTS / experiment_id

    result_dir.mkdir(
        parents=True, exist_ok=True
    )

    report_path = (
        result_dir / "heldout_metrics.json"
    )

    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\n--- HELD-OUT RESULTS ---")

    for key in [
        "precision", "recall", "f1",
        "map50", "map50_95"
    ]:

        print(
            f"{key:<15}: "
            f"{overall[key] * 100:.2f}%"
        )

    print(
        "Mean latency:",
        round(mean_latency, 2),
        "ms"
    )

    print(
        "P95 latency:",
        round(report["p95_latency_ms"], 2),
        "ms"
    )

    print("Saved:", report_path)
    print(f"EXPERIMENT {experiment_id} EVALUATION PASSED")

    del detector, dt
    gc.collect()
    torch.cuda.empty_cache()

    return report


# =====================================
# 5. EXECUTE ALL EIGHT CONFIGURATIONS
# =====================================

def main():

    assert torch.cuda.is_available()

    print("GPU:", torch.cuda.get_device_name(DEVICE))

    gt, records, groups = build_ground_truth()

    reports = []

    for experiment_id in EXPERIMENTS:

        report = evaluate_experiment(
            experiment_id,
            gt, records, groups
        )

        reports.append(report)

    # =====================================
    # 6. SAVE COMPARISON REPORTS
    # =====================================

    summary = []

    for report in reports:

        metrics = report["overall"]

        summary.append({
            "experiment": report["experiment_id"],
            "method": report["method"],
            "input_resolution": report["input_resolution"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "map50": metrics["map50"],
            "map50_95": metrics["map50_95"],
            "latency_ms": report["mean_latency_ms"],
            "throughput_fps": report[
                "inference_throughput_fps"
            ]
        })

    summary_path = RESULTS / "experiment_summary.csv"

    with summary_path.open(
        "w", encoding="utf-8", newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(summary[0])
        )

        writer.writeheader()
        writer.writerows(summary)

    environmental_path = (
        RESULTS / "environmental_comparison.csv"
    )

    with environmental_path.open(
        "w", encoding="utf-8", newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "experiment", "condition", "images",
            "precision", "recall", "f1",
            "map50", "map50_95"
        ])

        for report in reports:

            for condition, metrics in sorted(
                report["environmental"].items()
            ):

                writer.writerow([
                    report["experiment_id"],
                    condition,
                    metrics["images"],
                    metrics["precision"],
                    metrics["recall"],
                    metrics["f1"],
                    metrics["map50"],
                    metrics["map50_95"]
                ])

    print("\n=== FINAL EXPERIMENT COMPARISON ===")

    print(
        f"{'ID':<5}{'Precision':>12}"
        f"{'Recall':>12}{'F1':>12}"
        f"{'mAP50':>12}{'mAP50-95':>12}"
        f"{'Latency':>12}"
    )

    for row in summary:

        print(
            f"{row['experiment']:<5}"
            f"{row['precision']:>11.2%} "
            f"{row['recall']:>11.2%} "
            f"{row['f1']:>11.2%} "
            f"{row['map50']:>11.2%} "
            f"{row['map50_95']:>11.2%} "
            f"{row['latency_ms']:>9.2f} ms"
        )

    print("\nSummary:", summary_path)
    print("Environmental results:", environmental_path)

    print("\nALL EIGHT EXPERIMENT EVALUATIONS PASSED")


if __name__ == "__main__":
    main()
