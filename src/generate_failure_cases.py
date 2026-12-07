from pathlib import Path
from collections import defaultdict
import csv
import json

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVALUATION = ROOT / "runs/formal_evaluation"
OUTPUT = ROOT / "runs/failure_cases"

OUTPUT.mkdir(parents=True, exist_ok=True)

CONFIDENCE = 0.25
IOU_THRESHOLD = 0.50

CLASSES = {
    1: "Pedestrian",
    2: "Obstacle"
}

COLORS = {
    "TP": (80, 210, 80),
    "FP": (0, 165, 255),
    "FN": (60, 60, 255)
}


def load_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def iou(a, b):

    ax, ay, aw, ah = a
    bx, by, bw, bh = b

    intersection = (
        max(0, min(ax + aw, bx + bw) - max(ax, bx))
        * max(0, min(ay + ah, by + bh) - max(ay, by))
    )

    union = aw * ah + bw * bh - intersection

    return intersection / union if union > 0 else 0


def match_objects(ground_truth, predictions):

    matched = set()

    tp = []
    fp = []

    for category in CLASSES:

        candidates = sorted(
            [
                p for p in predictions
                if p["score"] >= CONFIDENCE
                and p["category_id"] == category
            ],
            key=lambda p: p["score"],
            reverse=True
        )[:100]

        for prediction in candidates:

            best = None
            best_iou = IOU_THRESHOLD

            for target in ground_truth:

                if target["id"] in matched:
                    continue

                if target["category_id"] != category:
                    continue

                overlap = iou(
                    prediction["bbox"],
                    target["bbox"]
                )

                if overlap >= best_iou:
                    best = target
                    best_iou = overlap

            if best is None:
                fp.append(prediction)
            else:
                matched.add(best["id"])
                tp.append(prediction)

    fn = [
        target for target in ground_truth
        if target["id"] not in matched
    ]

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "matched_ids": matched
    }


def draw_panel(frame, matches, experiment):

    height, width = frame.shape[:2]

    scale = min(840 / width, 480 / height)

    resized = cv2.resize(
        frame,
        (
            max(1, round(width * scale)),
            max(1, round(height * scale))
        )
    )

    for kind in ("TP", "FP", "FN"):

        for obj in matches[kind]:

            x, y, w, h = obj["bbox"]

            x1 = round(x * scale)
            y1 = round(y * scale)
            x2 = round((x + w) * scale)
            y2 = round((y + h) * scale)

            color = COLORS[kind]

            cv2.rectangle(
                resized,
                (x1, y1), (x2, y2),
                color, 2
            )

            label = (
                f"{kind}: "
                f"{CLASSES[obj['category_id']]}"
            )

            if "score" in obj:
                label += f" {obj['score']:.0%}"

            cv2.putText(
                resized, label,
                (max(0, x1), max(15, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42, color, 1, cv2.LINE_AA
            )

    panel = np.full(
        (540, 860, 3), (37, 27, 21),
        dtype=np.uint8
    )

    h, w = resized.shape[:2]
    x = (860 - w) // 2
    y = 45 + (480 - h) // 2

    panel[y:y+h, x:x+w] = resized

    title = (
        f"{experiment} | "
        f"TP: {len(matches['TP'])} | "
        f"FP: {len(matches['FP'])} | "
        f"FN: {len(matches['FN'])}"
    )

    cv2.putText(
        panel, title, (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8, (240, 240, 240), 2
    )

    return panel


def main():

    ground_truth = load_json(
        EVALUATION / "ground_truth.json"
    )

    targets = defaultdict(list)

    for annotation in ground_truth["annotations"]:
        targets[annotation["image_id"]].append(annotation)

    predictions = {}

    for exp in ("B2", "W2"):

        grouped = defaultdict(list)

        for prediction in load_json(
            EVALUATION / f"{exp}_predictions.json"
        ):
            grouped[prediction["image_id"]].append(
                prediction
            )

        predictions[exp] = grouped

    with (ROOT / "results/dataset_manifest.csv").open(
        encoding="utf-8-sig", newline=""
    ) as file:

        conditions = {
            Path(row["yolo_image"]).as_posix():
                row["condition"]
            for row in csv.DictReader(file)
            if row["split"] == "val"
        }

    candidates = defaultdict(list)

    for image in ground_truth["images"]:

        image_id = image["id"]

        condition = conditions[
            Path(image["file_name"]).as_posix()
        ]

        gt = targets[image_id]

        b2 = match_objects(
            gt, predictions["B2"][image_id]
        )

        w2 = match_objects(
            gt, predictions["W2"][image_id]
        )

        recovered = len(
            w2["matched_ids"] - b2["matched_ids"]
        )

        lost = len(
            b2["matched_ids"] - w2["matched_ids"]
        )

        errors = (
            len(b2["FP"]) + len(b2["FN"])
            + len(w2["FP"]) + len(w2["FN"])
        )

        if errors == 0:
            continue

        # Prefer visually interpretable scenes.
        readable = (
            len(gt) <= 15
            and len(b2["TP"]) + len(b2["FP"]) <= 20
            and len(w2["TP"]) + len(w2["FP"]) <= 20
        )

        candidates[condition].append({
            "image": image,
            "B2": b2,
            "W2": w2,
            "recovered": recovered,
            "lost": lost,
            "errors": errors,
            "readable": readable
        })

    summary = []

    print("=== REPRESENTATIVE FAILURE CASES ===")

    for index, condition in enumerate([
        "mixed", "normal", "fog",
        "night", "rain", "snow"
    ], 1):

        options = candidates[condition]

        assert options, f"No candidates: {condition}"

        # Include cases where fine-tuning helps
        # and cases where it makes detection worse.
        def rank(case):

            if condition in ("mixed", "rain"):
                priority = case["lost"]
            else:
                priority = case["recovered"]

            return (
                case["readable"],
                priority,
                case["recovered"] + case["lost"],
                min(case["errors"], 10),
                -case["image"]["id"]
            )

        selected = max(options, key=rank)

        image = selected["image"]

        frame = cv2.imread(
            str(ROOT / image["file_name"])
        )

        assert frame is not None

        left = draw_panel(
            frame, selected["B2"], "B2 - Pretrained"
        )

        right = draw_panel(
            frame, selected["W2"], "W2 - Fine-tuned"
        )

        comparison = np.hstack([left, right])

        footer = np.full(
            (55, comparison.shape[1], 3),
            (37, 27, 21), dtype=np.uint8
        )

        cv2.putText(
            footer,
            f"Case {index}: {condition.upper()}",
            (15, 33),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (240, 240, 240), 2
        )

        for x, kind, name in [
            (550, "TP", "Correct detection"),
            (920, "FP", "False positive"),
            (1250, "FN", "Missed ground truth")
        ]:

            cv2.putText(
                footer, name, (x, 33),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65, COLORS[kind], 2
            )

        comparison = np.vstack([
            comparison, footer
        ])

        output = OUTPUT / (
            f"case_{index:02d}_{condition}.jpg"
        )

        assert cv2.imwrite(str(output), comparison)

        record = {
            "case": index,
            "condition": condition,
            "image_id": image["id"],
            "source_image": image["file_name"],
            "comparison_image": (
                output.relative_to(ROOT).as_posix()
            ),
            "recovered_by_W2": selected["recovered"],
            "lost_by_W2": selected["lost"]
        }

        for exp in ("B2", "W2"):

            record[exp] = {
                kind: len(selected[exp][kind])
                for kind in ("TP", "FP", "FN")
            }

        summary.append(record)

        print(
            f"\nCase {index}: {condition.upper()}"
        )

        print("  B2:", record["B2"])
        print("  W2:", record["W2"])

        print(
            "  Recovered by W2:",
            record["recovered_by_W2"]
        )

        print(
            "  Lost by W2:",
            record["lost_by_W2"]
        )

        print("  Saved:", output.name)

    (OUTPUT / "index.json").write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8"
    )

    print("\nSIX FAILURE CASE CANDIDATES GENERATED")


if __name__ == "__main__":
    main()
