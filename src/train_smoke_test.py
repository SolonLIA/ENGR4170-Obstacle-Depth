from pathlib import Path
from collections import defaultdict
import csv
import random
import math
import time
import yaml
import torch

from ultralytics import YOLOWorld

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets/obstacle_v1"
WEIGHTS = ROOT / "models/pretrained/yolov8s-worldv2.pt"
SMOKE = ROOT / "runs/training_smoke"
SEED = 42


def main():

    SMOKE.mkdir(parents=True, exist_ok=True)

    assert torch.cuda.is_available()
    assert WEIGHTS.is_file()

    rng = random.Random(SEED)

    # =====================================
    # 1. TEMPORARY DATASET SUBSETS
    # =====================================

    print("=== TRAINING SMOKE TEST ===")

    with (ROOT / "results/dataset_manifest.csv").open(
        "r", encoding="utf-8"
    ) as f:

        records = [
            row for row in csv.DictReader(f)
            if row["split"] == "train"
        ]

    groups = defaultdict(list)

    for row in records:
        groups[row["condition"]].append(row)

    train_rows = []
    val_rows = []

    # Include all environmental conditions.
    for condition, rows in sorted(groups.items()):

        rng.shuffle(rows)

        n_train = 36 if condition == "mixed" else 12
        n_val = 12 if condition == "mixed" else 4

        assert len(rows) >= n_train + n_val

        train_rows.extend(rows[:n_train])

        val_rows.extend(
            rows[n_train:n_train + n_val]
        )

    train_paths = [
        (ROOT / row["yolo_image"]).resolve()
        for row in train_rows
    ]

    val_paths = [
        (ROOT / row["yolo_image"]).resolve()
        for row in val_rows
    ]

    assert len(train_paths) == 96
    assert len(val_paths) == 32

    assert not set(train_paths) & set(val_paths)

    assert all(
        path.is_file()
        for path in train_paths + val_paths
    )

    train_list = SMOKE / "train.txt"
    val_list = SMOKE / "val.txt"

    train_list.write_text(
        "\n".join(p.as_posix() for p in train_paths),
        encoding="utf-8"
    )

    val_list.write_text(
        "\n".join(p.as_posix() for p in val_paths),
        encoding="utf-8"
    )

    config = {
        "path": DATASET.as_posix(),
        "train": train_list.as_posix(),
        "val": val_list.as_posix(),
        "nc": 2,
        "names": {
            0: "pedestrian",
            1: "obstacle"
        }
    }

    yaml_path = SMOKE / "smoke_data.yaml"

    with yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    print("Training images:", len(train_paths))
    print("Validation images:", len(val_paths))
    print("Image overlap: 0")
    print("GPU:", torch.cuda.get_device_name(0))

    # =====================================
    # 2. LOAD PRETRAINED MODEL
    # =====================================

    print("\n=== LOADING PRETRAINED MODEL ===")

    model = YOLOWorld(str(WEIGHTS))

    model.info()

    # Preserve one pretrained convolution tensor
    # for comparison after fine-tuning.

    parameter_name, parameter = next(
        (name, param)
        for name, param in model.model.named_parameters()
        if param.ndim == 4 and param.is_floating_point()
    )

    original_parameter = (
        parameter.detach().float().cpu().clone()
    )

    print("Reference parameter:", parameter_name)

    # =====================================
    # 3. ONE-EPOCH FINE-TUNING
    # =====================================

    print("\n=== STARTING WEIGHT FINE-TUNING ===")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    metrics = model.train(
        data=str(yaml_path),
        epochs=1,
        imgsz=640,
        batch=8,
        device=0,
        workers=0,
        optimizer="AdamW",
        lr0=0.0005,
        lrf=1.0,
        nbs=8,
        warmup_epochs=0.0,
        weight_decay=0.0005,
        amp=False,
        cache=False,
        seed=SEED,
        deterministic=True,
        pretrained=True,
        resume=False,
        val=True,
        save=True,
        plots=True,
        project=str(SMOKE),
        name="fine_tune",
        exist_ok=True
    )

    elapsed = time.perf_counter() - start

    peak_vram = (
        torch.cuda.max_memory_allocated() / 1024**3
    )

    print("\n=== TRAINING SUMMARY ===")

    print("Elapsed time:", round(elapsed, 2), "seconds")
    print("Peak allocated VRAM:", round(peak_vram, 2), "GiB")

    for key, value in metrics.results_dict.items():

        value = float(value)

        assert math.isfinite(value), (
            f"Non-finite metric: {key}"
        )

        print(f"{key}: {value:.5f}")

    # =====================================
    # 4. CHECK SAVED WEIGHTS
    # =====================================

    run_dir = SMOKE / "fine_tune"

    best = run_dir / "weights/best.pt"
    last = run_dir / "weights/last.pt"

    assert best.is_file(), "best.pt missing"
    assert last.is_file(), "last.pt missing"

    print("\n=== CHECKPOINT VERIFICATION ===")

    for path in [best, last]:
        print(
            path.name,
            round(path.stat().st_size / 1024**2, 2),
            "MiB"
        )

    # =====================================
    # 5. RELOAD TRAINED MODEL
    # =====================================

    print("\n=== RELOADING FINE-TUNED MODEL ===")

    trained_model = YOLOWorld(str(best))

    print("Trained classes:", trained_model.names)

    assert len(trained_model.names) == 2

    trained_parameters = dict(
        trained_model.model.named_parameters()
    )

    updated_parameter = (
        trained_parameters[parameter_name]
        .detach().float().cpu()
    )

    difference = (
        updated_parameter - original_parameter
    ).abs()

    print(
        "Mean absolute weight change:",
        difference.mean().item()
    )

    print(
        "Maximum absolute weight change:",
        difference.max().item()
    )

    print(
        "Parameter elements changed:",
        torch.count_nonzero(difference).item()
    )

    # =====================================
    # 6. POST-TRAINING GPU INFERENCE
    # =====================================

    print("\n=== FINE-TUNED MODEL INFERENCE ===")

    results = trained_model.predict(
        source=str(val_paths[0]),
        imgsz=640,
        device=0,
        conf=0.25,
        save=True,
        project=str(SMOKE),
        name="inference",
        exist_ok=True
    )

    print("Detections:", len(results[0].boxes))

    print(
        "Inference latency:",
        results[0].speed["inference"],
        "ms"
    )

    print("\n=====================================")
    print("WEIGHT FINE-TUNING SMOKE TEST PASSED")
    print("=====================================")


if __name__ == "__main__":
    main()
