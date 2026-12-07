from pathlib import Path
import argparse
import json
import math
import shutil
import time
import torch

from ultralytics import YOLOWorld

# =========================================
# 1. PROJECT CONFIGURATION
# =========================================

ROOT = Path(__file__).resolve().parents[1]

WEIGHTS = (
    ROOT / "models/pretrained/yolov8s-worldv2.pt"
)

DATASETS = (
    ROOT / "datasets/obstacle_v1/experiments"
)

RUNS = ROOT / "runs/experiments"
RESULTS = ROOT / "results"
MODELS = ROOT / "models/trained"

SEED = 42

EXPERIMENTS = {
    "W1": {
        "training_percentage": 50,
        "learning_rate": 0.0005,
        "hypothesis": (
            "Higher learning rate enables faster "
            "adaptation using the smaller dataset."
        )
    },
    "W2": {
        "training_percentage": 100,
        "learning_rate": 0.0001,
        "hypothesis": (
            "More training data and a lower learning "
            "rate improve generalization and stability."
        )
    },
    "W3": {
        "training_percentage": 50,
        "learning_rate": 0.0001,
        "hypothesis": (
            "A lower learning rate changes performance "
            "while training data size remains fixed."
        )
    },
    "W4": {
        "training_percentage": 100,
        "learning_rate": 0.0005,
        "hypothesis": (
            "More training data improves performance "
            "while learning rate remains fixed."
        )
    }
}


# =========================================
# 2. TRAINING FUNCTION
# =========================================

def train_experiment(experiment_id, batch_size):

    assert torch.cuda.is_available(), "CUDA unavailable"
    assert WEIGHTS.is_file(), "Pretrained weights missing"

    config = EXPERIMENTS[experiment_id]

    percentage = config["training_percentage"]
    learning_rate = config["learning_rate"]

    yaml_path = DATASETS / f"data_{percentage}.yaml"

    assert yaml_path.is_file(), yaml_path

    run_dir = RUNS / experiment_id
    result_dir = RESULTS / experiment_id

    checkpoint = MODELS / f"{experiment_id}.pt"

    if run_dir.exists() or checkpoint.exists():
        raise RuntimeError(
            f"Experiment {experiment_id} already exists. "
            "Archive the previous run before retraining."
        )

    result_dir.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    with (RESULTS / "experiment_datasets.json").open(
        "r", encoding="utf-8"
    ) as f:
        dataset_report = json.load(f)

    subsets = dataset_report["subsets"]

    training_images = subsets[
        f"train_{percentage}"
    ]["images"]

    development_images = subsets["dev"]["images"]
    evaluation_images = subsets["test"]["images"]

    # =====================================
    # 3. TRAINING HYPERPARAMETERS
    # =====================================

    settings = {
        "epochs": 10,
        "imgsz": 640,
        "batch": batch_size,
        "device": 0,
        "workers": 0,
        "optimizer": "AdamW",
        "lr0": learning_rate,
        "lrf": 1.0,
        "nbs": batch_size,
        "warmup_epochs": 0.0,
        "weight_decay": 0.0005,
        "amp": False,
        "cache": False,
        "seed": SEED,
        "deterministic": True,
        "pretrained": True,
        "resume": False,
        "patience": 100,
        "mosaic": 0.5,
        "close_mosaic": 2,
        "mixup": 0.0,
        "val": True,
        "save": True,
        "plots": True
    }

    metadata = {
        "experiment_id": experiment_id,
        "method": "weight_fine_tuning",
        "architecture": "YOLOv8s-WorldV2",
        "initial_checkpoint": str(
            WEIGHTS.relative_to(ROOT)
        ),
        "training_percentage": percentage,
        "training_images": training_images,
        "development_images": development_images,
        "held_out_evaluation_images": evaluation_images,
        "hypothesis": config["hypothesis"],
        "gpu": torch.cuda.get_device_name(0),
        "pytorch_version": torch.__version__,
        "training_settings": settings,
        "status": "started"
    }

    config_path = result_dir / "configuration.json"

    with config_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    print("\n" + "=" * 60)
    print("FORMAL EXPERIMENT:", experiment_id)
    print("=" * 60)

    print("Training images:", training_images)
    print("Development images:", development_images)
    print("Held-out evaluation images:", evaluation_images)
    print("Learning rate:", learning_rate)
    print("Epochs:", settings["epochs"])
    print("Batch size:", batch_size)
    print("GPU:", metadata["gpu"])
    print("Hypothesis:", config["hypothesis"])

    # =====================================
    # 4. LOAD ORIGINAL PRETRAINED MODEL
    # =====================================

    model = YOLOWorld(str(WEIGHTS))

    model.info()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    # =====================================
    # 5. EXECUTE TRAINING
    # =====================================

    metrics = model.train(
        data=str(yaml_path),
        project=str(RUNS),
        name=experiment_id,
        exist_ok=False,
        **settings
    )

    elapsed = time.perf_counter() - start

    peak_vram = (
        torch.cuda.max_memory_allocated() / 1024**3
    )

    # =====================================
    # 6. VERIFY TRAINED CHECKPOINT
    # =====================================

    best = run_dir / "weights/best.pt"
    last = run_dir / "weights/last.pt"

    assert best.is_file(), "best.pt missing"
    assert last.is_file(), "last.pt missing"

    trained_model = YOLOWorld(str(best))

    names = trained_model.names

    assert len(names) == 2
    assert names[0] == "pedestrian"
    assert names[1] == "obstacle"

    shutil.copy2(best, checkpoint)

    # =====================================
    # 7. SAVE DEVELOPMENT METRICS
    # =====================================

    development_metrics = {}

    for key, value in metrics.results_dict.items():

        value = float(value)

        assert math.isfinite(value), (
            f"Non-finite metric: {key}"
        )

        development_metrics[key] = value

    report = {
        "experiment_id": experiment_id,
        "evaluation_split": "development",
        "training_duration_seconds": elapsed,
        "peak_allocated_vram_gib": peak_vram,
        "checkpoint": str(
            checkpoint.relative_to(ROOT)
        ),
        "checkpoint_size_mib": (
            checkpoint.stat().st_size / 1024**2
        ),
        "metrics": development_metrics
    }

    with (result_dir / "development_metrics.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(report, f, indent=4)

    # =====================================
    # 8. PRESERVE TRAINING RESULTS
    # =====================================

    artifacts = {
        "results.csv": "training_history.csv",
        "args.yaml": "effective_training_args.yaml",
        "results.png": "training_curves.png",
        "confusion_matrix.png": "dev_confusion_matrix.png",
        "confusion_matrix_normalized.png":
            "dev_confusion_matrix_normalized.png",
        "BoxPR_curve.png": "dev_precision_recall.png",
        "BoxF1_curve.png": "dev_f1_curve.png",
        "BoxP_curve.png": "dev_precision_curve.png",
        "BoxR_curve.png": "dev_recall_curve.png",
        "labels.jpg": "training_labels.jpg"
    }

    for source_name, output_name in artifacts.items():

        source = run_dir / source_name

        if source.is_file():
            shutil.copy2(
                source, result_dir / output_name
            )

    metadata["status"] = "completed"

    with config_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    # =====================================
    # 9. PRINT FINAL SUMMARY
    # =====================================

    print("\n" + "=" * 60)
    print("EXPERIMENT COMPLETE:", experiment_id)
    print("=" * 60)

    print(
        "Total duration:",
        round(elapsed / 60, 2),
        "minutes"
    )

    print(
        "Peak allocated VRAM:",
        round(peak_vram, 2),
        "GiB"
    )

    print("\nDEVELOPMENT VALIDATION METRICS:")

    for key, value in development_metrics.items():
        print(f"  {key}: {value:.5f}")

    print("\nDeployment checkpoint:", checkpoint)
    print("Saved results:", result_dir)

    print(
        f"\nFORMAL EXPERIMENT {experiment_id} PASSED"
    )


# =========================================
# 10. COMMAND-LINE INTERFACE
# =========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "experiment",
        choices=list(EXPERIMENTS)
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=16
    )

    args = parser.parse_args()

    train_experiment(
        args.experiment,
        args.batch
    )
