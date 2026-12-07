from pathlib import Path
from collections import defaultdict, Counter
import json
import csv
import random
import math
import os
import shutil
import yaml
import gc

# =========================================
# 1. CONFIGURATION
# =========================================

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "Training Datasets"
OUTPUT = ROOT / "datasets/obstacle_v1"
RESULTS = ROOT / "results"

SEED = 42
COCO_TRAIN_LIMIT = 2400
COCO_VAL_LIMIT = 1000

CLASS_NAMES = {
    0: "pedestrian",
    1: "obstacle"
}

PEDESTRIAN_CLASSES = {
    "person", "pedestrian", "rider"
}

OBSTACLE_CLASSES = {
    "bicycle", "motorcycle",
    "car", "truck", "bus", "train",
    "chair", "couch", "bench",
    "dining table", "table",
    "backpack", "suitcase", "potted plant"
}

ACDC = RAW / "ACDC/extracted"
COCO = RAW / "COCO/extracted"

SOURCES = [
    (
        "COCO_val", "val", "mixed",
        COCO / "annotations/instances_val2017.json",
        COCO / "val2017"
    ),
    (
        "COCO_train", "train", "mixed",
        COCO / "annotations/instances_train2017.json",
        COCO / "train2017"
    ),
    (
        "ACDC_val", "val", "adverse",
        ACDC / "annotations/gt_detection/instancesonly_val_gt_detection.json",
        ACDC / "images/rgb_anon"
    ),
    (
        "ACDC_ref_val", "val", "normal",
        ACDC / "annotations_ref/gt_detection/instancesonly_val_gt_ref_detection.json",
        ACDC / "images/rgb_anon"
    ),
    (
        "ACDC_train", "train", "adverse",
        ACDC / "annotations/gt_detection/instancesonly_train_gt_detection.json",
        ACDC / "images/rgb_anon"
    ),
    (
        "ACDC_ref_train", "train", "normal",
        ACDC / "annotations_ref/gt_detection/instancesonly_train_gt_ref_detection.json",
        ACDC / "images/rgb_anon"
    )
]

if OUTPUT.exists() and any(OUTPUT.iterdir()):
    raise RuntimeError(
        f"Output already exists: {OUTPUT}. "
        "Use a new dataset version before regenerating."
    )

stats = {}
records = []
validation_sequences = set()

# =========================================
# 2. CLASS AND BBOX CONVERSION
# =========================================

def map_class(name):

    name = name.lower().strip()

    if name in PEDESTRIAN_CLASSES:
        return 0

    if name in OBSTACLE_CLASSES:
        return 1

    return None


def convert_bbox(bbox, width, height):

    if not isinstance(bbox, list) or len(bbox) != 4:
        return None

    if not all(
        isinstance(v, (int, float)) and math.isfinite(v)
        for v in bbox
    ):
        return None

    if width <= 0 or height <= 0:
        return None

    x, y, w, h = bbox

    if w <= 0 or h <= 0:
        return None

    # Clip bounding box to image boundaries.
    x1 = max(0.0, min(float(width), x))
    y1 = max(0.0, min(float(height), y))
    x2 = max(0.0, min(float(width), x + w))
    y2 = max(0.0, min(float(height), y + h))

    if x2 <= x1 or y2 <= y1:
        return None

    return (
        (x1 + x2) / (2 * width),
        (y1 + y2) / (2 * height),
        (x2 - x1) / width,
        (y2 - y1) / height
    )


# =========================================
# 3. READ AND FILTER ANNOTATIONS
# =========================================

def load_source(name, split, domain, annotation_path, image_root):

    print(f"\n--- Processing {name} ---", flush=True)

    with annotation_path.open("r", encoding="utf-8-sig") as f:
        data = json.load(f)

    categories = {
        item["id"]: map_class(item["name"])
        for item in data["categories"]
    }

    annotations = defaultdict(list)

    # Retain only target-category annotations.
    for ann in data["annotations"]:

        target = categories.get(ann["category_id"])

        if target is not None:
            annotations[ann["image_id"]].append(
                (target, ann)
            )

    counts = Counter()
    rows = []

    counts["original_images"] = len(data["images"])

    for image in data["images"]:

        image_id = image["id"]
        filename = image["file_name"].replace("\\", "/")
        width = image["width"]
        height = image["height"]

        condition = domain
        sequence = None

        if name.startswith("ACDC"):

            parts = filename.split("/")

            # Example:
            # fog/train/GP010475/image.png
            assert len(parts) >= 4, filename

            sequence = (parts[0], parts[2])

            condition = (
                "normal" if domain == "normal"
                else parts[0]
            )

            # Keep recording sequences separated.
            if split == "val":
                validation_sequences.add(sequence)

            elif sequence in validation_sequences:
                counts["sequence_overlap_excluded"] += 1
                continue

        target_annotations = annotations.get(image_id, [])

        # Exclude images containing ambiguous target crowds.
        # This avoids treating unlabeled crowds as background.
        if any(
            ann.get("iscrowd", 0) or ann.get("ignore", 0)
            for _, ann in target_annotations
        ):
            counts["crowd_images_excluded"] += 1
            continue

        if width <= 0 or height <= 0:
            counts["invalid_image_dimensions"] += 1
            continue

        labels = []
        invalid = False

        for target, ann in target_annotations:

            box = convert_bbox(
                ann.get("bbox"),
                width,
                height
            )

            if box is None:
                invalid = True
                break

            labels.append((target, *box))

        # Do not keep partially labeled target images.
        if invalid:
            counts["invalid_bbox_images_excluded"] += 1
            continue

        rows.append({
            "source": name,
            "split": split,
            "condition": condition,
            "sequence": sequence,
            "image_id": image_id,
            "image_path": image_root / filename,
            "labels": labels
        })

    counts["eligible_images"] = len(rows)
    stats[name] = dict(counts)

    print("Original images:", counts["original_images"])
    print("Eligible images:", len(rows))
    print(
        "Crowd images excluded:",
        counts["crowd_images_excluded"]
    )
    print(
        "Invalid bbox images excluded:",
        counts["invalid_bbox_images_excluded"]
    )
    print(
        "Sequence overlap excluded:",
        counts["sequence_overlap_excluded"]
    )

    return rows


# =========================================
# 4. STRATIFIED COCO SUBSET SELECTION
# =========================================

def select_coco(rows, limit, seed):

    rng = random.Random(seed)

    groups = {
        "pedestrian_only": [],
        "obstacle_only": [],
        "both": [],
        "negative": []
    }

    for row in rows:

        classes = {
            label[0] for label in row["labels"]
        }

        if classes == {0}:
            group = "pedestrian_only"
        elif classes == {1}:
            group = "obstacle_only"
        elif classes == {0, 1}:
            group = "both"
        else:
            group = "negative"

        groups[group].append(row)

    quotas = {
        "pedestrian_only": int(limit * 0.30),
        "obstacle_only": int(limit * 0.30),
        "both": int(limit * 0.30),
        "negative": int(limit * 0.10)
    }

    selected = []
    remaining = []

    print("\nCOCO subset selection:")

    for group, candidates in groups.items():

        candidates.sort(key=lambda r: str(r["image_id"]))
        rng.shuffle(candidates)

        count = min(
            quotas[group],
            len(candidates)
        )

        selected.extend(candidates[:count])
        remaining.extend(candidates[count:])

        print(
            f"  {group:<20}: "
            f"{count:,} / {len(candidates):,}"
        )

    # Fill any unmet quota from remaining eligible images.
    rng.shuffle(remaining)

    selected.extend(
        remaining[:max(0, limit - len(selected))]
    )

    rng.shuffle(selected)

    print("Selected images:", len(selected))

    return selected


# =========================================
# 5. BUILD DATASET RECORDS
# =========================================

print("=== YOLO DATASET PREPARATION ===")
print("Random seed:", SEED)

for source in SOURCES:

    rows = load_source(*source)

    name = source[0]

    if name == "COCO_train":
        rows = select_coco(
            rows, COCO_TRAIN_LIMIT, SEED
        )

    elif name == "COCO_val":
        rows = select_coco(
            rows, COCO_VAL_LIMIT, SEED + 1
        )

    stats[name]["selected_images"] = len(rows)

    records.extend(rows)

    del rows
    gc.collect()


# =========================================
# 6. VALIDATE SELECTED IMAGE PATHS
# =========================================

print("\n=== SELECTED IMAGE VERIFICATION ===")

missing = [
    str(row["image_path"])
    for row in records
    if not row["image_path"].is_file()
]

assert not missing, (
    f"{len(missing)} missing images: {missing[:5]}"
)

train_paths = {
    row["image_path"].resolve()
    for row in records
    if row["split"] == "train"
}

val_paths = {
    row["image_path"].resolve()
    for row in records
    if row["split"] == "val"
}

assert not train_paths & val_paths, (
    "Train/validation image overlap detected"
)

print("Selected image paths verified:", len(records))
print("Train/validation image overlap: 0")


# =========================================
# 7. GENERATE YOLO DATASET
# =========================================

for split in ["train", "val"]:

    (OUTPUT / "images" / split).mkdir(
        parents=True, exist_ok=True
    )

    (OUTPUT / "labels" / split).mkdir(
        parents=True, exist_ok=True
    )

RESULTS.mkdir(parents=True, exist_ok=True)

manifest = []
summary = defaultdict(Counter)

hard_links = 0
physical_copies = 0
generated_names = set()

print("\n=== GENERATING YOLO FILES ===")

for index, row in enumerate(records, 1):

    source = row["source"]
    split = row["split"]
    original = row["image_path"]

    # Prefix filenames to avoid dataset collisions.
    stem = f"{source}_{row['image_id']}"

    destination_image = (
        OUTPUT / "images" / split /
        f"{stem}{original.suffix.lower()}"
    )

    destination_label = (
        OUTPUT / "labels" / split /
        f"{stem}.txt"
    )

    assert destination_label not in generated_names, (
        f"Duplicate output: {destination_label}"
    )

    generated_names.add(destination_label)

    # Prefer hard links to avoid physical image duplication.
    try:
        os.link(original, destination_image)
        hard_links += 1

    except OSError:
        shutil.copy2(original, destination_image)
        physical_copies += 1

    # YOLO format:
    # class_id x_center y_center width height
    lines = [
        f"{label[0]} " +
        " ".join(f"{v:.8f}" for v in label[1:])
        for label in row["labels"]
    ]

    destination_label.write_text(
        "\n".join(lines) + ("\n" if lines else ""),
        encoding="utf-8"
    )

    class_counts = Counter(
        label[0] for label in row["labels"]
    )

    for key in [split, f"{split}_{row['condition']}"]:

        summary[key]["images"] += 1
        summary[key]["pedestrians"] += class_counts[0]
        summary[key]["obstacles"] += class_counts[1]

        if not row["labels"]:
            summary[key]["negative_images"] += 1

    manifest.append({
        "source": source,
        "split": split,
        "condition": row["condition"],
        "original_image": str(
            original.relative_to(ROOT)
        ),
        "yolo_image": str(
            destination_image.relative_to(ROOT)
        ),
        "pedestrians": class_counts[0],
        "obstacles": class_counts[1]
    })

    if index % 500 == 0 or index == len(records):
        print(
            f"Progress: {index:,}/{len(records):,}",
            flush=True
        )


# =========================================
# 8. CREATE ULTRALYTICS DATASET YAML
# =========================================

dataset_yaml = {
    "path": OUTPUT.as_posix(),
    "train": "images/train",
    "val": "images/val",
    "nc": 2,
    "names": CLASS_NAMES
}

with (OUTPUT / "data.yaml").open(
    "w", encoding="utf-8"
) as f:
    yaml.safe_dump(
        dataset_yaml,
        f,
        sort_keys=False
    )


# =========================================
# 9. SAVE DATASET REPORTS
# =========================================

manifest_path = RESULTS / "dataset_manifest.csv"

with manifest_path.open(
    "w", encoding="utf-8", newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(manifest[0].keys())
    )

    writer.writeheader()
    writer.writerows(manifest)

report = {
    "seed": SEED,
    "dataset_version": "obstacle_v1",
    "class_names": CLASS_NAMES,
    "pedestrian_mapping": sorted(PEDESTRIAN_CLASSES),
    "obstacle_mapping": sorted(OBSTACLE_CLASSES),
    "coco_train_limit": COCO_TRAIN_LIMIT,
    "coco_val_limit": COCO_VAL_LIMIT,
    "sources": stats,
    "summary": {
        key: dict(value)
        for key, value in summary.items()
    },
    "hard_links": hard_links,
    "physical_copies": physical_copies,
    "train_val_overlap": 0
}

with (RESULTS / "dataset_preparation.json").open(
    "w", encoding="utf-8"
) as f:
    json.dump(report, f, indent=4)


# =========================================
# 10. FINAL VERIFICATION
# =========================================

print("\n=== FINAL DATASET VERIFICATION ===")

for split in ["train", "val"]:

    image_count = len(
        list((OUTPUT / "images" / split).iterdir())
    )

    label_count = len(
        list((OUTPUT / "labels" / split).glob("*.txt"))
    )

    assert image_count == label_count
    assert image_count == summary[split]["images"]
    assert summary[split]["pedestrians"] > 0
    assert summary[split]["obstacles"] > 0

    print(f"\n{split.upper()}:")
    print("  Images:", image_count)
    print("  Label files:", label_count)
    print("  Pedestrians:", summary[split]["pedestrians"])
    print("  Obstacles:", summary[split]["obstacles"])
    print("  Negative images:", summary[split]["negative_images"])

print("\n=== ENVIRONMENT DISTRIBUTION ===")

for key, counts in sorted(summary.items()):

    if key not in {"train", "val"}:
        print(f"{key:<20}: {counts['images']:,} images")

print("\n=== STORAGE AND OUTPUT SUMMARY ===")
print("Hard-linked images:", hard_links)
print("Physically copied images:", physical_copies)
print("Dataset YAML:", OUTPUT / "data.yaml")
print("Manifest:", manifest_path)
print("Report:", RESULTS / "dataset_preparation.json")

print("\nYOLO DATASET PREPARATION PASSED")
