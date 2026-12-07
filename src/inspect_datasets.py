from pathlib import Path
from collections import Counter, defaultdict
import json
import math
import gc

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "Training Datasets"
RESULTS = ROOT / "results"

RESULTS.mkdir(parents=True, exist_ok=True)

ACDC = RAW / "ACDC/extracted"
COCO = RAW / "COCO/extracted"

SOURCES = [
    (
        "COCO_train",
        COCO / "annotations/instances_train2017.json",
        COCO / "train2017"
    ),
    (
        "COCO_val",
        COCO / "annotations/instances_val2017.json",
        COCO / "val2017"
    ),
    (
        "ACDC_train",
        ACDC / "annotations/gt_detection/instancesonly_train_gt_detection.json",
        ACDC / "images/rgb_anon"
    ),
    (
        "ACDC_val",
        ACDC / "annotations/gt_detection/instancesonly_val_gt_detection.json",
        ACDC / "images/rgb_anon"
    ),
    (
        "ACDC_ref_train",
        ACDC / "annotations_ref/gt_detection/instancesonly_train_gt_ref_detection.json",
        ACDC / "images/rgb_anon"
    ),
    (
        "ACDC_ref_val",
        ACDC / "annotations_ref/gt_detection/instancesonly_val_gt_ref_detection.json",
        ACDC / "images/rgb_anon"
    )
]

CANDIDATE_CLASSES = {
    "person", "pedestrian", "rider",
    "chair", "dining table", "table",
    "bench", "couch", "backpack",
    "suitcase", "potted plant",
    "bicycle", "motorcycle",
    "car", "truck", "bus", "train"
}

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp"
}

# Reuse image indexes between annotation inspections.
image_indexes = {}
report = {}
matched_paths = {}


def build_image_index(directory):

    if directory in image_indexes:
        return image_indexes[directory]

    print("Indexing images:", directory, flush=True)

    index = defaultdict(list)

    for path in directory.rglob("*"):
        if path.suffix.lower() in IMAGE_EXTENSIONS:
            index[path.name].append(
                path.relative_to(directory).as_posix()
            )

    image_indexes[directory] = index

    return index


def inspect_dataset(name, annotation_path, image_root):

    print("\n" + "=" * 65)
    print("DATASET:", name)
    print("=" * 65, flush=True)

    assert annotation_path.is_file(), annotation_path
    assert image_root.is_dir(), image_root

    index = build_image_index(image_root)

    with annotation_path.open("r", encoding="utf-8-sig") as f:
        data = json.load(f)

    images = data.get("images", [])
    annotations = data.get("annotations", [])
    categories = data.get("categories", [])

    category_map = {
        item["id"]: item["name"]
        for item in categories
    }

    image_ids = {
        item["id"] for item in images
    }

    class_counts = Counter()
    images_per_class = defaultdict(set)
    conditions = Counter()

    missing = []
    ambiguous = []
    invalid_boxes = 0
    crowd_annotations = 0
    unknown_categories = 0
    orphan_annotations = 0

    matched = set()

    print("JSON keys:", list(data.keys()))
    print("Images:", len(images))
    print("Annotations:", len(annotations))
    print("Categories:", len(categories))

    if images:
        print("Sample image record:", {
            key: images[0].get(key)
            for key in ["id", "file_name", "width", "height"]
        })

    if annotations:
        print("Sample annotation:", {
            key: annotations[0].get(key)
            for key in [
                "image_id", "category_id",
                "bbox", "iscrowd"
            ]
        })

    # Verify image paths.
    for image in images:

        filename = str(
            image.get("file_name", "")
        ).replace("\\", "/")

        basename = filename.split("/")[-1]
        candidates = index.get(basename, [])

        # Prefer matching relative paths if available.
        exact = [
            candidate for candidate in candidates
            if filename == candidate
            or filename.endswith("/" + candidate)
        ]

        if len(exact) == 1:
            resolved = exact[0]
        elif len(candidates) == 1:
            resolved = candidates[0]
        elif not candidates:
            missing.append(filename)
            continue
        else:
            ambiguous.append(filename)
            continue

        matched.add(resolved)

        if name.startswith("ACDC"):
            condition = resolved.split("/")[0]
            conditions[condition] += 1

    # Inspect annotation distributions.
    for annotation in annotations:

        category_id = annotation.get("category_id")
        image_id = annotation.get("image_id")

        if category_id not in category_map:
            unknown_categories += 1
        else:
            class_name = category_map[category_id]
            class_counts[class_name] += 1
            images_per_class[class_name].add(image_id)

        if image_id not in image_ids:
            orphan_annotations += 1

        if annotation.get("iscrowd", 0):
            crowd_annotations += 1

        bbox = annotation.get("bbox", [])

        valid = (
            isinstance(bbox, list)
            and len(bbox) == 4
            and all(
                isinstance(v, (int, float))
                and math.isfinite(v)
                for v in bbox
            )
            and bbox[2] > 0
            and bbox[3] > 0
        )

        if not valid:
            invalid_boxes += 1

    print("\n--- CATEGORY DISTRIBUTION ---")

    print(
        f"{'ID':>4} "
        f"{'Category':<20} "
        f"{'Objects':>12} "
        f"{'Images':>12}"
    )

    for category_id, class_name in sorted(category_map.items()):

        # Show all ACDC classes and relevant COCO classes.
        if (
            name.startswith("ACDC")
            or class_name.lower() in CANDIDATE_CLASSES
        ):
            print(
                f"{category_id:>4} "
                f"{class_name:<20} "
                f"{class_counts[class_name]:>12,} "
                f"{len(images_per_class[class_name]):>12,}"
            )

    print("\n--- DATA INTEGRITY ---")
    print("Matched image records:", len(images) - len(missing) - len(ambiguous))
    print("Unique matched files:", len(matched))
    print("Missing images:", len(missing))
    print("Ambiguous image paths:", len(ambiguous))
    print("Invalid bbox structure:", invalid_boxes)
    print("Crowd annotations:", crowd_annotations)
    print("Unknown category IDs:", unknown_categories)
    print("Orphan annotations:", orphan_annotations)

    if missing:
        print("Missing examples:", missing[:5])

    if ambiguous:
        print("Ambiguous examples:", ambiguous[:5])

    if conditions:
        print("\n--- ENVIRONMENT DISTRIBUTION ---")

        for condition, count in sorted(conditions.items()):
            print(f"{condition:<15}: {count:,}")

    report[name] = {
        "image_count": len(images),
        "annotation_count": len(annotations),
        "category_count": len(categories),
        "category_ids": category_map,
        "class_counts": dict(class_counts),
        "images_per_class": {
            key: len(value)
            for key, value in images_per_class.items()
        },
        "unique_matched_files": len(matched),
        "missing_images": len(missing),
        "missing_examples": missing[:10],
        "ambiguous_images": len(ambiguous),
        "invalid_boxes": invalid_boxes,
        "crowd_annotations": crowd_annotations,
        "unknown_categories": unknown_categories,
        "orphan_annotations": orphan_annotations,
        "environment_distribution": dict(conditions)
    }

    matched_paths[name] = matched

    del data, images, annotations, images_per_class
    gc.collect()


print("=== DATASET ANNOTATION INSPECTION ===")

for source in SOURCES:
    inspect_dataset(*source)

print("\n=== TRAIN / VALIDATION OVERLAP ===")

pairs = [
    ("COCO_train", "COCO_val"),
    ("ACDC_train", "ACDC_val"),
    ("ACDC_ref_train", "ACDC_ref_val")
]

overlap_report = {}

for train, val in pairs:

    overlap = matched_paths[train] & matched_paths[val]

    print(f"{train} vs {val}: {len(overlap)} matching filenames")

    overlap_report[f"{train}_vs_{val}"] = len(overlap)

acdc_train = (
    matched_paths["ACDC_train"]
    | matched_paths["ACDC_ref_train"]
)

acdc_val = (
    matched_paths["ACDC_val"]
    | matched_paths["ACDC_ref_val"]
)

combined_overlap = len(acdc_train & acdc_val)

print("Combined ACDC overlap:", combined_overlap)

overlap_report["combined_acdc"] = combined_overlap

report["split_overlap"] = overlap_report

output = RESULTS / "dataset_inspection.json"

with output.open("w", encoding="utf-8") as f:
    json.dump(report, f, indent=4)

print("\n=== FINAL SUMMARY ===")

for name, result in report.items():

    if name == "split_overlap":
        continue

    print(
        f"{name:<20} "
        f"Images: {result['image_count']:>8,}  "
        f"Objects: {result['annotation_count']:>10,}  "
        f"Missing: {result['missing_images']:>6,}"
    )

print("\nReport saved:", output)
print("DATASET INSPECTION COMPLETE")
