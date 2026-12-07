from pathlib import Path
from collections import defaultdict, Counter
import csv
import random
import json
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets/obstacle_v1"
OUTPUT = DATASET / "experiments"
RESULTS = ROOT / "results"

SEED = 42
DEV_FRACTION = 0.15

OUTPUT.mkdir(parents=True, exist_ok=True)

rng = random.Random(SEED)

# =====================================
# 1. LOAD DATASET MANIFEST
# =====================================

with (RESULTS / "dataset_manifest.csv").open(
    "r", encoding="utf-8"
) as f:
    records = list(csv.DictReader(f))

training = [
    row for row in records
    if row["split"] == "train"
]

test = [
    row for row in records
    if row["split"] == "val"
]

assert len(training) == 3616
assert len(test) == 1537

coco = [
    row for row in training
    if row["source"].startswith("COCO")
]

acdc = [
    row for row in training
    if row["source"].startswith("ACDC")
]


# =====================================
# 2. STRATIFIED SAMPLING
# =====================================

def stratum(row):

    return (
        row["condition"],
        int(row["pedestrians"]) > 0,
        int(row["obstacles"]) > 0
    )


def stratified_sample(rows, count):

    groups = defaultdict(list)

    for row in rows:
        groups[stratum(row)].append(row)

    selected = []
    remaining = []

    for key in sorted(groups):

        group = sorted(
            groups[key],
            key=lambda r: r["yolo_image"]
        )

        rng.shuffle(group)

        quota = len(group) * count // len(rows)

        selected.extend(group[:quota])
        remaining.extend(group[quota:])

    rng.shuffle(remaining)

    selected.extend(
        remaining[:count - len(selected)]
    )

    rng.shuffle(selected)

    assert len(selected) == count

    return selected


# =====================================
# 3. COCO DEVELOPMENT VALIDATION
# =====================================

coco_dev = stratified_sample(
    coco,
    round(len(coco) * DEV_FRACTION)
)


# =====================================
# 4. ACDC GROUPED VALIDATION
# =====================================

def sequence_key(row):

    parts = Path(row["original_image"]).parts

    index = parts.index("rgb_anon")

    condition = parts[index + 1]
    sequence = parts[index + 3]

    return condition, sequence


sequence_groups = defaultdict(list)

for row in acdc:
    sequence_groups[sequence_key(row)].append(row)

conditions = defaultdict(list)

for key in sorted(sequence_groups):
    conditions[key[0]].append(key)

acdc_dev = []
dev_sequences = set()

for condition, keys in sorted(conditions.items()):

    total = sum(
        len(sequence_groups[key])
        for key in keys
    )

    target = round(total * DEV_FRACTION)

    available = list(keys)
    rng.shuffle(available)

    selected_count = 0

    # Preserve at least one group for training.
    while len(available) > 1:

        best = min(
            available,
            key=lambda key: abs(
                target - selected_count
                - len(sequence_groups[key])
            )
        )

        new_count = (
            selected_count
            + len(sequence_groups[best])
        )

        if selected_count > 0 and abs(
            target - new_count
        ) >= abs(target - selected_count):
            break

        dev_sequences.add(best)
        acdc_dev.extend(sequence_groups[best])

        selected_count = new_count
        available.remove(best)

    print(
        f"ACDC {condition}: "
        f"{selected_count}/{total} development images"
    )


# =====================================
# 5. BUILD FITTING SUBSETS
# =====================================

dev = coco_dev + acdc_dev

dev_names = {
    row["yolo_image"] for row in dev
}

fit_full = [
    row for row in training
    if row["yolo_image"] not in dev_names
]

fit_half = stratified_sample(
    fit_full,
    len(fit_full) // 2
)


# =====================================
# 6. LEAKAGE CHECKS
# =====================================

def image_set(rows):

    return {
        row["yolo_image"]
        for row in rows
    }


full_names = image_set(fit_full)
half_names = image_set(fit_half)
test_names = image_set(test)

assert half_names <= full_names
assert not full_names & dev_names
assert not full_names & test_names
assert not dev_names & test_names

assert len(fit_full) + len(dev) == len(training)

fit_sequences = {
    sequence_key(row)
    for row in fit_full
    if row["source"].startswith("ACDC")
}

test_sequences = {
    sequence_key(row)
    for row in test
    if row["source"].startswith("ACDC")
}

assert not fit_sequences & dev_sequences
assert not fit_sequences & test_sequences
assert not dev_sequences & test_sequences

print("\nIMAGE AND SEQUENCE CHECKS PASSED")


# =====================================
# 7. GENERATE DATASET FILE LISTS
# =====================================

subsets = {
    "train_50": fit_half,
    "train_100": fit_full,
    "dev": dev,
    "test": test
}

paths = {}

for name, rows in subsets.items():

    path = OUTPUT / f"{name}.txt"

    images = [
        (ROOT / row["yolo_image"]).resolve()
        for row in rows
    ]

    assert all(p.is_file() for p in images)

    path.write_text(
        "\n".join(p.as_posix() for p in images),
        encoding="utf-8"
    )

    paths[name] = path


# =====================================
# 8. CREATE TRAINING CONFIGURATIONS
# =====================================

for percentage in [50, 100]:

    config = {
        "path": DATASET.as_posix(),
        "train": paths[f"train_{percentage}"].as_posix(),
        "val": paths["dev"].as_posix(),
        "test": paths["test"].as_posix(),
        "nc": 2,
        "names": {
            0: "pedestrian",
            1: "obstacle"
        }
    }

    yaml_path = OUTPUT / f"data_{percentage}.yaml"

    with yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    print("Created:", yaml_path.name)


# =====================================
# 9. GENERATE EXPERIMENT DATA REPORT
# =====================================

report = {
    "seed": SEED,
    "development_fraction_target": DEV_FRACTION,
    "subsets": {}
}

print("\n=== EXPERIMENT DATA SUMMARY ===")

for name, rows in subsets.items():

    pedestrians = sum(
        int(row["pedestrians"]) for row in rows
    )

    obstacles = sum(
        int(row["obstacles"]) for row in rows
    )

    conditions = Counter(
        row["condition"] for row in rows
    )

    assert pedestrians > 0
    assert obstacles > 0

    report["subsets"][name] = {
        "images": len(rows),
        "pedestrians": pedestrians,
        "obstacles": obstacles,
        "conditions": dict(conditions)
    }

    print(f"\n{name.upper()}")
    print("  Images:", len(rows))
    print("  Pedestrians:", pedestrians)
    print("  Obstacles:", obstacles)

    for condition, count in sorted(conditions.items()):
        print(f"  {condition:<12}: {count}")

report_path = RESULTS / "experiment_datasets.json"

with report_path.open("w", encoding="utf-8") as f:
    json.dump(report, f, indent=4)

# Save reproducible relative-path subset membership.
with (RESULTS / "experiment_subset_manifest.csv").open(
    "w", encoding="utf-8", newline=""
) as f:

    writer = csv.writer(f)
    writer.writerow(["subset", "image"])

    for name, rows in subsets.items():
        for row in rows:
            writer.writerow([name, row["yolo_image"]])

print("\nReport:", report_path)
print("Nested training subsets verified")
print("Held-out evaluation pool preserved")
print("EXPERIMENT DATA PREPARATION PASSED")
