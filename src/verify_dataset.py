from pathlib import Path
from collections import defaultdict, Counter
import csv
import random
import math
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets/obstacle_v1"
OUTPUT = ROOT / "runs/dataset_preview"

OUTPUT.mkdir(parents=True, exist_ok=True)

rng = random.Random(42)

NAMES = {
    0: "Pedestrian",
    1: "Obstacle"
}

# OpenCV uses BGR color ordering.
COLORS = {
    0: (255, 150, 40),
    1: (0, 165, 255)
}

with (ROOT / "results/dataset_manifest.csv").open(
    "r", encoding="utf-8"
) as f:
    records = list(csv.DictReader(f))

groups = defaultdict(list)
label_counts = Counter()
errors = []

print("=== YOLO LABEL VERIFICATION ===")

for row in records:

    image_path = ROOT / row["yolo_image"]

    label_path = (
        DATASET / "labels" / row["split"] /
        (image_path.stem + ".txt")
    )

    if not image_path.is_file() or not label_path.is_file():
        errors.append(f"Missing image or label: {image_path}")
        continue

    for line in label_path.read_text(
        encoding="utf-8"
    ).splitlines():

        values = line.split()

        if len(values) != 5:
            errors.append(f"Invalid label: {label_path}")
            continue

        try:
            class_id = int(values[0])
            x, y, w, h = map(float, values[1:])
        except ValueError:
            errors.append(f"Invalid values: {label_path}")
            continue

        valid = (
            class_id in NAMES
            and all(math.isfinite(v) for v in [x, y, w, h])
            and 0 <= x <= 1
            and 0 <= y <= 1
            and 0 < w <= 1
            and 0 < h <= 1
            and x - w / 2 >= -1e-7
            and y - h / 2 >= -1e-7
            and x + w / 2 <= 1 + 1e-7
            and y + h / 2 <= 1 + 1e-7
        )

        if not valid:
            errors.append(f"Invalid coordinates: {label_path}")
        else:
            label_counts[class_id] += 1

    # Check JPEG end markers before training.
    # Avoid potential in-place repairs to hard-linked images.
    if image_path.suffix.lower() in {".jpg", ".jpeg"}:
        with image_path.open("rb") as f:
            if image_path.stat().st_size < 2:
                errors.append(f"Empty JPEG: {image_path}")
            else:
                f.seek(-2, 2)
                if f.read() != b"\xff\xd9":
                    errors.append(f"Invalid JPEG ending: {image_path}")

    groups[(row["split"], row["condition"])].append(row)

print("Images checked:", len(records))
print("Pedestrian labels:", label_counts[0])
print("Obstacle labels:", label_counts[1])
print("Errors:", len(errors))

if errors:
    for error in errors[:10]:
        print(error)

    raise RuntimeError("Dataset verification failed")

assert label_counts[0] == 9275
assert label_counts[1] == 17372

print("LABEL VERIFICATION PASSED")


def render_image(row):

    image_path = ROOT / row["yolo_image"]

    label_path = (
        DATASET / "labels" / row["split"] /
        (image_path.stem + ".txt")
    )

    image = cv2.imread(str(image_path))

    assert image is not None, f"Unreadable: {image_path}"

    height, width = image.shape[:2]

    for line in label_path.read_text(
        encoding="utf-8"
    ).splitlines():

        cls, x, y, w, h = map(float, line.split())
        cls = int(cls)

        x1 = int((x - w / 2) * width)
        y1 = int((y - h / 2) * height)
        x2 = int((x + w / 2) * width)
        y2 = int((y + h / 2) * height)

        cv2.rectangle(
            image, (x1, y1), (x2, y2),
            COLORS[cls], 3
        )

        cv2.putText(
            image, NAMES[cls],
            (x1, max(20, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, COLORS[cls], 2
        )

    # Resize while preserving aspect ratio.
    tile_w, tile_h = 640, 400

    scale = min(
        tile_w / width,
        (tile_h - 35) / height
    )

    resized = cv2.resize(
        image,
        (int(width * scale), int(height * scale))
    )

    tile = np.full(
        (tile_h, tile_w, 3), 25, dtype=np.uint8
    )

    rh, rw = resized.shape[:2]
    ox = (tile_w - rw) // 2
    oy = 35 + (tile_h - 35 - rh) // 2

    tile[oy:oy + rh, ox:ox + rw] = resized

    title = (
        f"{row['split'].upper()} | "
        f"{row['condition'].upper()} | "
        f"P: {row['pedestrians']} "
        f"O: {row['obstacles']}"
    )

    cv2.putText(
        tile, title, (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65, (255, 255, 255), 1
    )

    return tile


print("\n=== GENERATING VISUAL PREVIEWS ===")

conditions = [
    "mixed", "normal", "fog",
    "night", "rain", "snow"
]

for split in ["train", "val"]:

    tiles = []

    for condition in conditions:

        candidates = groups[(split, condition)]

        assert len(candidates) >= 2

        for row in rng.sample(candidates, 2):
            tiles.append(render_image(row))

    montage = np.vstack([
        np.hstack(tiles[i:i + 3])
        for i in range(0, len(tiles), 3)
    ])

    destination = OUTPUT / f"{split}_preview.jpg"

    assert cv2.imwrite(str(destination), montage)

    print("Saved:", destination)

print("\nDATASET VISUAL VERIFICATION COMPLETE")
