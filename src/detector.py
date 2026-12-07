import sys
from pathlib import Path
from dataclasses import dataclass
import gc
import cv2

from ultralytics import YOLOWorld

# Support both Python scripts and standalone executables.
ROOT = (
    Path(sys.executable).resolve().parent
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parents[1]
)

PRETRAINED = (
    ROOT / "models/pretrained/yolov8s-worldv2.pt"
)

PROMPT_WEIGHTS = (
    ROOT / "models/pretrained/yolov8s-worldv2-prompt.pt"
)

TRAINED = ROOT / "models/trained"

CONFIGURATIONS = {
    "B1": ("baseline", 416),
    "B2": ("baseline", 640),
    "P1": ("prompt", 416),
    "P2": ("prompt", 640),
    "W1": ("trained", 640),
    "W2": ("trained", 640),
    "W3": ("trained", 640),
    "W4": ("trained", 640)
}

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
    "backpack", "suitcase", "potted plant",
    "passenger car", "sofa"
}

# Fixed custom vocabulary for P1 and P2.
PROMPTS = [
    "person",
    "pedestrian",
    "rider",
    "bicycle",
    "motorcycle",
    "passenger car",
    "truck",
    "bus",
    "train",
    "chair",
    "sofa",
    "bench",
    "dining table",
    "backpack",
    "suitcase",
    "potted plant"
]


@dataclass(frozen=True)
class Detection:

    class_id: int
    confidence: float
    bbox: tuple
    original_class: str

    @property
    def name(self):
        return CLASS_NAMES[self.class_id]


def map_class(name):

    name = name.lower().strip()

    if name in PEDESTRIAN_CLASSES:
        return 0

    if name in OBSTACLE_CLASSES:
        return 1

    if name == "obstacle":
        return 1

    return None


def intersection_over_union(a, b):

    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = (
        max(0.0, x2 - x1)
        * max(0.0, y2 - y1)
    )

    area_a = (
        max(0.0, a[2] - a[0])
        * max(0.0, a[3] - a[1])
    )

    area_b = (
        max(0.0, b[2] - b[0])
        * max(0.0, b[3] - b[1])
    )

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def target_class_nms(detections, threshold=0.7):

    ordered = sorted(
        detections,
        key=lambda d: d.confidence,
        reverse=True
    )

    kept = []

    for detection in ordered:

        duplicate = any(
            detection.class_id == previous.class_id
            and intersection_over_union(
                detection.bbox,
                previous.bbox
            ) > threshold
            for previous in kept
        )

        if not duplicate:
            kept.append(detection)

    return kept


class Detector:

    def __init__(self, experiment_id, device="cpu"):

        if experiment_id not in CONFIGURATIONS:
            raise ValueError("Unknown experiment")

        self.experiment_id = experiment_id
        self.device = device

        self.method, self.imgsz = (
            CONFIGURATIONS[experiment_id]
        )

        if self.method == "trained":
            weights = TRAINED / f"{experiment_id}.pt"
        elif self.method == "prompt":
            weights = PROMPT_WEIGHTS
        else:
            weights = PRETRAINED

        if not weights.is_file():
            raise FileNotFoundError(weights)

        self.model = YOLOWorld(str(weights))

        self.model.to(
            "cpu" if device == "cpu" else f"cuda:{device}"
        )

        if self.method == "prompt":
            assert list(self.model.names.values()) == PROMPTS, (
                "Saved prompt vocabulary does not match configuration"
            )

        self.class_mapping = {}

        for class_id, name in self.model.names.items():

            target = map_class(name)

            if target is not None:
                self.class_mapping[int(class_id)] = target

        assert set(self.class_mapping.values()) == {0, 1}

        self.last_speed = {}

    def predict(self, frame, confidence=0.25, iou=0.7):

        if frame is None or frame.size == 0:
            raise ValueError("Empty input frame")

        result = self.model.predict(
            source=frame,
            imgsz=self.imgsz,
            device=self.device,
            conf=confidence,
            iou=iou,
            classes=list(self.class_mapping),
            max_det=300,
            verbose=False,
            save=False
        )[0]

        self.last_speed = dict(result.speed)

        detections = []

        coordinates = result.boxes.xyxy.cpu().tolist()
        confidences = result.boxes.conf.cpu().tolist()
        classes = result.boxes.cls.cpu().tolist()

        for bbox, score, cls in zip(
            coordinates, confidences, classes
        ):

            cls = int(cls)

            if cls not in self.class_mapping:
                continue

            detections.append(
                Detection(
                    class_id=self.class_mapping[cls],
                    confidence=float(score),
                    bbox=tuple(bbox),
                    original_class=result.names[cls]
                )
            )

        # Remove overlapping duplicates introduced
        # by mapping multiple original classes into
        # the same target class.
        return target_class_nms(detections, iou)


def run_self_test():

    print("=== UNIFIED DETECTOR TEST ===")

    image = cv2.imread(str(ROOT / "bus.jpg"))

    assert image is not None, "Test image missing"

    # CPU only: do not interfere with GPU training.
    for experiment_id in ["B2", "P2", "W2"]:

        print(f"\n--- {experiment_id} ---")

        detector = Detector(
            experiment_id,
            device="cpu"
        )

        print("Method:", detector.method)
        print("Input size:", detector.imgsz)
        print("Device:", detector.device)
        print("Mapped classes:", detector.class_mapping)

        detections = detector.predict(image)

        for detection in detections:

            assert detection.class_id in (0, 1)

            print(
                f"{detection.original_class:<20} -> "
                f"{detection.name:<12} "
                f"{detection.confidence:.3f}"
            )

        print("Total detections:", len(detections))

        print(
            "CPU inference latency:",
            round(detector.last_speed["inference"], 2),
            "ms"
        )

        del detector
        gc.collect()

    print("\nUNIFIED DETECTOR SELF-TEST PASSED")


if __name__ == "__main__":
    run_self_test()
