from pathlib import Path

from ultralytics import YOLOWorld
from detector import PROMPTS

ROOT = Path(__file__).resolve().parents[1]

source = ROOT / "models/pretrained/yolov8s-worldv2.pt"

destination = (
    ROOT / "models/pretrained/yolov8s-worldv2-prompt.pt"
)

assert source.is_file()

print("Loading original pretrained model...")

model = YOLOWorld(str(source))
model.to("cpu")

print("Generating fixed prompt embeddings...")

model.set_classes(PROMPTS.copy())

print("Prompt vocabulary:", model.names)

# The text encoder is not required if the generated
# embeddings are retained correctly in the checkpoint.
if hasattr(model.model, "clip_model"):
    model.model.clip_model = None

model.save(str(destination))

assert destination.is_file()

print("Saved:", destination)
print(
    "Checkpoint size:",
    round(destination.stat().st_size / 1024**2, 2),
    "MiB"
)

print("PROMPT CHECKPOINT CREATED")
