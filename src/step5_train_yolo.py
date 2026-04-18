# step5_train_yolo.py
from pathlib import Path
from ultralytics import YOLO

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR  = Path(r"C:\Users\Thiviru\Desktop\ML\Edge AI\Coursework")
DATA_DIR  = BASE_DIR / "data"
RUNS_DIR  = BASE_DIR / "runs"
yaml_path = DATA_DIR / "slp_yolo" / "slp_dataset.yaml"

RUNS_DIR.mkdir(parents=True, exist_ok=True)

print(f"Dataset YAML : {yaml_path}")
print(f"Runs output  : {RUNS_DIR}")

# ── Load pretrained YOLOv8n-Pose ───────────────────────────────────────────
model = YOLO("yolov8n-pose.pt")

# ── Train ──────────────────────────────────────────────────────────────────
model.train(
    data=str(yaml_path),
    epochs=50,
    imgsz=320,
    batch=4,
    device='cpu',
    workers=0,
    project=str(RUNS_DIR),
    name='slp_pose_v1',
    exist_ok=True,
)

print("Training complete!")
print(f"Best weights saved to: {RUNS_DIR / 'slp_pose_v1' / 'weights' / 'best.pt'}")