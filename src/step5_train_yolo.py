#!/usr/bin/env python3
"""
STEP 5 — Train YOLOv8n-Pose on the SLP Dataset

Loads a pretrained YOLOv8n-pose model and fine-tunes it on the
prepared SLP in-bed pose dataset.

Requirements:
  pip install ultralytics

HOW TO USE:
  1. Run steps 1-4 first to prepare the dataset.
  2. Update BASE_DIR below to match YOUR machine.
  3. (Optional) Adjust EPOCHS, IMGSZ, BATCH, and DEVICE as needed.
  4. Run: python step5_train_yolo.py

Training tips:
  - device='cpu'  -> slow but works on any machine (safe default)
  - device=0      -> uses GPU 0 if you have an NVIDIA GPU (much faster)
  - imgsz=320     -> faster training; use 640 for better accuracy if GPU available
  - batch=4       -> safe for 8GB RAM; increase to 8 or 16 if you have more memory
  - epochs=50     -> good starting point; increase to 100+ for better results
"""

from pathlib import Path
from ultralytics import YOLO

# ── CONFIG — update BASE_DIR to match YOUR machine ──────────────────────────
# Windows example : Path(r"C:\Users\YourName\Desktop\ML\Edge AI\Coursework")
# Linux/Mac example: Path("/home/yourname/projects/coursework")
BASE_DIR = Path(r"C:\Users\Thiviru\Desktop\ML\Edge AI\Coursework")
# ─────────────────────────────────────────────────────────────────────────────

DATA_DIR  = BASE_DIR / "data"
RUNS_DIR  = BASE_DIR / "runs"
YAML_PATH = DATA_DIR / "slp_yolo" / "slp_dataset.yaml"

# ── Training hyperparameters ─────────────────────────────────────────────────
EPOCHS = 50       # number of training epochs
IMGSZ  = 320      # input image size (320 is faster; 640 is more accurate)
BATCH  = 4        # batch size (increase if you have more RAM/VRAM)
DEVICE = "cpu"    # "cpu" or 0 (for GPU)
# ─────────────────────────────────────────────────────────────────────────────


def run():
    if not YAML_PATH.exists():
        print(f"[ERROR] Dataset YAML not found: {YAML_PATH}")
        print("        Run steps 2-4 first to prepare the dataset.")
        return

    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Dataset YAML : {YAML_PATH}")
    print(f"Runs output  : {RUNS_DIR}")
    print(f"Device       : {DEVICE}")
    print(f"Epochs       : {EPOCHS} | Image size: {IMGSZ} | Batch: {BATCH}")
    print("-" * 60)

    # Load pretrained YOLOv8n-Pose (downloads automatically on first run)
    model = YOLO("yolov8n-pose.pt")

    # Fine-tune on SLP dataset
    model.train(
        data=str(YAML_PATH),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        device=DEVICE,
        workers=0,        # keep 0 on Windows to avoid multiprocessing issues
        project=str(RUNS_DIR),
        name="slp_pose_v1",
        exist_ok=True,    # allows resuming / overwriting previous run folder
    )

    best_weights = RUNS_DIR / "slp_pose_v1" / "weights" / "best.pt"
    print("-" * 60)
    print("Training complete!")
    print(f"Best weights saved to: {best_weights}")
    print("Next: run step6_evaluate.py to test the model.")


if __name__ == "__main__":
    run()