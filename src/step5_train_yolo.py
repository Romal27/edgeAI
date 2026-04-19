#!/usr/bin/env python3
"""
STEP 5 — Train YOLOv8n-Pose on the SLP Dataset

Loads a pretrained YOLOv8n-pose model and fine-tunes it on the
prepared SLP in-bed pose dataset.

HOW TO USE:
  1. Run steps 2–4 first so data/slp_yolo/train and val contain images + labels.
  2. From repo root: python src/step5_train_yolo.py

Paths are resolved from this file’s location (no hardcoded machine paths).
"""

from pathlib import Path

from ultralytics import YOLO

# Repo root = parent of src/
REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = REPO_ROOT / "data" / "slp_yolo"
YAML_PATH = DATASET_ROOT / "slp_dataset.yaml"
RUNS_DIR = REPO_ROOT / "runs"

# ── Training hyperparameters ─────────────────────────────────────────────────
EPOCHS = 50
IMGSZ = 320
BATCH = 4
DEVICE = "cpu"  # "cpu" or 0 for first CUDA GPU
# ─────────────────────────────────────────────────────────────────────────────

# COCO-17 horizontal flip pairing (Ultralytics pose)
_FLIP_IDX = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


def ensure_dataset_yaml() -> None:
    """Write slp_dataset.yaml if missing (dataset root must contain train/ and val/)."""
    DATASET_ROOT.mkdir(parents=True, exist_ok=True)
    if YAML_PATH.exists():
        return
    root = DATASET_ROOT.resolve()
    text = f"""# YOLO pose — SLP layout (train/images + train/labels, same for val)
path: {root}
train: train/images
val: val/images
nc: 1
names:
  0: person
kpt_shape: [17, 3]
flip_idx: {_FLIP_IDX}
"""
    YAML_PATH.write_text(text, encoding="utf-8")
    print(f"[INFO] Wrote default dataset YAML: {YAML_PATH}")


def run() -> int:
    ensure_dataset_yaml()

    if not YAML_PATH.exists():
        print(f"[ERROR] Dataset YAML missing: {YAML_PATH}")
        return 1

    train_img = DATASET_ROOT / "train" / "images"
    if not train_img.is_dir() or not any(train_img.iterdir()):
        print(f"[ERROR] No training images under {train_img}")
        print("        Run: python src/step3_build_dataset.py")
        return 1

    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Dataset YAML : {YAML_PATH}")
    print(f"Runs output  : {RUNS_DIR}")
    print(f"Device       : {DEVICE}")
    print(f"Epochs       : {EPOCHS} | Image size: {IMGSZ} | Batch: {BATCH}")
    print("-" * 60)

    model = YOLO("yolov8n-pose.pt")

    model.train(
        data=str(YAML_PATH.resolve()),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        device=DEVICE,
        workers=0,
        project=str(RUNS_DIR),
        name="slp_pose_v1",
        exist_ok=True,
    )

    best_weights = RUNS_DIR / "slp_pose_v1" / "weights" / "best.pt"
    print("-" * 60)
    print("Training complete!")
    print(f"Best weights saved to: {best_weights}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
