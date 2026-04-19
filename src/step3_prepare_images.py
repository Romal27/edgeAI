#!/usr/bin/env python3
"""
STEP 3b — Copy & organise images into YOLO train/val folders.

RGB images are copied as-is.
IR images (grayscale PNG) are converted to 3-channel BGR so YOLOv8
can read them without complaints.

Resulting structure:
  data/slp_yolo/
    images/
      train/   <- 00001_RGB_uncover_image_000001.png  etc.
      val/

Requirements:
  pip install opencv-python

HOW TO USE:
  1. Run step2_convert_annotations.py first.
  2. Update SLP_ROOT and OUT_ROOT below to match YOUR machine.
  3. Run: python step3b_copy_images.py
"""

import shutil
import cv2
import logging
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger("STEP3b-Images")

# ── CONFIG — update these paths to match YOUR machine ───────────────────────
# Windows example : Path(r"C:\Users\YourName\Desktop\data\slp_dataset\SLP\danaLab")
# Linux/Mac example: Path("/home/yourname/data/slp_dataset/SLP/danaLab")
SLP_ROOT = Path(r"C:\Users\Thiviru\Desktop\ML\Edge AI\Coursework\data\slp_dataset\SLP\danaLab")
OUT_ROOT = Path(r"C:\Users\Thiviru\Desktop\ML\Edge AI\Coursework\data\slp_yolo")
# ─────────────────────────────────────────────────────────────────────────────

MODALITIES   = ["RGB", "IR"]
COVERS       = ["uncover", "cover1", "cover2"]
TRAIN_CUTOFF = 82   # participants 1-82 -> train, 83-102 -> val


def copy_image(src_path, dst_path, modality):
    """Copy one image; IR images are converted grayscale -> 3-channel BGR."""
    if modality == "IR":
        img = cv2.imread(str(src_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            log.warning("Could not read IR image: %s", src_path)
            return False
        img3 = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        cv2.imwrite(str(dst_path), img3)
    else:
        shutil.copy2(src_path, dst_path)
    return True


def run():
    if not SLP_ROOT.exists():
        log.error("SLP_ROOT not found: %s", SLP_ROOT)
        log.error("Please update SLP_ROOT in this script to match your machine.")
        return

    participants = sorted([f for f in SLP_ROOT.iterdir() if f.is_dir()])
    log.info("Found %d participant folders — copying images ...", len(participants))
    total = 0

    for p in participants:
        pid   = int(p.name)
        split = "train" if pid <= TRAIN_CUTOFF else "val"

        for mod in MODALITIES:
            for cover in COVERS:
                src_folder = p / mod / cover
                if not src_folder.exists():
                    continue
                for img_path in sorted(src_folder.glob("*.png")):
                    unique_name = f"{p.name}_{mod}_{cover}_{img_path.name}"
                    dest = OUT_ROOT / "images" / split / unique_name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if copy_image(img_path, dest, mod):
                        total += 1

        if pid % 10 == 0:
            log.info("  Processed up to participant %s | Total images so far: %d", p.name, total)

    log.info("=" * 60)
    log.info("  Total images organised: %d", total)
    log.info("  Saved to: %s", OUT_ROOT / "images")
    log.info("  Next: run step4_verify_dataset.py")


if __name__ == "__main__":
    run()