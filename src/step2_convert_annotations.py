#!/usr/bin/env python3
"""
STEP 3 — Build YOLO Dataset Structure

Copies label files and matching images into the standard YOLO folder layout:

  data/slp_yolo/
    train/
      images/   <- copied from danaLab/XXXXX/IR/cover/image_XXXXXX.png
      labels/   <- copied from data/slp_yolo/labels/train/
    val/
      images/
      labels/

HOW TO USE:
  1. Run step2_convert_annotations.py first to generate label files.
  2. Update SLP_ROOT, YOLO_ROOT, and MODALITY below to match YOUR machine.
  3. Run: python step3_build_dataset.py
"""

import os
import shutil
import logging
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger("STEP3-Build")

# ── CONFIG — update these paths to match YOUR machine ───────────────────────
# Windows example : r"C:\Users\YourName\Desktop\data\slp_dataset\SLP\danaLab"
# Linux/Mac example: "/home/yourname/data/slp_dataset/SLP/danaLab"
SLP_ROOT  = r"C:\Users\Thiviru\Desktop\ML\Edge AI\Coursework\data\slp_dataset\SLP\danaLab"
YOLO_ROOT = r"C:\Users\Thiviru\Desktop\ML\Edge AI\Coursework\data\slp_yolo"
MODALITY  = "IR"   # "IR" or "RGB" — which image modality to copy
# ─────────────────────────────────────────────────────────────────────────────


def process_split(split):
    """Copy labels and matching images for one dataset split (train/val)."""
    src_lbl_dir = Path(YOLO_ROOT) / "labels" / split
    dst_lbl_dir = Path(YOLO_ROOT) / split / "labels"
    dst_img_dir = Path(YOLO_ROOT) / split / "images"

    dst_lbl_dir.mkdir(parents=True, exist_ok=True)
    dst_img_dir.mkdir(parents=True, exist_ok=True)

    if not src_lbl_dir.exists():
        log.error("Source label folder not found: %s", src_lbl_dir)
        log.error("Run step2_convert_annotations.py first.")
        return

    label_files = sorted(src_lbl_dir.glob("*.txt"))
    log.info("[%s] Processing %d label files ...", split, len(label_files))

    moved = copied = missing = skipped = 0

    for lbl_path in label_files:
        # Filename format: 00001_IR_uncover_image_000001.txt
        stem  = lbl_path.stem
        parts = stem.split("_")

        if len(parts) < 5:
            log.warning("Unexpected label filename format: %s", lbl_path.name)
            skipped += 1
            continue

        participant = parts[0]   # "00001"
        condition   = parts[2]   # "uncover" / "cover1" / "cover2"
        frame_num   = parts[4]   # "000001"

        # Copy label file into YOLO split/labels/
        shutil.copy2(lbl_path, dst_lbl_dir / lbl_path.name)
        moved += 1

        # Source image: danaLab/00001/IR/uncover/image_000001.png
        src_img = Path(SLP_ROOT) / participant / MODALITY / condition / f"image_{frame_num}.png"
        dst_img = dst_img_dir / f"{stem}.png"

        if src_img.exists():
            shutil.copy2(src_img, dst_img)
            copied += 1
        else:
            log.warning("Image not found: %s", src_img)
            missing += 1

    log.info(
        "[%s] Labels copied: %d | Images copied: %d | Missing: %d | Skipped: %d",
        split, moved, copied, missing, skipped
    )
    if missing > 0:
        log.warning("[%s] %d images missing — check MODALITY and SLP_ROOT.", split, missing)


def run():
    if not Path(SLP_ROOT).exists():
        log.error("SLP_ROOT not found: %s", SLP_ROOT)
        log.error("Please update SLP_ROOT in this script to match your machine.")
        return

    for split in ("train", "val"):
        process_split(split)

    log.info("=" * 60)
    log.info("  Dataset build complete.")
    log.info("  Next: run step4_verify_dataset.py to confirm everything looks correct.")


if __name__ == "__main__":
    run()