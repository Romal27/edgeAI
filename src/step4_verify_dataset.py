#!/usr/bin/env python3
"""
STEP 4 — Verify YOLO Dataset Integrity

Checks that every image has a matching label file and vice versa.
Reports any orphan labels (no image) or orphan images (no label).

HOW TO USE:
  1. Run AFTER step3_build_dataset.py and step3b_copy_images.py.
  2. Update YOLO_ROOT below to match YOUR machine.
  3. Run: python step4_verify_dataset.py
  4. Fix any mismatches before running step5_train_yolo.py.

Requirements: no extra packages needed (stdlib only)
"""

import logging
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger("STEP4-Verify")

# ── CONFIG — update this path to match YOUR machine ─────────────────────────
# Windows example : r"C:\Users\YourName\Desktop\data\slp_yolo"
# Linux/Mac example: "/home/yourname/data/slp_yolo"
YOLO_ROOT = Path(r"/Users/romallokubalasuriya/EDGE_AI_DEV/edgeAI/data/slp_yolo")
# ─────────────────────────────────────────────────────────────────────────────

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}


def check_split(split):
    """Check image-label pairing for one dataset split. Returns (ok, orphan_lbl, orphan_img)."""
    img_dir = Path(YOLO_ROOT) / split / "images"
    lbl_dir = Path(YOLO_ROOT) / split / "labels"

    if not img_dir.exists():
        log.error("[%s] images/ folder not found: %s", split, img_dir)
        return 0, 0, 0
    if not lbl_dir.exists():
        log.error("[%s] labels/ folder not found: %s", split, lbl_dir)
        return 0, 0, 0

    img_stems = {f.stem for f in img_dir.iterdir() if f.suffix.lower() in IMG_EXTS}
    lbl_stems = {f.stem for f in lbl_dir.iterdir() if f.suffix == ".txt"}

    matched       = img_stems & lbl_stems
    orphan_labels = lbl_stems - img_stems   # labels with no matching image
    orphan_images = img_stems - lbl_stems   # images with no matching label

    log.info("[%s] Images: %d | Labels: %d | Matched pairs: %d",
             split, len(img_stems), len(lbl_stems), len(matched))

    if orphan_labels:
        log.warning("[%s] %d label(s) have NO matching image!", split, len(orphan_labels))
        for ex in sorted(orphan_labels)[:3]:
            log.warning("    e.g. no image for: %s.txt", ex)
        if len(orphan_labels) > 3:
            log.warning("    ... and %d more.", len(orphan_labels) - 3)

    if orphan_images:
        log.warning("[%s] %d image(s) have NO matching label!", split, len(orphan_images))
        for ex in sorted(orphan_images)[:3]:
            log.warning("    e.g. no label for: %s.png", ex)
        if len(orphan_images) > 3:
            log.warning("    ... and %d more.", len(orphan_images) - 3)

    if not orphan_labels and not orphan_images:
        if len(img_stems) == 0 and len(lbl_stems) == 0:
            log.warning(
                "[%s] No images and no labels in folders — run step2 / step3 first.",
                split,
            )
        elif len(matched) == 0:
            log.warning("[%s] No overlapping stems (0 pairs) — check filenames / paths.", split)
        else:
            log.info("[%s] All pairs matched perfectly!", split)

    return len(matched), len(orphan_labels), len(orphan_images)


def run():
    if not Path(YOLO_ROOT).exists():
        log.error("YOLO_ROOT not found: %s", YOLO_ROOT)
        log.error("Please update YOLO_ROOT in this script to match your machine.")
        return

    log.info("Verifying dataset at: %s", YOLO_ROOT)

    total_ok = total_orphan_lbl = total_orphan_img = 0
    for split in ("train", "val"):
        ok, o_lbl, o_img = check_split(split)
        total_ok         += ok
        total_orphan_lbl += o_lbl
        total_orphan_img += o_img

    log.info("=" * 60)
    log.info("  TOTAL matched pairs  : %d", total_ok)
    log.info("  TOTAL orphan labels  : %d", total_orphan_lbl)
    log.info("  TOTAL orphan images  : %d", total_orphan_img)

    if total_orphan_lbl == 0 and total_orphan_img == 0:
        if total_ok == 0:
            log.warning(
                "  No matched pairs — dataset is empty or wrong path. "
                "Do not run step5 until train/val contain images + labels."
            )
        else:
            log.info("  Dataset is clean and ready for step5_train_yolo.py!")
    else:
        log.warning("  Fix the mismatches above before starting training.")


if __name__ == "__main__":
    run()