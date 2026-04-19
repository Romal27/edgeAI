# step3_build_dataset.py — copy labels + images into YOLO train/val layout
import logging
import shutil
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("step3_build_dataset")

# ── CONFIG — paths relative to repo root if you run: python src/step3_build_dataset.py ──
SLP_ROOT = Path(r"/Users/romallokubalasuriya/EDGE_AI_DEV/edgeAI/data/slp_dataset/SLP/danaLab")
YOLO_ROOT = Path(r"/Users/romallokubalasuriya/EDGE_AI_DEV/edgeAI/data/slp_yolo")
MODALITY = "IR"  # "IR" or "RGB"


def build_split(split: str) -> bool:
    """
    Copy from YOLO_ROOT/labels/{split}/*.txt into YOLO_ROOT/{split}/labels/
    and pair images from SLP_ROOT/{participant}/{MODALITY}/{cover}/image_{frame}.png.
    Returns False if source label directory is missing.
    """
    src_lbl_dir = YOLO_ROOT / "labels" / split
    dst_lbl_dir = YOLO_ROOT / split / "labels"
    dst_img_dir = YOLO_ROOT / split / "images"

    dst_lbl_dir.mkdir(parents=True, exist_ok=True)
    dst_img_dir.mkdir(parents=True, exist_ok=True)

    if not src_lbl_dir.is_dir():
        log.error("Source label dir not found: %s", src_lbl_dir)
        log.error(
            "Step 3 expects YOLO .txt labels here already. Run your annotation "
            "conversion first (e.g. step2: SLP .mat → data/slp_yolo/labels/%s/*.txt), "
            "then re-run this script.",
            split,
        )
        return False

    label_files = sorted(f for f in src_lbl_dir.iterdir() if f.suffix == ".txt")
    log.info("[%s] Processing %d label files ...", split, len(label_files))

    moved = copied = missing = skipped = 0
    for lbl_path in label_files:
        stem = lbl_path.stem
        parts = stem.split("_")
        if len(parts) < 5:
            log.warning("Unexpected label format: %s", lbl_path.name)
            skipped += 1
            continue

        participant = parts[0]
        condition = parts[2]
        frame_num = parts[4]

        shutil.copy2(lbl_path, dst_lbl_dir / lbl_path.name)
        moved += 1

        src_img = SLP_ROOT / participant / MODALITY / condition / f"image_{frame_num}.png"
        dst_img = dst_img_dir / f"{stem}.png"

        if src_img.is_file():
            shutil.copy2(src_img, dst_img)
            copied += 1
        else:
            log.warning("NOT FOUND: %s", src_img)
            missing += 1

    log.info(
        "[%s] Labels copied: %d | Images copied: %d | Missing: %d | Skipped: %d",
        split,
        moved,
        copied,
        missing,
        skipped,
    )
    return True


def main() -> int:
    if not SLP_ROOT.is_dir():
        log.error("SLP_ROOT not found: %s", SLP_ROOT)
        return 1

    ok_train = build_split("train")
    ok_val = build_split("val")

    if not ok_train and not ok_val:
        log.error(
            "Nothing built. Create label folders with .txt files first, e.g.:\n"
            "  %s\n"
            "  %s",
            YOLO_ROOT / "labels" / "train",
            YOLO_ROOT / "labels" / "val",
        )
        return 1

    if ok_train and ok_val:
        log.info("Build finished. Run: python src/step4_verify_dataset.py")
    else:
        log.warning("One split failed (see errors above). Fix labels then re-run.")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
