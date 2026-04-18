#!/usr/bin/env python3
"""
STEP 3 — Copy & organise images into YOLO train/val folders.
RGB images copied as-is. IR images converted grayscale → 3-channel BGR.
pip install opencv-python
"""
import shutil, cv2, logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("STEP3-Images")

SLP_ROOT = Path(r"C:\Users\Thiviru\Desktop\ML\Edge AI\Coursework\data\slp_dataset\SLP\danaLab")
OUT_ROOT = Path(r"C:\Users\Thiviru\Desktop\ML\Edge AI\Coursework\data\slp_yolo")

MODALITIES    = ["RGB", "IR"]
COVERS        = ["uncover", "cover1", "cover2"]
TRAIN_CUTOFF  = 82

def run():
    if not SLP_ROOT.exists():
        log.error("SLP_ROOT not found: %s", SLP_ROOT)
        return

    participants = sorted([f for f in SLP_ROOT.iterdir() if f.is_dir()])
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
                    if mod == "IR":
                        img  = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                        img3 = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                        cv2.imwrite(str(dest), img3)
                    else:
                        shutil.copy2(img_path, dest)
                    total += 1

        if pid % 10 == 0:
            log.info("  Processed up to %s | Total images so far: %d", p.name, total)

    log.info("=" * 55)
    log.info("  Total images organised: %d", total)
    log.info("  Saved to: %s", OUT_ROOT / "images")

if __name__ == "__main__":
    run()
