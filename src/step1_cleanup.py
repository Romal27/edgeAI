#!/usr/bin/env python3
"""
STEP 1 — SLP Dataset Cleanup
Deletes everything EXCEPT: RGB/, IR/, joints_gt_RGB.mat, joints_gt_IR.mat
RUN WITH DRY_RUN=True FIRST, then set DRY_RUN=False to actually delete.
"""
import shutil, logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("STEP1-Cleanup")

SLP_ROOT = Path(r"C:\Users\Thiviru\Desktop\ML\Edge AI\Coursework\data\slp_dataset\SLP\danaLab")

DRY_RUN = False   # ← Change to False after reviewing dry-run output

KEEP_FOLDERS = {"RGB", "IR"}
KEEP_FILES   = {"joints_gt_RGB.mat", "joints_gt_IR.mat"}

def run():
    if not SLP_ROOT.exists():
        log.error("Path not found: %s", SLP_ROOT)
        return

    participants = sorted([f for f in SLP_ROOT.iterdir() if f.is_dir()])
    log.info("Found %d participant folders | Mode: %s", len(participants), "DRY RUN" if DRY_RUN else "LIVE DELETE")

    deleted_folders = deleted_files = kept = 0

    for p in participants:
        for sub in p.iterdir():
            if sub.is_dir():
                if sub.name in KEEP_FOLDERS:
                    log.info("  KEEP folder  → %s/%s", p.name, sub.name)
                    kept += 1
                else:
                    log.warning("  DELETE folder→ %s/%s", p.name, sub.name)
                    if not DRY_RUN:
                        shutil.rmtree(sub)
                    deleted_folders += 1
            elif sub.is_file():
                if sub.name in KEEP_FILES:
                    log.info("  KEEP file    → %s/%s", p.name, sub.name)
                    kept += 1
                else:
                    log.warning("  DELETE file  → %s/%s", p.name, sub.name)
                    if not DRY_RUN:
                        sub.unlink()
                    deleted_files += 1

    log.info("=" * 55)
    log.info("  Kept: %d | Folders deleted: %d | Files deleted: %d", kept, deleted_folders, deleted_files)
    if DRY_RUN:
        log.info("  DRY RUN done — set DRY_RUN=False to actually delete")
    else:
        log.info("  Cleanup complete")

if __name__ == "__main__":
    run()
