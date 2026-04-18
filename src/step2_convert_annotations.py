#!/usr/bin/env python3
"""
STEP 2 — Convert SLP .mat annotations to YOLO .txt format
SLP uses 14 LSP joints. YOLOv8-Pose uses 17 COCO joints.
Maps 14 SLP joints to 17 COCO positions, pads missing joints as invisible.

LSP 14-joint order (SLP):
  0:R_ankle  1:R_knee   2:R_hip    3:L_hip    4:L_knee   5:L_ankle
  6:R_wrist  7:R_elbow  8:R_shldr  9:L_shldr  10:L_elbow 11:L_wrist
  12:Thorax  13:Head_top

COCO 17-joint order (YOLOv8):
  0:Nose     1:L_eye    2:R_eye    3:L_ear    4:R_ear
  5:L_shldr  6:R_shldr  7:L_elbow  8:R_elbow  9:L_wrist  10:R_wrist
  11:L_hip   12:R_hip   13:L_knee  14:R_knee  15:L_ankle 16:R_ankle
"""
import numpy as np
import scipy.io as sio
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("STEP2-Convert")

SLP_ROOT = Path(r"C:\Users\Thiviru\Desktop\ML\Edge AI\Coursework\data\slp_dataset\SLP\danaLab")
OUT_ROOT = Path(r"C:\Users\Thiviru\Desktop\ML\Edge AI\Coursework\data\slp_yolo")

IMG_W, IMG_H   = 576, 1024
COVERS         = ["uncover", "cover1", "cover2"]
COVER_FRAMES   = 45
TRAIN_CUTOFF   = 82   # 82 train, 20 val out of 102 total

# COCO index : LSP index (None = not in SLP, pad as invisible)
LSP_TO_COCO = {
    0:  None,  # Nose
    1:  None,  # L_eye
    2:  None,  # R_eye
    3:  None,  # L_ear
    4:  None,  # R_ear
    5:  9,     # L_shoulder
    6:  8,     # R_shoulder
    7:  10,    # L_elbow
    8:  7,     # R_elbow
    9:  11,    # L_wrist    ← ALERT keypoint
    10: 6,     # R_wrist    ← ALERT keypoint
    11: 3,     # L_hip
    12: 2,     # R_hip
    13: 4,     # L_knee
    14: 1,     # R_knee
    15: 5,     # L_ankle    ← ALERT keypoint
    16: 0,     # R_ankle    ← ALERT keypoint
}

def load_mat_joints(mat_path):
    mat = sio.loadmat(str(mat_path))
    for key in mat:
        if not key.startswith("_"):
            return mat[key]
    raise KeyError(f"No valid key in {mat_path}")

def lsp_to_coco_row(lsp_frame):
    kpts = []
    for coco_idx in range(17):
        lsp_idx = LSP_TO_COCO[coco_idx]
        if lsp_idx is None:
            kpts.append((0.0, 0.0, 0))
        else:
            x   = float(lsp_frame[0, lsp_idx])
            y   = float(lsp_frame[1, lsp_idx])
            occ = int(lsp_frame[2, lsp_idx])
            vis = 0 if occ == 1 else 2
            x_n = max(0.0, min(1.0, x / IMG_W))
            y_n = max(0.0, min(1.0, y / IMG_H))
            kpts.append((x_n, y_n, vis))
    return kpts

def write_yolo_label(label_path, kpts):
    label_path.parent.mkdir(parents=True, exist_ok=True)
    xs = [k[0] * IMG_W for k in kpts if k[2] > 0]
    ys = [k[1] * IMG_H for k in kpts if k[2] > 0]
    if not xs:
        return
    cx = (((min(xs) + max(xs)) / 2) / IMG_W)
    cy = (((min(ys) + max(ys)) / 2) / IMG_H)
    bw = min(1.0, ((max(xs) - min(xs)) / IMG_W) * 1.10)
    bh = min(1.0, ((max(ys) - min(ys)) / IMG_H) * 1.10)
    kpt_str = " ".join(f"{x:.6f} {y:.6f} {v}" for x, y, v in kpts)
    with open(label_path, "w") as f:
        f.write(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} {kpt_str}\n")

def process_modality(p_dir, modality, split):
    mat_file = p_dir / f"joints_gt_{modality}.mat"
    if not mat_file.exists():
        log.warning("Missing: %s", mat_file)
        return 0
    try:
        joints = load_mat_joints(mat_file)
    except Exception as e:
        log.error("Failed to load %s: %s", mat_file, e)
        return 0
    written = 0
    for cover_idx, cover in enumerate(COVERS):
        frame_start = cover_idx * COVER_FRAMES
        frame_end   = frame_start + COVER_FRAMES
        img_folder  = p_dir / modality / cover
        img_files   = sorted(img_folder.glob("*.png")) if img_folder.exists() else []
        for local_idx, frame_idx in enumerate(range(frame_start, min(frame_end, joints.shape[2]))):
            kpts = lsp_to_coco_row(joints[:, :, frame_idx])
            img_name = img_files[local_idx].stem if local_idx < len(img_files) else f"frame_{frame_idx:05d}"
            unique   = f"{p_dir.name}_{modality}_{cover}_{img_name}"
            write_yolo_label(OUT_ROOT / "labels" / split / f"{unique}.txt", kpts)
            written += 1
    return written

def run():
    if not SLP_ROOT.exists():
        log.error("SLP_ROOT not found: %s", SLP_ROOT)
        return
    participants = sorted([f for f in SLP_ROOT.iterdir() if f.is_dir()])
    total = 0
    for p in participants:
        pid   = int(p.name)
        split = "train" if pid <= TRAIN_CUTOFF else "val"
        for mod in ["RGB", "IR"]:
            n = process_modality(p, mod, split)
            total += n
            log.info("  %s | %s | %s → %d labels", p.name, mod, split, n)
    log.info("=" * 55)
    log.info("  Total label files written: %d", total)
    log.info("  Saved to: %s", OUT_ROOT / "labels")

if __name__ == "__main__":
    run()
