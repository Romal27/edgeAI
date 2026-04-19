#!/usr/bin/env python3
"""
STEP 2 — SLP joints_gt*.mat → YOLOv8-Pose label .txt files

Reads per-participant `joints_gt_IR.mat` or `joints_gt_RGB.mat` (SLP danaLab layout),
maps 14 labelled joints to COCO-17 order, and writes one YOLO pose line per frame.

Output layout (required by step3_build_dataset.py):
  YOLO_ROOT/labels/train/*.txt
  YOLO_ROOT/labels/val/*.txt

Train/val split matches SLP_RD (danaLab): participants 00001–00090 → train,
00091–00102 → val.

Reference: ostadabbas/SLP-Dataset-and-Code `data/SLP_RD.py` (joint order, mat layout).

Requires: scipy, numpy  (install: pip install scipy numpy)
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("step2_convert")

# ── CONFIG (match step3_build_dataset.py / your machine) ─────────────────────
SLP_ROOT = Path(r"/Users/romallokubalasuriya/EDGE_AI_DEV/edgeAI/data/slp_dataset/SLP/danaLab")
YOLO_ROOT = Path(r"/Users/romallokubalasuriya/EDGE_AI_DEV/edgeAI/data/slp_yolo")
MODALITY = "IR"  # "IR" → joints_gt_IR.mat + IR image size; "RGB" → joints_gt_RGB.mat

# SLP_RD danaLab: train subjects 1..TRAIN_SUBJECT_MAX, val TRAIN_SUBJECT_MAX+1..102
TRAIN_SUBJECT_MAX = 90

COVERS = ("uncover", "cover1", "cover2")
N_FRAMES = 45

# Image size [H, W] from SLP_RD.sizes (used to normalise YOLO coordinates)
IMG_SIZE_HW = {
    "IR": (120, 160),
    "RGB": (576, 1024),
}

# COCO-17 index order (Ultralytics): nose, eyes, ears, shoulders, elbows, wrists,
# hips, knees, ankles. Each tuple: (source_slp14_index_or_None, use_xy).
# SLP 14 order (indices 0..13) — see SLP_RD.joints_name in upstream repo.

# COCO 17: map each COCO joint to SLP14 index or None (eyes/ears not in SLP)
COCO17_FROM_SLP14: tuple[int | None, ...] = (
    13,
    None,
    None,
    None,
    None,  # nose approximated from Head; eyes/ears missing
    9,
    8,  # L_Shoulder, R_Shoulder
    10,
    7,  # L_Elbow, R_Elbow
    11,
    6,  # L_Wrist, R_Wrist
    3,
    2,  # L_Hip, R_Hip
    4,
    1,  # L_Knee, R_Knee
    5,
    0,  # L_Ankle, R_Ankle
)


def _load_joints_per_frame(participant_dir: Path, modality: str) -> np.ndarray | None:
    """Return array (n_frm, 14, 3) in pixel space, 0-based x/y, or None if missing."""
    mat_name = f"joints_gt_{modality}.mat"
    mat_path = participant_dir / mat_name
    if not mat_path.is_file():
        log.warning("Missing %s in %s", mat_name, participant_dir.name)
        return None
    raw = loadmat(mat_path)["joints_gt"]  # 3 x 14 x 45
    if raw.ndim != 3 or raw.shape[1] != 14:
        log.error("Unexpected joints_gt shape %s in %s", raw.shape, mat_path)
        return None
    # Same as SLP_RD: -> (n_frm, n_jt, 3)
    jt = np.transpose(raw, (2, 1, 0)).astype(np.float64)
    # SLP stores 1-based pixel coordinates in released data
    jt[..., :2] = jt[..., :2] - 1.0
    return jt


def _slp14_to_coco17_xyv(jt_frm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    jt_frm: (14, 3) x,y,(z or extra)
    Returns xy (17, 2) pixel, vis (17,) with 0=missing, 2=labelled (YOLO style).
    """
    H, W = IMG_SIZE_HW[MODALITY]
    xy = np.zeros((17, 2), dtype=np.float64)
    vis = np.zeros(17, dtype=np.float64)

    for coco_i, slp_i in enumerate(COCO17_FROM_SLP14):
        if slp_i is None:
            continue
        x, y = float(jt_frm[slp_i, 0]), float(jt_frm[slp_i, 1])
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        # clip to image bounds (SLP occasionally has small drift)
        x = float(np.clip(x, 0.0, W - 1.0))
        y = float(np.clip(y, 0.0, H - 1.0))
        xy[coco_i, 0] = x
        xy[coco_i, 1] = y
        vis[coco_i] = 2.0

    # Thorax (12) — not a COCO keypoint; optional refinement: skip
    # Nose uses Head only (already set). Pelvis / torso midpoints omitted (v=0).

    return xy, vis


def _bbox_from_xyv(xy: np.ndarray, vis: np.ndarray, margin: float = 0.08) -> tuple[float, float, float, float]:
    """Normalised cx, cy, w, h (YOLO). Uses only vis>0 keypoints."""
    H, W = IMG_SIZE_HW[MODALITY]
    m = vis > 0
    if not np.any(m):
        return 0.5, 0.5, 0.2, 0.2
    xs = xy[m, 0]
    ys = xy[m, 1]
    xmin, xmax = xs.min(), xs.max()
    ymin, ymax = ys.min(), ys.max()
    bw = max(xmax - xmin, 1.0)
    bh = max(ymax - ymin, 1.0)
    pad_w = bw * margin
    pad_h = bh * margin
    xmin = max(0.0, xmin - pad_w)
    xmax = min(float(W), xmax + pad_w)
    ymin = max(0.0, ymin - pad_h)
    ymax = min(float(H), ymax + pad_h)
    bw = xmax - xmin
    bh = ymax - ymin
    cx = (xmin + xmax) / 2.0
    cy = (ymin + ymax) / 2.0
    return cx / W, cy / H, bw / W, bh / H


def _yolo_pose_line(xy: np.ndarray, vis: np.ndarray, bbox: tuple[float, float, float, float]) -> str:
    H, W = IMG_SIZE_HW[MODALITY]
    cx, cy, bw, bh = bbox
    parts: list[str] = ["0", f"{cx:.6f}", f"{cy:.6f}", f"{bw:.6f}", f"{bh:.6f}"]
    for i in range(17):
        nx = xy[i, 0] / W
        ny = xy[i, 1] / H
        parts.append(f"{nx:.6f}")
        parts.append(f"{ny:.6f}")
        parts.append(f"{int(vis[i])}")
    return " ".join(parts)


def _participant_id(folder_name: str) -> int | None:
    if len(folder_name) != 5 or not folder_name.isdigit():
        return None
    return int(folder_name)


def main() -> int:
    if MODALITY not in IMG_SIZE_HW:
        log.error("MODALITY must be IR or RGB, got %s", MODALITY)
        return 1
    if not SLP_ROOT.is_dir():
        log.error("SLP_ROOT not found: %s", SLP_ROOT)
        return 1

    out_train = YOLO_ROOT / "labels" / "train"
    out_val = YOLO_ROOT / "labels" / "val"
    out_train.mkdir(parents=True, exist_ok=True)
    out_val.mkdir(parents=True, exist_ok=True)

    written = 0
    skipped = 0

    for pdir in sorted(SLP_ROOT.iterdir(), key=lambda p: p.name):
        if not pdir.is_dir():
            continue
        pid = _participant_id(pdir.name)
        if pid is None:
            continue
        split_dir = out_train if pid <= TRAIN_SUBJECT_MAX else out_val

        jt_all = _load_joints_per_frame(pdir, MODALITY)
        if jt_all is None:
            skipped += 1
            continue

        for cov in COVERS:
            for frm_idx in range(N_FRAMES):  # 0..44 -> image_000001 .. image_000045
                frame_1based = frm_idx + 1
                stem = f"{pdir.name}_{MODALITY}_{cov}_image_{frame_1based:06d}"
                jt_frm = jt_all[frm_idx]
                xy, vis = _slp14_to_coco17_xyv(jt_frm)
                bbox = _bbox_from_xyv(xy, vis)
                line = _yolo_pose_line(xy, vis, bbox)
                out_path = split_dir / f"{stem}.txt"
                out_path.write_text(line + "\n", encoding="utf-8")
                written += 1

        if pid % 20 == 0:
            log.info("Processed participant %s (%s)", pdir.name, split_dir.name)

    log.info("Wrote %d label files under %s and %s", written, out_train, out_val)
    if skipped:
        log.warning("Skipped %d participant folders (missing mat)", skipped)
    log.info("Next: python src/step3_build_dataset.py")
    return 0 if written else 1


if __name__ == "__main__":
    sys.exit(main())
