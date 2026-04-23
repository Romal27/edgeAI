"""
Posture Engine
==============
YOLOv8-Pose ONNX inference wrapper used by the Flask dashboard to decide
whether a bedridden patient is attempting to leave the bed (ankle egress)
or reaching for the rails (wrist reach).

The engine is intentionally *rule based*: the ONNX model only produces
keypoints + bounding boxes, and this file converts those geometric values
into booleans using two calibrated Y-fractions of the frame height:

    ankle_egress  -> either ankle Y > ANKLE_Y_THRESHOLD_FRACTION * h
    wrist_reach   -> either wrist Y < WRIST_Y_THRESHOLD_FRACTION * h

Hardware-heavy imports (cv2, onnxruntime, numpy) are required at runtime
on the Pi but guarded so the file can at least be syntax-checked on a
development Mac without them.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import List, Dict, Tuple, Optional

log = logging.getLogger(__name__)

try:
    import numpy as np  # type: ignore
except Exception:
    np = None  # type: ignore

try:
    import cv2  # type: ignore
except Exception:
    cv2 = None  # type: ignore

try:
    import onnxruntime as ort  # type: ignore
except Exception:
    ort = None  # type: ignore


# ── COCO-17 keypoint indices ─────────────────────────────────────────────────
KP_NOSE          = 0
KP_LEFT_EYE      = 1
KP_RIGHT_EYE     = 2
KP_LEFT_EAR      = 3
KP_RIGHT_EAR     = 4
KP_LEFT_SHOULDER = 5
KP_RIGHT_SHOULDER = 6
KP_LEFT_ELBOW    = 7
KP_RIGHT_ELBOW   = 8
KP_LEFT_WRIST    = 9
KP_RIGHT_WRIST   = 10
KP_LEFT_HIP      = 11
KP_RIGHT_HIP     = 12
KP_LEFT_KNEE     = 13
KP_RIGHT_KNEE    = 14
KP_LEFT_ANKLE    = 15
KP_RIGHT_ANKLE   = 16

SKELETON_PAIRS: List[Tuple[int, int]] = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]


class PostureEngine:
    """YOLOv8-Pose ONNX wrapper + rule-based bed-egress / wrist-reach logic."""

    def __init__(
        self,
        model_path: str = "models/best.onnx",
        input_size: Tuple[int, int] = (640, 640),
        conf_thresh: float = 0.50,
        kp_conf_thresh: float = 0.30,
        ankle_frac: float = 0.70,
        wrist_frac: float = 0.25,
    ) -> None:
        self.model_path = model_path
        self.input_size = input_size
        self.conf_thresh = float(conf_thresh)
        self.kp_conf_thresh = float(kp_conf_thresh)

        self._lock = threading.Lock()
        self.ankle_frac = float(ankle_frac)
        self.wrist_frac = float(wrist_frac)

        self.session: Optional["ort.InferenceSession"] = None
        self.input_name: Optional[str] = None
        self.output_name: Optional[str] = None

        self._load_model()

    # ── Model loading ───────────────────────────────────────────────────────
    def _load_model(self) -> None:
        if ort is None:
            log.error("onnxruntime unavailable - PostureEngine will not run inference.")
            return
        if not os.path.exists(self.model_path):
            log.error("ONNX model not found at %s", self.model_path)
            return
        try:
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.session = ort.InferenceSession(
                self.model_path, opts, providers=["CPUExecutionProvider"]
            )
            self.input_name  = self.session.get_inputs()[0].name
            self.output_name = self.session.get_outputs()[0].name
            log.info("PostureEngine loaded model: %s", self.model_path)
        except Exception as e:
            log.exception("Failed to load ONNX model: %s", e)
            self.session = None

    # ── Threshold API (dynamic from cloud command) ──────────────────────────
    def set_thresholds(self, ankle: Optional[float] = None, wrist: Optional[float] = None) -> None:
        with self._lock:
            if ankle is not None:
                self.ankle_frac = float(ankle)
            if wrist is not None:
                self.wrist_frac = float(wrist)
        log.info("Thresholds updated - ankle=%.2f wrist=%.2f", self.ankle_frac, self.wrist_frac)

    def get_thresholds(self) -> Tuple[float, float]:
        with self._lock:
            return self.ankle_frac, self.wrist_frac

    # ── Preprocessing ───────────────────────────────────────────────────────
    def preprocess(self, frame):
        """Letterbox BGR frame to model input size and return (tensor, scale, pad_x, pad_y)."""
        if np is None or cv2 is None:
            raise RuntimeError("numpy and opencv are required for preprocess().")
        h, w = frame.shape[:2]
        tw, th = self.input_size
        scale = min(tw / w, th / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        pad_x = (tw - nw) // 2
        pad_y = (th - nh) // 2

        canvas = np.full((th, tw, 3), 114, dtype=np.uint8)
        canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = cv2.resize(
            frame, (nw, nh), interpolation=cv2.INTER_LINEAR
        )
        # BGR -> RGB, HWC -> CHW, uint8 -> float32 [0, 1]
        tensor = (
            canvas[:, :, ::-1]
            .transpose(2, 0, 1)
            .astype(np.float32)
            / 255.0
        )
        return np.expand_dims(tensor, 0), scale, pad_x, pad_y

    # ── Postprocessing ──────────────────────────────────────────────────────
    def postprocess(
        self,
        raw_output,
        scale: float,
        pad_x: int,
        pad_y: int,
        conf_thresh: Optional[float] = None,
    ) -> List[Dict]:
        """Decode raw ONNX output [1, 56, 8400] into de-projected detections."""
        if np is None:
            return []
        conf = self.conf_thresh if conf_thresh is None else float(conf_thresh)
        preds = raw_output[0].T  # [8400, 56]
        preds = preds[preds[:, 4] > conf]
        if len(preds) == 0:
            return []

        results: List[Dict] = []
        for pred in preds:
            cx, cy, bw, bh, det_conf = pred[:5]
            cx = (cx - pad_x) / scale
            cy = (cy - pad_y) / scale
            bw /= scale
            bh /= scale

            keypoints = []
            for i in range(17):
                b = 5 + i * 3
                kx = (pred[b]     - pad_x) / scale
                ky = (pred[b + 1] - pad_y) / scale
                kc = pred[b + 2]
                keypoints.append((float(kx), float(ky), float(kc)))

            results.append(
                {
                    "bbox": (
                        float(cx - bw / 2),
                        float(cy - bh / 2),
                        float(cx + bw / 2),
                        float(cy + bh / 2),
                    ),
                    "confidence": float(det_conf),
                    "keypoints": keypoints,
                }
            )

        results.sort(key=lambda d: d["confidence"], reverse=True)
        return results[:5]

    # ── Rule-based analysis ─────────────────────────────────────────────────
    def analyse_keypoints(
        self,
        detections: List[Dict],
        frame_h: int,
        kp_conf_thresh: Optional[float] = None,
    ) -> Dict:
        thresh = self.kp_conf_thresh if kp_conf_thresh is None else float(kp_conf_thresh)
        with self._lock:
            ankle_frac = self.ankle_frac
            wrist_frac = self.wrist_frac

        ankle_line = frame_h * ankle_frac
        wrist_line = frame_h * wrist_frac

        ankle_egress = False
        wrist_reach  = False
        best_conf = 0.0

        for det in detections:
            best_conf = max(best_conf, det["confidence"])
            kps = det["keypoints"]
            la, ra = kps[KP_LEFT_ANKLE], kps[KP_RIGHT_ANKLE]
            lw, rw = kps[KP_LEFT_WRIST], kps[KP_RIGHT_WRIST]

            if la[2] >= thresh and la[1] > ankle_line:
                ankle_egress = True
            if ra[2] >= thresh and ra[1] > ankle_line:
                ankle_egress = True
            if lw[2] >= thresh and lw[1] < wrist_line:
                wrist_reach = True
            if rw[2] >= thresh and rw[1] < wrist_line:
                wrist_reach = True

        return {
            "ankle_egress":    bool(ankle_egress),
            "wrist_reach":     bool(wrist_reach),
            "person_detected": len(detections) > 0,
            "confidence":      float(best_conf),
        }

    # ── Drawing ─────────────────────────────────────────────────────────────
    def draw_skeleton(self, frame, detections: List[Dict], analysis: Dict):
        """Overlay skeleton, bbox, threshold lines and status banner onto frame."""
        if cv2 is None:
            return frame
        h, w = frame.shape[:2]

        with self._lock:
            ankle_frac = self.ankle_frac
            wrist_frac = self.wrist_frac

        ankle_y = int(h * ankle_frac)
        wrist_y = int(h * wrist_frac)
        cv2.line(frame, (0, ankle_y), (w, ankle_y), (0, 0, 255), 1)
        cv2.line(frame, (0, wrist_y), (w, wrist_y), (0, 255, 255), 1)

        ankle_color = (0, 0, 255) if analysis.get("ankle_egress") else (255, 128, 0)
        wrist_color = (0, 255, 0) if analysis.get("wrist_reach")  else (255, 128, 0)
        gray = (200, 200, 200)

        for det in detections:
            x1, y1, x2, y2 = map(int, det["bbox"])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 200), 2)
            cv2.putText(
                frame,
                f"{det['confidence']:.2f}",
                (x1, max(0, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 200, 200),
                1,
            )

            kps = det["keypoints"]
            for a, b in SKELETON_PAIRS:
                if kps[a][2] >= self.kp_conf_thresh and kps[b][2] >= self.kp_conf_thresh:
                    cv2.line(
                        frame,
                        (int(kps[a][0]), int(kps[a][1])),
                        (int(kps[b][0]), int(kps[b][1])),
                        gray,
                        2,
                    )

            for idx, (kx, ky, kc) in enumerate(kps):
                if kc < self.kp_conf_thresh:
                    continue
                if idx in (KP_LEFT_ANKLE, KP_RIGHT_ANKLE):
                    color = ankle_color
                elif idx in (KP_LEFT_WRIST, KP_RIGHT_WRIST):
                    color = wrist_color
                else:
                    color = (255, 128, 0)
                cv2.circle(frame, (int(kx), int(ky)), 4, color, -1)

        # Status banner
        if analysis.get("ankle_egress"):
            label, banner = "ANKLE EGRESS", (0, 0, 255)
        elif analysis.get("wrist_reach"):
            label, banner = "WRIST REACH", (0, 165, 255)
        elif analysis.get("person_detected"):
            label, banner = "NORMAL", (0, 200, 0)
        else:
            label, banner = "NO PERSON", (120, 120, 120)

        cv2.rectangle(frame, (0, 0), (w, 30), banner, -1)
        cv2.putText(
            frame, label, (10, 21),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
        )
        return frame

    # ── Full pipeline ───────────────────────────────────────────────────────
    def infer(self, frame) -> Tuple[object, Dict]:
        """Run pre/post/analyse/draw. Returns (annotated_frame, analysis_dict)."""
        if self.session is None or np is None or cv2 is None:
            analysis = {
                "ankle_egress":    False,
                "wrist_reach":     False,
                "person_detected": False,
                "confidence":      0.0,
                "inference_ms":    0.0,
            }
            return frame, analysis

        try:
            tensor, scale, pad_x, pad_y = self.preprocess(frame)
            t0 = time.time()
            raw = self.session.run([self.output_name], {self.input_name: tensor})[0]
            infer_ms = (time.time() - t0) * 1000.0
            detections = self.postprocess(raw, scale, pad_x, pad_y)
            analysis = self.analyse_keypoints(detections, frame.shape[0])
            analysis["inference_ms"] = float(infer_ms)
            annotated = self.draw_skeleton(frame, detections, analysis)
            return annotated, analysis
        except Exception as e:
            log.exception("Inference pipeline failed: %s", e)
            return frame, {
                "ankle_egress":    False,
                "wrist_reach":     False,
                "person_detected": False,
                "confidence":      0.0,
                "inference_ms":    0.0,
            }
