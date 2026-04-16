
"""
╔══════════════════════════════════════════════════════════════════╗
║   Edge AI Patient Monitoring System — PC DEVELOPMENT VERSION    ║
║   Platform : Windows / macOS / Linux PC                         ║
║   Model    : YOLOv8n-Pose / YOLO11-Pose  (ONNX)                ║
║   Purpose  : Calibrate thresholds before deploying to RPi 5     ║
╚══════════════════════════════════════════════════════════════════╝

SETUP (run once in your terminal / command prompt):
    pip install ultralytics onnxruntime opencv-python numpy

EXPORT YOUR MODEL (run once — produces yolov8n-pose.onnx):
    python -c "
    from ultralytics import YOLO
    model = YOLO('yolov8n-pose.pt')
    model.export(format='onnx', imgsz=640, opset=17, simplify=True)
    "

RUN:
    python bed_egress_monitor_PC.py

CONTROLS (OpenCV window):
    Q          — quit
    A / Z      — raise / lower ANKLE threshold line
    W / S      — raise / lower WRIST threshold line
    SPACE      — print current threshold values to console
"""

import cv2
import numpy as np
import onnxruntime as ort
import time
import logging

# ───────────────────────────────────────────────────────────────────
# CONFIGURATION  ← Tune these values; copy finals to the Pi script
# ───────────────────────────────────────────────────────────────────
MODEL_PATH        = "../models/yolov8n-pose.onnx"  # must be in the same folder
CAMERA_INDEX      = 0                     # 0 = first webcam on your PC
INPUT_SIZE        = (640, 640)

CONF_THRESHOLD    = 0.50                  # person detection confidence
KP_CONF_THRESHOLD = 0.30                  # keypoint visibility confidence

# Y-fraction thresholds (0.0 = top, 1.0 = bottom of frame)
# ↓ Ankles crossing BELOW this line → bed-egress alert
ANKLE_Y_THRESHOLD_FRACTION = 0.70
# ↑ Wrists crossing ABOVE this line → rail-reach alert
WRIST_Y_THRESHOLD_FRACTION = 0.25

# ───────────────────────────────────────────────────────────────────
# LOGGING
# ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("PatientMonitor-PC")

# ───────────────────────────────────────────────────────────────────
# COCO-17 KEYPOINT INDICES
# ───────────────────────────────────────────────────────────────────
KP_LEFT_SHOULDER  = 5;  KP_RIGHT_SHOULDER = 6
KP_LEFT_ELBOW     = 7;  KP_RIGHT_ELBOW    = 8
KP_LEFT_WRIST     = 9;  KP_RIGHT_WRIST    = 10
KP_LEFT_HIP       = 11; KP_RIGHT_HIP      = 12
KP_LEFT_KNEE      = 13; KP_RIGHT_KNEE     = 14
KP_LEFT_ANKLE     = 15; KP_RIGHT_ANKLE    = 16

SKELETON_PAIRS = [
    (0,1),(0,2),(1,3),(2,4),
    (5,6),(5,7),(7,9),(6,8),(8,10),
    (5,11),(6,12),(11,12),
    (11,13),(13,15),(12,14),(14,16),
]

# ───────────────────────────────────────────────────────────────────
# ONNX INFERENCE ENGINE
# ───────────────────────────────────────────────────────────────────
class PoseDetector:
    """
    YOLOv8-Pose ONNX output layout  →  [1, 56, 8400]
    Transposed to [8400, 56]:
      [0..3]  = cx, cy, w, h  (letterboxed pixel space)
      [4]     = object confidence
      [5..55] = 17 keypoints x (x, y, visibility_score)
                 keypoint i starts at offset  5 + i*3
    """

    def __init__(self, model_path: str, input_size=(640, 640)):
        self.input_size = input_size
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            model_path, opts, providers=["CPUExecutionProvider"]
        )
        self.input_name  = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        log.info("Model loaded: %s", model_path)

    # ── Pre-processing: letterbox + normalise ──────────────────────
    def preprocess(self, frame: np.ndarray):
        h, w        = frame.shape[:2]
        tw, th      = self.input_size
        scale       = min(tw / w, th / h)
        nw, nh      = int(w * scale), int(h * scale)
        pad_x       = (tw - nw) // 2
        pad_y       = (th - nh) // 2

        canvas      = np.full((th, tw, 3), 114, dtype=np.uint8)
        canvas[pad_y:pad_y+nh, pad_x:pad_x+nw] = cv2.resize(
            frame, (nw, nh), interpolation=cv2.INTER_LINEAR
        )
        tensor = (canvas[:, :, ::-1]
                    .transpose(2, 0, 1)
                    .astype(np.float32) / 255.0)
        return np.expand_dims(tensor, 0), scale, pad_x, pad_y

    # ── Post-processing: filter + unproject ───────────────────────
    def postprocess(self, raw, scale, pad_x, pad_y, conf_thresh):
        preds = raw[0].T                         # [8400, 56]
        preds = preds[preds[:, 4] > conf_thresh]
        if len(preds) == 0:
            return []

        results = []
        for pred in preds:
            cx, cy, bw, bh, conf = pred[:5]
            cx = (cx - pad_x) / scale
            cy = (cy - pad_y) / scale
            bw /= scale;  bh /= scale

            keypoints = []
            for i in range(17):
                b  = 5 + i * 3
                kx = (pred[b    ] - pad_x) / scale
                ky = (pred[b + 1] - pad_y) / scale
                kc =  pred[b + 2]
                keypoints.append((float(kx), float(ky), float(kc)))

            results.append({
                "bbox"      : (cx-bw/2, cy-bh/2, cx+bw/2, cy+bh/2),
                "confidence": float(conf),
                "keypoints" : keypoints,
            })

        results.sort(key=lambda d: d["confidence"], reverse=True)
        return results[:5]

    def infer(self, frame, conf_thresh):
        tensor, s, px, py = self.preprocess(frame)
        raw = self.session.run(
            [self.output_name], {self.input_name: tensor}
        )[0]
        return self.postprocess(raw, s, px, py, conf_thresh)


# ───────────────────────────────────────────────────────────────────
# KEYPOINT ANALYSIS
# ───────────────────────────────────────────────────────────────────
def analyse_keypoints(detections, frame_h, kp_conf_thresh,
                       ankle_frac, wrist_frac):
    """
    Alert condition 1 — ANKLE EGRESS:
        Either ankle Y  >  ankle_frac x frame_h
        (foot slides toward bottom edge of fisheye view)

    Alert condition 2 — WRIST RAIL-REACH:
        Either wrist Y  <  wrist_frac x frame_h
        (hand reaches upward toward bed side-rail)
    """
    ankle_thresh = frame_h * ankle_frac
    wrist_thresh = frame_h * wrist_frac

    ankle_egress = False
    wrist_reach  = False
    details      = []

    for det in detections:
        kps = det["keypoints"]
        la, ra = kps[KP_LEFT_ANKLE],  kps[KP_RIGHT_ANKLE]
        lw, rw = kps[KP_LEFT_WRIST],  kps[KP_RIGHT_WRIST]

        if la[2] >= kp_conf_thresh and la[1] > ankle_thresh:
            ankle_egress = True
        if ra[2] >= kp_conf_thresh and ra[1] > ankle_thresh:
            ankle_egress = True
        if lw[2] >= kp_conf_thresh and lw[1] < wrist_thresh:
            wrist_reach = True
        if rw[2] >= kp_conf_thresh and rw[1] < wrist_thresh:
            wrist_reach = True

        details.append({
            "conf"        : round(det["confidence"], 2),
            "left_ankle"  : {"y": round(la[1],1), "vis": round(la[2],2)},
            "right_ankle" : {"y": round(ra[1],1), "vis": round(ra[2],2)},
            "left_wrist"  : {"y": round(lw[1],1), "vis": round(lw[2],2)},
            "right_wrist" : {"y": round(rw[1],1), "vis": round(rw[2],2)},
            "ankle_thresh": round(ankle_thresh, 1),
            "wrist_thresh": round(wrist_thresh, 1),
        })

    return {
        "ankle_egress": ankle_egress,
        "wrist_reach" : wrist_reach,
        "details"     : details,
    }


# ───────────────────────────────────────────────────────────────────
# VISUALISATION
# ───────────────────────────────────────────────────────────────────
_KP_HIGHLIGHT = {
    KP_LEFT_ANKLE:  (0,   0, 255),
    KP_RIGHT_ANKLE: (0,   0, 255),
    KP_LEFT_WRIST:  (0, 255,   0),
    KP_RIGHT_WRIST: (0, 255,   0),
}

def draw_frame(frame, detections, analysis, ankle_frac, wrist_frac, fps):
    vis = frame.copy()
    h, w = vis.shape[:2]

    ankle_y = int(h * ankle_frac)
    wrist_y = int(h * wrist_frac)

    # Threshold lines
    cv2.line(vis, (0, ankle_y), (w, ankle_y), (0, 100, 255), 2)
    cv2.putText(vis, f"Ankle zone (A/Z) [{ankle_frac:.2f}]",
                (8, ankle_y - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 140, 255), 1)

    cv2.line(vis, (0, wrist_y), (w, wrist_y), (50, 220, 50), 2)
    cv2.putText(vis, f"Wrist zone (W/S) [{wrist_frac:.2f}]",
                (8, wrist_y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (50, 220, 50), 1)

    # Skeleton + keypoints
    for det in detections:
        kps = det["keypoints"]
        for (i, j) in SKELETON_PAIRS:
            if kps[i][2] > KP_CONF_THRESHOLD and kps[j][2] > KP_CONF_THRESHOLD:
                cv2.line(vis,
                         (int(kps[i][0]), int(kps[i][1])),
                         (int(kps[j][0]), int(kps[j][1])),
                         (200, 200, 200), 1)
        for idx, (kx, ky, kc) in enumerate(kps):
            if kc > KP_CONF_THRESHOLD:
                colour = _KP_HIGHLIGHT.get(idx, (200, 200, 200))
                radius = 7 if idx in _KP_HIGHLIGHT else 3
                cv2.circle(vis, (int(kx), int(ky)), radius, colour, -1)

    # Status banner
    alerts = []
    if analysis["ankle_egress"]: alerts.append("ANKLE EGRESS")
    if analysis["wrist_reach"]:  alerts.append("WRIST REACH")
    status_txt = "  |  ".join(alerts) if alerts else "OK  - no egress detected"
    status_col = (0, 0, 220) if alerts else (0, 200, 80)

    cv2.rectangle(vis, (0, 0), (w, 34), (20, 20, 20), -1)
    cv2.putText(vis, status_txt, (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_col, 2)
    cv2.putText(vis, f"FPS: {fps:.1f}  Persons: {len(detections)}",
                (w - 205, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

    # Help bar
    cv2.rectangle(vis, (0, h - 22), (w, h), (20, 20, 20), -1)
    cv2.putText(vis, "Q=quit  A/Z=ankle line  W/S=wrist line  SPACE=print thresholds",
                (8, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 150, 150), 1)
    return vis


# ───────────────────────────────────────────────────────────────────
# MAIN LOOP
# ───────────────────────────────────────────────────────────────────
def main():
    log.info("=" * 54)
    log.info("  Edge AI Patient Monitor  -  PC Calibration Mode")
    log.info("=" * 54)

    detector = PoseDetector(MODEL_PATH, INPUT_SIZE)

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS,          30)

    if not cap.isOpened():
        log.error("Could not open camera index %d. Try CAMERA_INDEX = 1.", CAMERA_INDEX)
        return

    ankle_frac = ANKLE_Y_THRESHOLD_FRACTION
    wrist_frac = WRIST_Y_THRESHOLD_FRACTION
    STEP       = 0.02

    prev_t = time.time()
    fps    = 0.0

    log.info("Camera open. Press Q in the window to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue

        detections = detector.infer(frame, CONF_THRESHOLD)

        analysis = analyse_keypoints(
            detections, frame.shape[0], KP_CONF_THRESHOLD,
            ankle_frac, wrist_frac
        )

        if analysis["ankle_egress"]:
            log.warning("ALERT: Ankle egress  ->  would trigger GPIO 17 + buzzer on Pi")
        if analysis["wrist_reach"]:
            log.warning("ALERT: Wrist rail-reach  ->  would trigger GPIO 17 + buzzer on Pi")

        now    = time.time()
        fps    = 0.9 * fps + 0.1 * (1.0 / max(now - prev_t, 1e-6))
        prev_t = now

        vis = draw_frame(frame, detections, analysis, ankle_frac, wrist_frac, fps)
        cv2.imshow("Patient Monitor  -  PC Mode", vis)

        key = cv2.waitKey(1) & 0xFF
        if   key == ord('q'):
            break
        elif key == ord('a'):
            ankle_frac = max(0.05, ankle_frac - STEP)
        elif key == ord('z'):
            ankle_frac = min(0.99, ankle_frac + STEP)
        elif key == ord('w'):
            wrist_frac = max(0.01, wrist_frac - STEP)
        elif key == ord('s'):
            wrist_frac = min(0.95, wrist_frac + STEP)
        elif key == ord(' '):
            print("\n" + "-" * 44)
            print("  Copy these into bed_egress_monitor.py (Pi):")
            print(f"  ANKLE_Y_THRESHOLD_FRACTION = {ankle_frac:.2f}")
            print(f"  WRIST_Y_THRESHOLD_FRACTION = {wrist_frac:.2f}")
            print("-" * 44 + "\n")

    cap.release()
    cv2.destroyAllWindows()
    log.info("Closed. Final calibrated values:")
    log.info("  ANKLE_Y_THRESHOLD_FRACTION = %.2f", ankle_frac)
    log.info("  WRIST_Y_THRESHOLD_FRACTION = %.2f", wrist_frac)


if __name__ == "__main__":
    main()
