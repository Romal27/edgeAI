#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════╗
║  Edge AI Patient Monitoring System — RASPBERRY Pi 5 VERSION      ║
║  Platform : Raspberry Pi 5 (headless, no display)                ║
║  Model    : YOLOv8n-Pose (ONNX)                                  ║
║  Purpose  : Live bed-egress detection + GPIO alert               ║
╚══════════════════════════════════════════════════════════════════╝

SETUP (run once on the Pi):
  pip install onnxruntime opencv-python-headless numpy RPi.GPIO

WIRING:
  GPIO 17  (pin 11) → LED anode via 220 Ω resistor → GND
  GPIO 27  (pin 13) → Buzzer + → GND

RUN:
  python bed_egress_monitor_Pi.py

WORKFLOW:
  1. Run bed_egress_monitor_PC.py on your PC first.
  2. Press SPACE in the PC window to print calibrated thresholds.
  3. Copy those values into ANKLE_Y_THRESHOLD_FRACTION and
     WRIST_Y_THRESHOLD_FRACTION below.
  4. Transfer this file + the ONNX model to the Pi and run it.
"""

import time
import logging

import cv2
import numpy as np
import onnxruntime as ort

# GPIO import — gracefully skipped if not on a real Pi
try:
    import RPi.GPIO as GPIO
    GPIO_AVAILABLE = True
except ImportError:
    GPIO_AVAILABLE = False

# ── CONFIG — update these to match YOUR setup ────────────────────────────────
# Windows example : not needed (Pi only)
# Pi path example : "/home/pi/bed_monitor/models/yolov8n-pose.onnx"
MODEL_PATH   = "/home/pi/bed_monitor/models/yolov8n-pose.onnx"
CAMERA_INDEX = 0          # 0 = Pi Camera via libcamera; try 1 for USB webcam
INPUT_SIZE   = (320, 320) # 320 is faster on Pi; use 640 for better accuracy

CONF_THRESHOLD    = 0.50  # minimum person detection confidence
KP_CONF_THRESHOLD = 0.30  # minimum keypoint visibility confidence

# ── PASTE CALIBRATED VALUES FROM PC SCRIPT HERE ──────────────────────────────
ANKLE_Y_THRESHOLD_FRACTION = 0.70   # <- copy from PC: press SPACE in PC window
WRIST_Y_THRESHOLD_FRACTION = 0.25   # <- copy from PC: press SPACE in PC window
# ─────────────────────────────────────────────────────────────────────────────

# GPIO pin numbers (BCM mode)
GPIO_LED    = 17   # LED alert pin
GPIO_BUZZER = 27   # buzzer alert pin

# Alert timing
ALERT_DURATION_S = 2.0   # seconds to keep LED + buzzer ON per alert
ALERT_COOLDOWN_S = 5.0   # seconds before alert can re-trigger
# ─────────────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("PatientMonitor-Pi")

# ── COCO-17 KEYPOINT INDICES ─────────────────────────────────────────────────
KP_LEFT_WRIST  = 9;  KP_RIGHT_WRIST  = 10
KP_LEFT_ANKLE  = 15; KP_RIGHT_ANKLE  = 16


# ── GPIO SETUP ───────────────────────────────────────────────────────────────
def setup_gpio():
    if not GPIO_AVAILABLE:
        log.warning("RPi.GPIO not available — running in simulation mode (no real pins).")
        return
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(GPIO_LED,    GPIO.OUT, initial=GPIO.LOW)
    GPIO.setup(GPIO_BUZZER, GPIO.OUT, initial=GPIO.LOW)
    log.info("GPIO initialised: LED=pin%d  BUZZER=pin%d", GPIO_LED, GPIO_BUZZER)


def trigger_alert():
    """Fire LED + buzzer for ALERT_DURATION_S seconds."""
    if not GPIO_AVAILABLE:
        log.info("[SIM] GPIO alert triggered (LED + buzzer)")
        return
    GPIO.output(GPIO_LED,    GPIO.HIGH)
    GPIO.output(GPIO_BUZZER, GPIO.HIGH)
    time.sleep(ALERT_DURATION_S)
    GPIO.output(GPIO_LED,    GPIO.LOW)
    GPIO.output(GPIO_BUZZER, GPIO.LOW)


def cleanup_gpio():
    if GPIO_AVAILABLE:
        GPIO.cleanup()


# ── ONNX INFERENCE ENGINE ────────────────────────────────────────────────────
class PoseDetector:
    """
    YOLOv8-Pose ONNX output layout: [1, 56, 8400] -> transposed to [8400, 56]
      [0..3] = cx, cy, w, h  (letterboxed pixel space)
      [4]    = object confidence
      [5..55]= 17 keypoints x (x, y, visibility_score)
    """

    def __init__(self, model_path: str, input_size=(320, 320)):
        self.input_size = input_size
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            model_path, opts, providers=["CPUExecutionProvider"]
        )
        self.input_name  = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        log.info("Model loaded: %s", model_path)

    def preprocess(self, frame: np.ndarray):
        """Letterbox resize + normalise to [0, 1] float32 tensor."""
        h, w = frame.shape[:2]
        tw, th = self.input_size
        scale = min(tw / w, th / h)
        nw, nh = int(w * scale), int(h * scale)
        pad_x = (tw - nw) // 2
        pad_y = (th - nh) // 2

        canvas = np.full((th, tw, 3), 114, dtype=np.uint8)
        canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = cv2.resize(
            frame, (nw, nh), interpolation=cv2.INTER_LINEAR
        )
        tensor = (canvas[:, :, ::-1]
                  .transpose(2, 0, 1)
                  .astype(np.float32) / 255.0)
        return np.expand_dims(tensor, 0), scale, pad_x, pad_y

    def postprocess(self, raw, scale, pad_x, pad_y, conf_thresh):
        """Filter detections and un-project from letterbox back to frame coords."""
        preds = raw[0].T                          # [8400, 56]
        preds = preds[preds[:, 4] > conf_thresh]
        if len(preds) == 0:
            return []

        results = []
        for pred in preds:
            cx, cy, bw, bh, conf = pred[:5]
            cx = (cx - pad_x) / scale
            cy = (cy - pad_y) / scale
            bw /= scale
            bh /= scale

            keypoints = []
            for i in range(17):
                b  = 5 + i * 3
                kx = (pred[b]     - pad_x) / scale
                ky = (pred[b + 1] - pad_y) / scale
                kc =  pred[b + 2]
                keypoints.append((float(kx), float(ky), float(kc)))

            results.append({
                "bbox"      : (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2),
                "confidence": float(conf),
                "keypoints" : keypoints,
            })

        results.sort(key=lambda d: d["confidence"], reverse=True)
        return results[:5]

    def infer(self, frame: np.ndarray, conf_thresh: float):
        tensor, s, px, py = self.preprocess(frame)
        raw = self.session.run([self.output_name], {self.input_name: tensor})[0]
        return self.postprocess(raw, s, px, py, conf_thresh)


# ── KEYPOINT ANALYSIS ────────────────────────────────────────────────────────
def analyse_keypoints(detections, frame_h, kp_conf_thresh, ankle_frac, wrist_frac):
    """
    Alert condition 1 — ANKLE EGRESS:
        Either ankle Y > ankle_frac * frame_h

    Alert condition 2 — WRIST RAIL-REACH:
        Either wrist Y < wrist_frac * frame_h
    """
    ankle_thresh = frame_h * ankle_frac
    wrist_thresh = frame_h * wrist_frac
    ankle_egress = False
    wrist_reach  = False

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

    return {"ankle_egress": ankle_egress, "wrist_reach": wrist_reach}


# ── MAIN LOOP ────────────────────────────────────────────────────────────────
def main():
    log.info("=" * 54)
    log.info(" Edge AI Patient Monitor - Raspberry Pi Mode")
    log.info("=" * 54)

    setup_gpio()
    detector = PoseDetector(MODEL_PATH, INPUT_SIZE)

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 15)   # 15 fps is realistic on Pi CPU

    if not cap.isOpened():
        log.error("Could not open camera index %d. Try CAMERA_INDEX = 1.", CAMERA_INDEX)
        cleanup_gpio()
        return

    log.info("Camera open. Monitoring started. Press Ctrl+C to stop.")
    log.info("Ankle threshold fraction : %.2f", ANKLE_Y_THRESHOLD_FRACTION)
    log.info("Wrist threshold fraction : %.2f", WRIST_Y_THRESHOLD_FRACTION)

    last_alert_t = 0.0
    prev_t       = time.time()
    frame_count  = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.05)
                continue

            detections = detector.infer(frame, CONF_THRESHOLD)
            analysis   = analyse_keypoints(
                detections, frame.shape[0], KP_CONF_THRESHOLD,
                ANKLE_Y_THRESHOLD_FRACTION, WRIST_Y_THRESHOLD_FRACTION,
            )

            alert_needed = analysis["ankle_egress"] or analysis["wrist_reach"]
            now          = time.time()

            if alert_needed and (now - last_alert_t) > ALERT_COOLDOWN_S:
                if analysis["ankle_egress"]:
                    log.warning("ALERT: Ankle egress detected!")
                if analysis["wrist_reach"]:
                    log.warning("ALERT: Wrist rail-reach detected!")
                trigger_alert()
                last_alert_t = now

            # Log FPS every 30 frames
            frame_count += 1
            if frame_count % 30 == 0:
                fps = 30.0 / max(now - prev_t, 1e-6)
                prev_t = now
                log.info("Running... FPS: %.1f | Persons: %d", fps, len(detections))

    except KeyboardInterrupt:
        log.info("Stopped by user (Ctrl+C).")
    finally:
        cap.release()
        cleanup_gpio()
        log.info("Camera and GPIO released. Goodbye.")


if __name__ == "__main__":
    main()
