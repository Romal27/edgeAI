"""
Flask Dashboard App
===================
Runs on the Raspberry Pi 5 and exposes the caregiver dashboard:

  * GET  /                - HTML dashboard
  * GET  /video_feed      - MJPEG stream (annotated by PostureEngine)
  * GET  /api/status      - current system_state (also pushes telemetry)
  * POST /api/toggle      - flip monitoring_active
  * POST /api/alert       - record + publish a manual alert
  * GET  /api/alerts      - alert log
  * POST /api/threshold   - update posture thresholds {ankle, wrist}

On import the module wires together SensorManager, PostureEngine,
AlertEngine, AWSPublisher and Picamera2, then starts a background thread
that polls sensors + alerts every 5 seconds and mirrors state to the
cloud. All hardware deps are imported lazily so the module still loads
on a development Mac.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from typing import Optional

from flask import Flask, Response, jsonify, render_template, request

# Make `from src.*` imports work when running the app from project root
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.alert_engine import AlertEngine, SEVERITY_WARNING  # noqa: E402
from src.aws_publisher import AWSPublisher  # noqa: E402
from src.posture_engine import PostureEngine  # noqa: E402
from src.sensor_manager import SensorManager  # noqa: E402

log = logging.getLogger(__name__)

try:
    import cv2  # type: ignore
except Exception:
    cv2 = None  # type: ignore

try:
    import numpy as np  # type: ignore
except Exception:
    np = None  # type: ignore

try:
    from picamera2 import Picamera2  # type: ignore
    _PICAM_AVAILABLE = True
except Exception:
    Picamera2 = None  # type: ignore
    _PICAM_AVAILABLE = False


# ── Config ───────────────────────────────────────────────────────────────────
MODEL_PATH = os.getenv("EDGEAI_MODEL_PATH", os.path.join(_PROJECT_ROOT, "models", "best.onnx"))
if not os.path.isabs(MODEL_PATH):
    MODEL_PATH = os.path.join(_PROJECT_ROOT, MODEL_PATH)

AWS_CLIENT_ID = os.getenv("EDGEAI_CLIENT_ID", "EdgeAI-RaspberryPi")
FLASK_PORT = int(os.getenv("EDGEAI_FLASK_PORT", "5001"))
BACKGROUND_LOOP_INTERVAL_S = 5.0
FRAME_WIDTH, FRAME_HEIGHT = 640, 480
JPEG_QUALITY = 80


# ── Flask + shared state ─────────────────────────────────────────────────────
app = Flask(__name__)

system_state = {
    "posture_status":    "Initializing",
    "ankle_egress":      False,
    "wrist_reach":       False,
    "person_detected":   False,
    "confidence":        0.0,
    "body_temp":         0.0,
    "room_temp":         0.0,
    "humidity":          0.0,
    "pir_motion":        False,
    "imu_magnitude":     0.0,
    "monitoring_active": True,
    "aws_connected":     False,
    "inference_ms":      0.0,
    "timestamp":         "",
}
state_lock = threading.Lock()


# ── Component initialisation ─────────────────────────────────────────────────
sensor_manager = SensorManager(pir_pin=17, dht_pin_name="D4", poll_interval_s=1.0)
sensor_manager.start()

posture_engine = PostureEngine(
    model_path=MODEL_PATH,
    input_size=(640, 640),
    conf_thresh=0.50,
    kp_conf_thresh=0.30,
    ankle_frac=0.70,
    wrist_frac=0.25,
)

alert_engine = AlertEngine(buzzer_pin=18)

aws_publisher = AWSPublisher(
    client_id=AWS_CLIENT_ID,
    cert_path=os.path.join(
        _PROJECT_ROOT,
        "certs",
        "db20f2ac4f1cc615105c6a7d65fe75f66558ac2b99f911f289ef746bfd0cbcf6-certificate.pem.crt",
    ),
    key_path=os.path.join(
        _PROJECT_ROOT,
        "certs",
        "db20f2ac4f1cc615105c6a7d65fe75f66558ac2b99f911f289ef746bfd0cbcf6-private.pem.key",
    ),
    ca_path=os.path.join(_PROJECT_ROOT, "certs", "AmazonRootCA1.pem"),
)


# ── Camera ───────────────────────────────────────────────────────────────────
_camera: Optional["Picamera2"] = None
_camera_lock = threading.Lock()


def _init_camera() -> None:
    global _camera
    if not _PICAM_AVAILABLE:
        log.warning("picamera2 unavailable - /video_feed will be disabled.")
        return
    try:
        cam = Picamera2()
        cfg = cam.create_video_configuration(
            main={"size": (FRAME_WIDTH, FRAME_HEIGHT), "format": "RGB888"}
        )
        cam.configure(cfg)
        cam.start()
        time.sleep(2.0)  # warmup
        _camera = cam
        log.info("Picamera2 started %dx%d", FRAME_WIDTH, FRAME_HEIGHT)
    except Exception as e:
        log.warning("Picamera2 init failed: %s", e)
        _camera = None


_init_camera()


# ── Helpers ──────────────────────────────────────────────────────────────────
def _derive_posture_label(analysis: dict) -> str:
    if not analysis.get("person_detected"):
        return "NO PERSON DETECTED"
    if analysis.get("ankle_egress"):
        return "ANKLE EGRESS"
    if analysis.get("wrist_reach"):
        return "WRIST REACH"
    return "NORMAL"


def _update_state(**values) -> None:
    with state_lock:
        system_state.update(values)
        system_state["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")


def _capture_frame():
    """Return a BGR frame suitable for OpenCV, or None if camera is unavailable."""
    if _camera is None or np is None or cv2 is None:
        return None
    with _camera_lock:
        try:
            rgb = _camera.capture_array()
        except Exception as e:
            log.debug("Camera capture failed: %s", e)
            return None
    try:
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def _apply_commands() -> None:
    for cmd in aws_publisher.get_pending_commands():
        action = cmd.get("action")
        if action == "toggle_monitoring":
            with state_lock:
                system_state["monitoring_active"] = not system_state["monitoring_active"]
            log.info("AWS toggle_monitoring -> %s", system_state["monitoring_active"])
        elif action == "set_threshold":
            ankle = cmd.get("ankle")
            wrist = cmd.get("wrist")
            posture_engine.set_thresholds(ankle=ankle, wrist=wrist)


# ── Background loop ──────────────────────────────────────────────────────────
def _background_loop() -> None:
    log.info("Background telemetry loop started (every %.1fs)", BACKGROUND_LOOP_INTERVAL_S)
    while True:
        try:
            _apply_commands()

            sensor_data = sensor_manager.get_data()

            with state_lock:
                analysis = {
                    "ankle_egress":    system_state["ankle_egress"],
                    "wrist_reach":     system_state["wrist_reach"],
                    "person_detected": system_state["person_detected"],
                    "confidence":      system_state["confidence"],
                }

            _update_state(
                body_temp=sensor_data.get("body_temp", 0.0),
                room_temp=sensor_data.get("room_temp", 0.0),
                humidity=sensor_data.get("humidity", 0.0),
                pir_motion=sensor_data.get("pir_motion", False),
                imu_magnitude=sensor_data.get("imu_magnitude", 0.0),
                aws_connected=aws_publisher.is_connected,
            )

            alert = alert_engine.evaluate(analysis, sensor_data)
            if alert.get("triggered"):
                aws_publisher.publish_alert(alert)
                log.info("Alert fired: %s / %s", alert["severity"], alert["reason"])

            with state_lock:
                telemetry = dict(system_state)
            aws_publisher.publish_telemetry(telemetry)

        except Exception as e:
            log.exception("Background loop iteration failed: %s", e)

        time.sleep(BACKGROUND_LOOP_INTERVAL_S)


_bg_thread = threading.Thread(target=_background_loop, name="DashboardBG", daemon=True)
_bg_thread.start()


# ── Routes ───────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("dashboard.html")


def _mjpeg_generator():
    placeholder_delay = 0.2
    while True:
        frame = _capture_frame()
        if frame is None:
            time.sleep(placeholder_delay)
            continue

        with state_lock:
            monitoring = system_state["monitoring_active"]

        if monitoring:
            annotated, analysis = posture_engine.infer(frame)
            _update_state(
                ankle_egress=analysis.get("ankle_egress", False),
                wrist_reach=analysis.get("wrist_reach", False),
                person_detected=analysis.get("person_detected", False),
                confidence=float(analysis.get("confidence", 0.0)),
                inference_ms=float(analysis.get("inference_ms", 0.0)),
                posture_status=_derive_posture_label(analysis),
            )
            frame = annotated
        else:
            _update_state(posture_status="MONITORING PAUSED")

        if cv2 is None:
            time.sleep(placeholder_delay)
            continue
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        if not ok:
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
        )


@app.route("/video_feed")
def video_feed():
    return Response(
        _mjpeg_generator(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/api/status")
def api_status():
    with state_lock:
        payload = dict(system_state)
    payload["aws_connected"] = aws_publisher.is_connected
    aws_publisher.publish_telemetry(payload)
    return jsonify(payload)


@app.route("/api/toggle", methods=["POST"])
def api_toggle():
    with state_lock:
        system_state["monitoring_active"] = not system_state["monitoring_active"]
        payload = dict(system_state)
    return jsonify(payload)


@app.route("/api/alert", methods=["POST"])
def api_alert():
    alert = alert_engine.record_manual()
    aws_publisher.publish_alert(alert)
    alert_engine.trigger_buzzer(SEVERITY_WARNING)
    return jsonify({"status": "ok", "alert": alert})


@app.route("/api/alerts")
def api_alerts():
    return jsonify(alert_engine.get_alert_log())


@app.route("/api/threshold", methods=["POST"])
def api_threshold():
    data = request.get_json(silent=True) or {}
    ankle = data.get("ankle")
    wrist = data.get("wrist")
    posture_engine.set_thresholds(ankle=ankle, wrist=wrist)
    a, w = posture_engine.get_thresholds()
    return jsonify({"status": "ok", "ankle": a, "wrist": w})


# ── Cleanup on shutdown ──────────────────────────────────────────────────────
def shutdown() -> None:
    """Called by main.py on KeyboardInterrupt."""
    log.info("Shutting down Flask components...")
    try:
        sensor_manager.stop()
    except Exception:
        pass
    try:
        alert_engine.cleanup()
    except Exception:
        pass
    try:
        if _camera is not None:
            _camera.stop()
    except Exception:
        pass
    try:
        aws_publisher.disconnect()
    except Exception:
        pass


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    try:
        app.run(host="0.0.0.0", port=FLASK_PORT, threaded=True, debug=False)
    finally:
        shutdown()
