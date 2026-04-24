#!/usr/bin/env python3
"""
Edge AI Patient Monitoring - Main Entry Point
=============================================
Boots the Flask dashboard + background services on a Raspberry Pi 5.
Run from the project root:

    python main.py

Performs a few startup sanity checks:
  * Ensures models/best.onnx exists (hard failure - we need the model).
  * Warns if any AWS IoT cert is missing (keeps running in offline mode).
  * Initialises logging, imports the Flask app, and serves on 0.0.0.0:5000.
  * On Ctrl+C, stops the sensor thread, cleans up the buzzer, stops the
    camera and disconnects the MQTT client.
"""

from __future__ import annotations

import logging
import os
import sys


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.getenv("EDGEAI_MODEL_PATH", os.path.join(PROJECT_ROOT, "models", "best.onnx"))
if not os.path.isabs(MODEL_PATH):
    MODEL_PATH = os.path.join(PROJECT_ROOT, MODEL_PATH)

FLASK_PORT = int(os.getenv("EDGEAI_FLASK_PORT", "5001"))
CERT_PATHS = [
    os.path.join(
        PROJECT_ROOT,
        "certs",
        "db20f2ac4f1cc615105c6a7d65fe75f66558ac2b99f911f289ef746bfd0cbcf6-certificate.pem.crt",
    ),
    os.path.join(
        PROJECT_ROOT,
        "certs",
        "db20f2ac4f1cc615105c6a7d65fe75f66558ac2b99f911f289ef746bfd0cbcf6-private.pem.key",
    ),
    os.path.join(PROJECT_ROOT, "certs", "AmazonRootCA1.pem"),
]


BANNER = r"""
============================================================
  Edge AI Patient Monitoring - Raspberry Pi 5
  Dashboard  : http://<pi-ip>:{port}
  Telemetry  : edgeai/sensors   (publish)
  Alerts     : edgeai/alerts    (publish)
  Commands   : edgeai/commands  (subscribe)
============================================================
"""


def _check_prereqs() -> bool:
    """Return True if we can proceed. Prints human-readable diagnostics."""
    ok = True

    if not os.path.exists(MODEL_PATH):
        print(f"[FATAL] ONNX model not found at {MODEL_PATH}")
        print("        Copy your trained weights to models/best.onnx and retry.")
        ok = False
    else:
        print(f"[OK]    Model found: {MODEL_PATH}")

    missing_certs = [p for p in CERT_PATHS if not os.path.exists(p)]
    if missing_certs:
        print("[WARN]  AWS IoT cert files missing - MQTT will run offline:")
        for p in missing_certs:
            print(f"         - {p}")
    else:
        print("[OK]    AWS IoT certs present")

    return ok


def main() -> int:
    print(BANNER.format(port=FLASK_PORT))

    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    log = logging.getLogger("edgeai.main")

    if not _check_prereqs():
        return 1

    # Import lazily so the sanity checks run before any hardware is touched.
    from src.flask_app.app import app, shutdown

    log.info("Starting Flask server on 0.0.0.0:%d", FLASK_PORT)
    try:
        app.run(host="0.0.0.0", port=FLASK_PORT, threaded=True, debug=False, use_reloader=False)
    except KeyboardInterrupt:
        print("\n[INFO] Ctrl+C received - shutting down gracefully...")
    except Exception as e:
        log.exception("Fatal error in Flask server: %s", e)
        return 2
    finally:
        try:
            shutdown()
        except Exception:
            pass
        print("[INFO] Edge AI Patient Monitor stopped. Goodbye.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
