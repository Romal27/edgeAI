"""
Alert Engine
============
Converts PostureEngine analyses and raw sensor readings into CRITICAL /
WARNING alerts, rings the MH-FMD buzzer on BCM GPIO 18 (LOW-LEVEL TRIGGER),
and keeps a small in-memory alert log for the dashboard + cloud.

Rules:
  CRITICAL -> ankle_egress OR wrist_reach
  WARNING  -> body_temp > 38.5 degC
  WARNING  -> imu_magnitude > 2.0 g (sudden movement)

A simple per-reason cooldown prevents the same alert from being re-fired
within ALERT_COOLDOWN_S seconds.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from typing import Deque, Dict, List, Optional

log = logging.getLogger(__name__)

try:
    from gpiozero import DigitalOutputDevice  # type: ignore
    _GPIOZERO_AVAILABLE = True
except Exception:
    DigitalOutputDevice = None  # type: ignore
    _GPIOZERO_AVAILABLE = False


ALERT_COOLDOWN_S = 10.0
MAX_LOG_ENTRIES  = 20

SEVERITY_CRITICAL = "CRITICAL"
SEVERITY_WARNING  = "WARNING"
SEVERITY_MANUAL   = "MANUAL"


class AlertEngine:
    """Evaluates alerts, rings the buzzer, and maintains an alert log."""

    def __init__(self, buzzer_pin: int = 18, body_temp_max: float = 38.5,
                 imu_magnitude_max: float = 2.0) -> None:
        self.buzzer_pin = buzzer_pin
        self.body_temp_max = float(body_temp_max)
        self.imu_magnitude_max = float(imu_magnitude_max)

        self._lock = threading.Lock()
        self._last_fired: Dict[str, float] = {}
        self._alert_log: Deque[Dict] = deque(maxlen=MAX_LOG_ENTRIES)
        self._buzzer = None
        self._buzzer_thread: Optional[threading.Thread] = None

        self._init_buzzer()

    # ── Buzzer ──────────────────────────────────────────────────────────────
    def _init_buzzer(self) -> None:
        if not _GPIOZERO_AVAILABLE:
            log.warning("gpiozero unavailable - buzzer disabled.")
            return
        try:
            # MH-FMD is LOW-LEVEL TRIGGER, so active_high=False
            self._buzzer = DigitalOutputDevice(
                self.buzzer_pin, active_high=False, initial_value=False
            )
            log.info("Buzzer ready on GPIO %d (active_low)", self.buzzer_pin)
        except Exception as e:
            log.warning("Buzzer init failed: %s", e)
            self._buzzer = None

    def _pulse(self, on_time: float, off_time: float, count: int) -> None:
        if self._buzzer is None:
            return
        try:
            for _ in range(count):
                self._buzzer.on()
                time.sleep(on_time)
                self._buzzer.off()
                time.sleep(off_time)
        except Exception as e:
            log.warning("Buzzer pulse failed: %s", e)

    def trigger_buzzer(self, severity: str) -> None:
        """Fire the buzzer pattern for the given severity in a background thread."""
        if self._buzzer is None:
            return

        if severity == SEVERITY_CRITICAL:
            pattern = (0.1, 0.1, 5)
        elif severity == SEVERITY_WARNING:
            pattern = (0.2, 0.2, 3)
        else:
            pattern = (0.3, 0.3, 2)

        thread = threading.Thread(
            target=self._pulse, args=pattern, name="Buzzer", daemon=True
        )
        self._buzzer_thread = thread
        thread.start()

    # ── Evaluation ──────────────────────────────────────────────────────────
    def _cooldown_ok(self, reason: str, now: float) -> bool:
        last = self._last_fired.get(reason, 0.0)
        if (now - last) < ALERT_COOLDOWN_S:
            return False
        self._last_fired[reason] = now
        return True

    def evaluate(self, analysis: Dict, sensor_data: Dict) -> Dict:
        """Check analysis + sensor readings. Returns a single alert dict.

        The returned dict always has the same shape so callers can treat it
        uniformly; ``triggered`` is False when nothing fires.
        """
        now = time.time()
        timestamp = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(now))

        reason: Optional[str] = None
        severity: Optional[str] = None

        analysis = analysis or {}
        sensor_data = sensor_data or {}

        if analysis.get("ankle_egress"):
            reason, severity = "ankle_egress", SEVERITY_CRITICAL
        elif analysis.get("wrist_reach"):
            reason, severity = "wrist_reach", SEVERITY_CRITICAL
        else:
            body_temp = float(sensor_data.get("body_temp", 0.0) or 0.0)
            imu_mag   = float(sensor_data.get("imu_magnitude", 0.0) or 0.0)
            if body_temp > self.body_temp_max:
                reason, severity = f"fever:{body_temp:.1f}C", SEVERITY_WARNING
            elif imu_mag > self.imu_magnitude_max:
                reason, severity = f"imu_spike:{imu_mag:.2f}g", SEVERITY_WARNING

        if reason is None or severity is None:
            return {
                "triggered": False,
                "severity":  "",
                "reason":    "",
                "timestamp": timestamp,
            }

        with self._lock:
            if not self._cooldown_ok(reason, now):
                return {
                    "triggered": False,
                    "severity":  severity,
                    "reason":    reason,
                    "timestamp": timestamp,
                }

        description = self._describe(reason, analysis, sensor_data)
        alert = {
            "triggered":   True,
            "severity":    severity,
            "reason":      reason,
            "description": description,
            "confidence":  float(analysis.get("confidence", 0.0)),
            "timestamp":   timestamp,
            "time":        time.strftime("%H:%M:%S", time.localtime(now)),
        }
        self._append_log(alert)
        self.trigger_buzzer(severity)
        return alert

    def _describe(self, reason: str, analysis: Dict, sensor_data: Dict) -> str:
        if reason == "ankle_egress":
            return "Ankle egress - patient may be leaving bed"
        if reason == "wrist_reach":
            return "Wrist rail-reach detected"
        if reason.startswith("fever:"):
            return f"Fever detected - body temp {sensor_data.get('body_temp')}C"
        if reason.startswith("imu_spike:"):
            return f"Sudden movement detected (IMU {sensor_data.get('imu_magnitude'):.2f}g)"
        return reason

    # ── Manual + log helpers ────────────────────────────────────────────────
    def record_manual(self, description: str = "Manual alert triggered by caregiver",
                      severity: str = SEVERITY_MANUAL) -> Dict:
        now = time.time()
        alert = {
            "triggered":   True,
            "severity":    severity,
            "reason":      "manual",
            "description": description,
            "confidence":  0.0,
            "timestamp":   time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(now)),
            "time":        time.strftime("%H:%M:%S", time.localtime(now)),
        }
        self._append_log(alert)
        self.trigger_buzzer(SEVERITY_WARNING)
        return alert

    def _append_log(self, alert: Dict) -> None:
        with self._lock:
            self._alert_log.appendleft(dict(alert))

    def get_alert_log(self) -> List[Dict]:
        with self._lock:
            return list(self._alert_log)

    # ── Cleanup ─────────────────────────────────────────────────────────────
    def cleanup(self) -> None:
        try:
            if self._buzzer is not None:
                self._buzzer.off()
                self._buzzer.close()
        except Exception:
            pass
        self._buzzer = None
