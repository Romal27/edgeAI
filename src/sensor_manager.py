"""
Sensor Manager
==============
Centralised background-thread poller for every hardware sensor wired to the
Raspberry Pi 5 bedridden-patient monitoring rig.

Sensors handled:
  * PIR HC-SR501      - gpiozero.MotionSensor on BCM GPIO 17
  * MPU-6050 IMU      - smbus2, I2C bus 1, address 0x68
  * DHT22 Temp/Humid  - adafruit_dht on board.D4 (BCM GPIO 4)
  * DS18B20 Body Temp - read directly from /sys/bus/w1/devices/28-*/w1_slave

All hardware imports are guarded by try/except so the module can also be
syntax-checked on a development Mac where the libraries are not installed.
"""

from __future__ import annotations

import glob
import logging
import math
import os
import threading
import time
from typing import Optional

log = logging.getLogger(__name__)


# ── Optional hardware imports (graceful on non-Pi platforms) ─────────────────
try:
    from gpiozero import MotionSensor  # type: ignore
    _GPIOZERO_AVAILABLE = True
except Exception:  # ImportError on Mac, or lgpio missing on Linux
    MotionSensor = None  # type: ignore
    _GPIOZERO_AVAILABLE = False

try:
    import smbus2  # type: ignore
    _SMBUS_AVAILABLE = True
except Exception:
    smbus2 = None  # type: ignore
    _SMBUS_AVAILABLE = False

try:
    import board  # type: ignore
    import adafruit_dht  # type: ignore
    _DHT_AVAILABLE = True
except Exception:
    board = None  # type: ignore
    adafruit_dht = None  # type: ignore
    _DHT_AVAILABLE = False


# ── MPU-6050 register map ────────────────────────────────────────────────────
MPU6050_ADDR        = 0x68
MPU6050_PWR_MGMT_1  = 0x6B
MPU6050_ACCEL_XOUT  = 0x3B
MPU6050_ACCEL_YOUT  = 0x3D
MPU6050_ACCEL_ZOUT  = 0x3F
MPU6050_GYRO_XOUT   = 0x43
MPU6050_GYRO_YOUT   = 0x45
MPU6050_GYRO_ZOUT   = 0x47

# Sensitivity factors from the MPU-6050 datasheet (default ranges)
ACCEL_LSB_PER_G  = 16384.0   # +/- 2 g range
GYRO_LSB_PER_DPS = 131.0     # +/- 250 deg/s range


class SensorManager:
    """Polls every sensor in a single background thread and exposes get_data()."""

    def __init__(
        self,
        pir_pin: int = 17,
        dht_pin_name: str = "D4",
        poll_interval_s: float = 1.0,
    ) -> None:
        self.pir_pin = pir_pin
        self.dht_pin_name = dht_pin_name
        self.poll_interval_s = float(poll_interval_s)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._data = {
            "pir_motion":    False,
            "accel_x":       0.0,
            "accel_y":       0.0,
            "accel_z":       0.0,
            "gyro_x":        0.0,
            "gyro_y":        0.0,
            "gyro_z":        0.0,
            "imu_magnitude": 0.0,
            "room_temp":     0.0,
            "humidity":      0.0,
            "body_temp":     0.0,
            "last_update":   0.0,
        }

        self._pir = None
        self._i2c_bus = None
        self._dht = None
        self._ds18b20_path: Optional[str] = None

        self._init_pir()
        self._init_mpu6050()
        self._init_dht22()
        self._init_ds18b20()

    # ── initialisers ────────────────────────────────────────────────────────
    def _init_pir(self) -> None:
        if not _GPIOZERO_AVAILABLE:
            log.warning("gpiozero unavailable - PIR disabled.")
            return
        try:
            self._pir = MotionSensor(self.pir_pin)
            log.info("PIR HC-SR501 ready on GPIO %d", self.pir_pin)
        except Exception as e:
            log.warning("PIR init failed: %s", e)
            self._pir = None

    def _init_mpu6050(self) -> None:
        if not _SMBUS_AVAILABLE:
            log.warning("smbus2 unavailable - MPU-6050 disabled.")
            return
        try:
            self._i2c_bus = smbus2.SMBus(1)
            self._i2c_bus.write_byte_data(MPU6050_ADDR, MPU6050_PWR_MGMT_1, 0)
            log.info("MPU-6050 ready at I2C 0x%02X", MPU6050_ADDR)
        except Exception as e:
            log.warning("MPU-6050 init failed: %s", e)
            self._i2c_bus = None

    def _init_dht22(self) -> None:
        if not _DHT_AVAILABLE:
            log.warning("adafruit_dht unavailable - DHT22 disabled.")
            return
        try:
            pin = getattr(board, self.dht_pin_name)
            self._dht = adafruit_dht.DHT22(pin)
            log.info("DHT22 ready on board.%s", self.dht_pin_name)
        except Exception as e:
            log.warning("DHT22 init failed: %s", e)
            self._dht = None

    def _init_ds18b20(self) -> None:
        try:
            matches = glob.glob("/sys/bus/w1/devices/28-*")
            if not matches:
                log.warning("DS18B20 not detected on 1-wire bus.")
                return
            self._ds18b20_path = os.path.join(matches[0], "w1_slave")
            log.info("DS18B20 ready at %s", self._ds18b20_path)
        except Exception as e:
            log.warning("DS18B20 init failed: %s", e)
            self._ds18b20_path = None

    # ── read helpers ────────────────────────────────────────────────────────
    def _read_pir(self) -> None:
        if self._pir is None:
            return
        try:
            value = bool(self._pir.motion_detected)
            with self._lock:
                self._data["pir_motion"] = value
        except Exception as e:
            log.warning("PIR read failed: %s", e)

    def _read_word_2c(self, reg_high: int) -> int:
        """Read a signed 16-bit big-endian value from MPU-6050 registers."""
        high = self._i2c_bus.read_byte_data(MPU6050_ADDR, reg_high)
        low  = self._i2c_bus.read_byte_data(MPU6050_ADDR, reg_high + 1)
        value = (high << 8) | low
        if value & 0x8000:
            value -= 0x10000
        return value

    def _read_mpu6050(self) -> None:
        if self._i2c_bus is None:
            return
        try:
            ax = self._read_word_2c(MPU6050_ACCEL_XOUT) / ACCEL_LSB_PER_G
            ay = self._read_word_2c(MPU6050_ACCEL_YOUT) / ACCEL_LSB_PER_G
            az = self._read_word_2c(MPU6050_ACCEL_ZOUT) / ACCEL_LSB_PER_G
            gx = self._read_word_2c(MPU6050_GYRO_XOUT)  / GYRO_LSB_PER_DPS
            gy = self._read_word_2c(MPU6050_GYRO_YOUT)  / GYRO_LSB_PER_DPS
            gz = self._read_word_2c(MPU6050_GYRO_ZOUT)  / GYRO_LSB_PER_DPS
            mag = math.sqrt(ax * ax + ay * ay + az * az)
            with self._lock:
                self._data.update(
                    {
                        "accel_x": float(ax),
                        "accel_y": float(ay),
                        "accel_z": float(az),
                        "gyro_x":  float(gx),
                        "gyro_y":  float(gy),
                        "gyro_z":  float(gz),
                        "imu_magnitude": float(mag),
                    }
                )
        except Exception as e:
            log.warning("MPU-6050 read failed: %s", e)

    def _read_dht22(self) -> None:
        if self._dht is None:
            return
        try:
            t = self._dht.temperature
            h = self._dht.humidity
            if t is None or h is None:
                return
            with self._lock:
                self._data["room_temp"] = float(t)
                self._data["humidity"]  = float(h)
        except RuntimeError as e:
            # DHT22 routinely raises transient RuntimeError - keep last value.
            log.debug("DHT22 transient read error: %s", e)
        except Exception as e:
            log.warning("DHT22 read failed: %s", e)

    def _read_ds18b20(self) -> None:
        if self._ds18b20_path is None:
            return
        try:
            with open(self._ds18b20_path, "r") as f:
                raw = f.read()
            for line in raw.splitlines():
                if "t=" in line:
                    millideg = int(line.split("t=")[-1])
                    with self._lock:
                        self._data["body_temp"] = millideg / 1000.0
                    break
        except Exception as e:
            log.warning("DS18B20 read failed: %s", e)

    # ── thread loop ─────────────────────────────────────────────────────────
    def _loop(self) -> None:
        log.info("SensorManager loop started (interval=%.2fs)", self.poll_interval_s)
        while not self._stop_event.is_set():
            self._read_pir()
            self._read_mpu6050()
            self._read_dht22()
            self._read_ds18b20()
            with self._lock:
                self._data["last_update"] = time.time()
            self._stop_event.wait(self.poll_interval_s)
        log.info("SensorManager loop exited cleanly.")

    # ── public API ──────────────────────────────────────────────────────────
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._loop, name="SensorManager", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        # Release hardware handles where possible.
        for closer in (
            lambda: self._dht.exit() if self._dht is not None and hasattr(self._dht, "exit") else None,
            lambda: self._i2c_bus.close() if self._i2c_bus is not None else None,
            lambda: self._pir.close() if self._pir is not None else None,
        ):
            try:
                closer()
            except Exception:
                pass

    def get_data(self) -> dict:
        with self._lock:
            return dict(self._data)
