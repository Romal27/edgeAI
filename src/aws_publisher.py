"""
AWS IoT Publisher
=================
Thin wrapper around the AWS IoT Device SDK v2 MQTT client.

Responsibilities:
  * Connect to AWS IoT Core in a background thread (non-blocking init).
  * Publish telemetry to  edgeai/sensors
  * Publish alerts to     edgeai/alerts
  * Subscribe to          edgeai/commands and queue incoming commands for
    the Flask app to drain via get_pending_commands().

All publish failures are swallowed so the rest of the Pi loop keeps
running even without a network connection.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from collections import deque
from typing import Deque, Dict, List, Optional

log = logging.getLogger(__name__)

try:
    from awscrt import mqtt as _awscrt_mqtt  # type: ignore
    from awsiot import mqtt_connection_builder  # type: ignore
    _AWS_AVAILABLE = True
except Exception:
    _awscrt_mqtt = None  # type: ignore
    mqtt_connection_builder = None  # type: ignore
    _AWS_AVAILABLE = False


# ── Defaults matching the project's provisioned IoT thing ────────────────────
DEFAULT_ENDPOINT = "a3s1u7kb0b5mbc-ats.iot.ap-southeast-1.amazonaws.com"
DEFAULT_CLIENT_ID = os.getenv("EDGEAI_CLIENT_ID", "EdgeAI-RaspberryPi")

DEFAULT_CERT = os.path.join(
    "certs",
    "db20f2ac4f1cc615105c6a7d65fe75f66558ac2b99f911f289ef746bfd0cbcf6-certificate.pem.crt",
)
DEFAULT_KEY = os.path.join(
    "certs",
    "db20f2ac4f1cc615105c6a7d65fe75f66558ac2b99f911f289ef746bfd0cbcf6-private.pem.key",
)
DEFAULT_CA = os.path.join("certs", "AmazonRootCA1.pem")

TOPIC_TELEMETRY = "edgeai/sensors"
TOPIC_ALERTS    = "edgeai/alerts"
TOPIC_COMMANDS  = "edgeai/commands"


class AWSPublisher:
    """Non-blocking AWS IoT Core MQTT publisher + command subscriber."""

    def __init__(
        self,
        endpoint: str = DEFAULT_ENDPOINT,
        client_id: str = DEFAULT_CLIENT_ID,
        cert_path: str = DEFAULT_CERT,
        key_path: str = DEFAULT_KEY,
        ca_path: str = DEFAULT_CA,
    ) -> None:
        self.endpoint = endpoint
        self.client_id = client_id
        self.cert_path = cert_path
        self.key_path = key_path
        self.ca_path = ca_path

        self._lock = threading.Lock()
        self._connection = None
        self._connected = False
        self._command_queue: Deque[Dict] = deque(maxlen=50)

        self._connect_thread = threading.Thread(
            target=self._connect, name="AWSPublisher-connect", daemon=True
        )
        self._connect_thread.start()

    # ── Connection ──────────────────────────────────────────────────────────
    def _connect(self) -> None:
        if not _AWS_AVAILABLE:
            log.warning("awsiotsdk unavailable - AWS publishing disabled.")
            return

        missing = [p for p in (self.cert_path, self.key_path, self.ca_path) if not os.path.exists(p)]
        if missing:
            log.warning("AWS cert files missing: %s - running offline.", missing)
            return

        try:
            conn = mqtt_connection_builder.mtls_from_path(
                endpoint=self.endpoint,
                cert_filepath=self.cert_path,
                pri_key_filepath=self.key_path,
                ca_filepath=self.ca_path,
                client_id=self.client_id,
                clean_session=False,
                keep_alive_secs=30,
            )
            conn.connect().result()
            self._connection = conn
            self._connected = True
            log.info("AWS IoT Core connected as %s", self.client_id)
            self._subscribe_commands()
        except Exception as e:
            log.warning("AWS connect failed: %s", e)
            self._connection = None
            self._connected = False

    def _subscribe_commands(self) -> None:
        if self._connection is None or _awscrt_mqtt is None:
            return
        try:
            self._connection.subscribe(
                topic=TOPIC_COMMANDS,
                qos=_awscrt_mqtt.QoS.AT_LEAST_ONCE,
                callback=self._on_command,
            )
            log.info("Subscribed to %s", TOPIC_COMMANDS)
        except Exception as e:
            log.warning("Command subscribe failed: %s", e)

    def _on_command(self, topic: str, payload: bytes, **kwargs) -> None:
        try:
            msg = json.loads(payload.decode("utf-8"))
        except Exception as e:
            log.warning("Invalid command payload: %s", e)
            return

        action = msg.get("action")
        if action not in ("toggle_monitoring", "set_threshold"):
            log.warning("Unknown command action: %s", action)
            return

        with self._lock:
            self._command_queue.append(msg)
        log.info("Command queued: %s", msg)

    # ── Publish ─────────────────────────────────────────────────────────────
    def _publish(self, topic: str, payload: Dict) -> bool:
        if not self._connected or self._connection is None or _awscrt_mqtt is None:
            return False
        try:
            self._connection.publish(
                topic=topic,
                payload=json.dumps(payload, default=str),
                qos=_awscrt_mqtt.QoS.AT_LEAST_ONCE,
            )
            return True
        except Exception as e:
            log.debug("Publish to %s failed: %s", topic, e)
            return False

    def publish_telemetry(self, data: Dict) -> bool:
        return self._publish(TOPIC_TELEMETRY, data)

    def publish_alert(self, alert: Dict) -> bool:
        return self._publish(TOPIC_ALERTS, alert)

    # ── Commands drain ──────────────────────────────────────────────────────
    def get_pending_commands(self) -> List[Dict]:
        with self._lock:
            items = list(self._command_queue)
            self._command_queue.clear()
        return items

    # ── Status ──────────────────────────────────────────────────────────────
    @property
    def is_connected(self) -> bool:
        return bool(self._connected)

    def disconnect(self) -> None:
        try:
            if self._connection is not None:
                self._connection.disconnect().result()
        except Exception:
            pass
        self._connected = False
        self._connection = None
