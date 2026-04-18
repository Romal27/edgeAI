from flask import Flask, render_template, jsonify, request
import random, time, json, threading, os
import boto3
from awscrt import mqtt
from awsiot import mqtt_connection_builder

app = Flask(__name__)

# ── AWS IoT Config ──────────────────────────────────────────────
ENDPOINT   = "a3s1u7kb0b5mbc-ats.iot.ap-southeast-1.amazonaws.com"
CLIENT_ID   = "EdgeAI-RaspberryPi"
CERT_PATH  = os.path.join(os.path.dirname(__file__), "../../certs/db20f2ac4f1cc615105c6a7d65fe75f66558ac2b99f911f289ef746bfd0cbcf6-certificate.pem.crt")
KEY_PATH   = os.path.join(os.path.dirname(__file__), "../../certs/db20f2ac4f1cc615105c6a7d65fe75f66558ac2b99f911f289ef746bfd0cbcf6-private.pem.key")
CA_PATH    = os.path.join(os.path.dirname(__file__), "../../certs/AmazonRootCA1.pem")
TOPIC      = "edgeai/sensors"

# ── In-memory state ─────────────────────────────────────────────
current_data = {}
monitoring_active = True
alert_log = []

# ── MQTT connection (non-blocking) ──────────────────────────────
mqtt_connection = None

def connect_mqtt():
    global mqtt_connection
    try:
        mqtt_connection = mqtt_connection_builder.mtls_from_path(
            endpoint=ENDPOINT,
            cert_filepath=CERT_PATH,
            pri_key_filepath=KEY_PATH,
            ca_filepath=CA_PATH,
            client_id=CLIENT_ID,
            clean_session=False,
            keep_alive_secs=30
        )
        connect_future = mqtt_connection.connect()
        connect_future.result()
        print("[MQTT] Connected to AWS IoT Core")
    except Exception as e:
        print(f"[MQTT] Connection failed: {e} — running in mock mode")
        mqtt_connection = None

threading.Thread(target=connect_mqtt, daemon=True).start()

# ── Mock data (used until Pi is connected) ──────────────────────
def get_mock_data():
    postures = ["Sleeping Flat", "Sitting Up", "Legs Over Edge"]
    return {
        "device_id": CLIENT_ID,
        "posture": random.choice(postures),
        "confidence": round(random.uniform(0.75, 0.99), 2),
        "body_temp": round(random.uniform(36.5, 38.9), 1),
        "room_temp": round(random.uniform(22.0, 27.0), 1),
        "humidity": round(random.uniform(40.0, 70.0), 1),
        "pir_motion": random.choice([True, False]),
        "ankle_egress": False,
        "wrist_reach": False,
        "monitoring_active": monitoring_active,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")
    }

# ── Publish to AWS IoT ───────────────────────────────────────────
def publish_to_cloud(data):
    if mqtt_connection:
        try:
            mqtt_connection.publish(
                topic=TOPIC,
                payload=json.dumps(data),
                qos=mqtt.QoS.AT_LEAST_ONCE
            )
        except Exception as e:
            print(f"[MQTT] Publish error: {e}")

# ── Routes ───────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("dashboard.html")

@app.route("/api/status")
def status():
    data = get_mock_data()
    current_data.update(data)
    publish_to_cloud(data)
    return jsonify(data)

@app.route("/api/toggle", methods=["POST"])
def toggle():
    global monitoring_active
    monitoring_active = not monitoring_active
    return jsonify({"message": "Toggled", "monitoring_active": monitoring_active})

@app.route("/api/alert", methods=["POST"])
def manual_alert():
    alert = {
        "time": time.strftime("%H:%M:%S"),
        "severity": "MANUAL",
        "description": "Manual alert triggered by caregiver",
        "confidence": "--"
    }
    alert_log.insert(0, alert)
    if len(alert_log) > 20:
        alert_log.pop()
    publish_to_cloud({"device_id": CLIENT_ID, "alert": alert, "timestamp": alert["time"]})
    return jsonify({"message": "Alert sent", "status": "ok"})

@app.route("/api/alerts")
def get_alerts():
    return jsonify(alert_log)

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5001)
