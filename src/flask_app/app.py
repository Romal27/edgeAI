from flask import Flask, render_template, jsonify
import random
import time

app = Flask(__name__)

# --- Simulated sensor data (we'll replace this with real Pi data later) ---
def get_mock_data():
    postures = ["Sleeping Flat", "Sitting Up", "Legs Over Edge"]
    return {
        "posture": random.choice(postures),
        "confidence": round(random.uniform(0.75, 0.99), 2),
        "body_temp": round(random.uniform(36.5, 38.9), 1),
        "room_temp": round(random.uniform(22.0, 27.0), 1),
        "humidity": round(random.uniform(40.0, 70.0), 1),
        "pir_motion": random.choice([True, False]),
        "monitoring_active": True,
        "timestamp": time.strftime("%H:%M:%S")
    }

# --- Routes ---
@app.route("/")
def index():
    return render_template("dashboard.html")

@app.route("/api/status")
def status():
    return jsonify(get_mock_data())

@app.route("/api/toggle", methods=["POST"])
def toggle():
    return jsonify({"message": "Monitoring toggled", "status": "ok"})

@app.route("/api/alert", methods=["POST"])
def manual_alert():
    return jsonify({"message": "Manual alert triggered", "status": "ok"})

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5001)