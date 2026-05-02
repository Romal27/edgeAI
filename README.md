<!-- ░░░░░░░░░░░░░░░░░░░░░░ HERO ░░░░░░░░░░░░░░░░░░░░░░ -->
<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:00C9FF,100:92FE9D&height=240&section=header&text=Edge%20AI%20Bedridden%20Patient%20Monitor&fontSize=46&fontColor=ffffff&fontAlignY=38&desc=On-device%20pose%20%E2%80%A2%20Multimodal%20sensors%20%E2%80%A2%20AWS%20IoT&descAlignY=58&descSize=18&animation=fadeIn" alt="Edge AI Bedridden Patient Monitor"/>
</p>

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&size=20&duration=3500&pause=600&color=00C9FF&center=true&vCenter=true&width=820&lines=Real-time+pose+estimation+on+Raspberry+Pi+5;Sensor+fusion%3A+PIR+%2B+IMU+%2B+DHT22+%2B+DS18B20;Local+buzzer+alerts+%2B+AWS+IoT+Core+MQTT;Designed+for+bedridden+%26+dementia+patient+safety" alt="Project taglines"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Raspberry%20Pi%205-A22846?style=for-the-badge&logo=raspberrypi&logoColor=white"/>
  <img src="https://img.shields.io/badge/Flask-LAN%20dashboard-000000?style=for-the-badge&logo=flask&logoColor=white"/>
  <img src="https://img.shields.io/badge/ONNX%20Runtime-yolov8--pose-005CED?style=for-the-badge&logo=onnx&logoColor=white"/>
  <img src="https://img.shields.io/badge/AWS%20IoT%20Core-MQTT%20over%20TLS-FF9900?style=for-the-badge&logo=amazonaws&logoColor=white"/>
  <img src="https://img.shields.io/badge/Mermaid-diagrams-FF3670?style=for-the-badge&logo=mermaid&logoColor=white"/>
  <img src="https://img.shields.io/badge/License-Academic-92FE9D?style=for-the-badge"/>
</p>

---

## Mission

Falls and unsupervised bed-exit attempts are the leading risk for **bedridden and dementia patients**.
This project ships a **low-cost, fully on-device Edge AI** monitor on a **Raspberry Pi 5** — pose-aware, multimodal, **privacy-preserving by default**, with **AWS IoT Core** for caregiver telemetry and remote control.

> [!IMPORTANT]
> All inference runs **locally on the Pi**. Video frames **never leave the device**. Only de-identified telemetry and alert events are published over MQTT.

---

## Highlights

- **YOLOv8 Pose ONNX** running on-device with rule-based ankle/wrist egress logic
- **AWS IoT Core MQTT** with three topics — `edgeai/sensors`, `edgeai/alerts`, `edgeai/commands`
- **Multimodal sensor fusion** — IR fisheye camera, PIR, MPU-6050 IMU, DHT22, DS18B20
- **Flask LAN dashboard** with MJPEG live feed + REST control surface (port `5001`)
- **Local GPIO buzzer** alert path independent of network state
- **Graceful degradation** — missing libs, certs, or sensors all fall back without crashing

---

## System Architecture

<p align="center">
  <img src="docs/assets/system-architecture.png" alt="System architecture diagram" width="900"/>
</p>

> **Edge does inference + alerts.** Cloud is **AWS IoT Core MQTT only** — pub / sub, no Lambda or DB in-loop. Buzzer is local GPIO. Dashboard is LAN-only on `:5001`.

---

## How It Works

```mermaid
flowchart LR
    classDef edge fill:#0b1f2a,stroke:#00C9FF,color:#e6faff
    classDef sensor fill:#0b1a14,stroke:#92FE9D,color:#e6ffea
    classDef cloud fill:#2a1306,stroke:#FF9900,color:#fff5e6
    classDef alert fill:#2a0b0b,stroke:#ff5577,color:#ffe6ec

    CAM[IR Fisheye Camera]:::sensor --> PE
    PIR[PIR HC-SR501]:::sensor --> SM
    IMU[MPU-6050 IMU]:::sensor --> SM
    DHT[DHT22 temp / humid]:::sensor --> SM
    DS[DS18B20 body temp]:::sensor --> SM

    subgraph Pi["Raspberry Pi 5 — Edge"]
      PE["PostureEngine<br/>YOLOv8 ONNX"]:::edge --> RULES[Ankle / wrist rules]:::edge
      SM[SensorManager]:::edge --> AE["AlertEngine<br/>fusion"]:::edge
      RULES --> AE
      AE --> BZ[Buzzer GPIO 18]:::alert
      AE --> AWS[AWSPublisher MQTT/TLS]:::edge
      FL["Flask Dashboard<br/>:5001"]:::edge --> PE
      FL --> SM
      FL --> AE
    end

    AWS --> IOT[AWS IoT Core]:::cloud
```

---

## MQTT Topics

```mermaid
flowchart LR
    classDef edge fill:#0b1f2a,stroke:#00C9FF,color:#e6faff
    classDef topic fill:#1a0b2a,stroke:#92FE9D,color:#f0e6ff

    PI[Edge Device]:::edge -->|publish| S[edgeai/sensors]:::topic
    PI -->|publish| A[edgeai/alerts]:::topic
    C[edgeai/commands]:::topic -->|subscribe| PI
```

Commands accepted on `edgeai/commands`:

| Action | Payload | Effect |
|---|---|---|
| `toggle_monitoring` | `{}` | Flips `monitoring_active` flag |
| `set_threshold` | `{ "ankle": 0.7, "wrist": 0.25 }` | Updates posture thresholds at runtime |

---

## Alert Lifecycle

```mermaid
sequenceDiagram
    autonumber
    participant CAM as Camera
    participant PE as PostureEngine
    participant SM as SensorManager
    participant AE as AlertEngine
    participant BZ as Buzzer
    participant CLD as AWS IoT Core
    participant UI as Caregiver UI

    loop every frame
      CAM->>PE: BGR frame
      PE->>PE: ONNX inference + keypoints
      PE-->>UI: annotated MJPEG
    end
    SM->>AE: latest body / room / IMU readings
    PE->>AE: ankle_egress / wrist_reach flags
    AE->>AE: fuse pose + temperature + IMU
    AE->>BZ: trigger if severity ≥ warning
    AE->>CLD: publish edgeai/alerts
    CLD-->>UI: live alert feed
```

---

## Detection Logic

The model produces **17 COCO keypoints**. Four are tracked for risk:

<p align="center">
  <img src="docs/assets/human-body-keypoints.png" alt="COCO keypoints reference" width="600"/>
</p>

| Keypoint | COCO idx | Role |
|---|---|---|
| Left wrist  | 9  | Wrist-reach (rail grab) |
| Right wrist | 10 | Wrist-reach (rail grab) |
| Left ankle  | 15 | Ankle-egress (legs over edge) |
| Right ankle | 16 | Ankle-egress (legs over edge) |

Rules (defaults; runtime-tunable via `/api/threshold`):

- **Ankle egress** → ankle Y exceeds `ankle_frac × frame_height` (default `0.70`)
- **Wrist reach**  → wrist Y above `wrist_frac × frame_height` (default `0.25`)
- **Confidence gate** — keypoints below `kp_conf_thresh` (`0.30`) are ignored

---

## Repository Layout

```bash
edgeAI/
├── main.py                           # entry point (port 5001)
├── requirements-pi.txt               # Raspberry Pi 5 deps
├── requirements-pc.txt               # PC dev deps
│
├── src/
│   ├── flask_app/
│   │   ├── app.py                    # Flask routes + background loop
│   │   ├── templates/dashboard.html
│   │   └── static/{script.js, style.css}
│   ├── sensor_manager.py             # PIR / IMU / DHT22 / DS18B20 polling
│   ├── posture_engine.py             # YOLOv8 ONNX + rules
│   ├── alert_engine.py               # Pose + temp + IMU fusion + buzzer
│   ├── aws_publisher.py              # AWS IoT Core MQTT (TLS)
│   ├── bed_egress_monitor_PC.py      # Standalone PC calibration
│   ├── bed_egress_monitor_Pi.py      # Standalone Pi loop
│   └── step1..step5_*.py             # Dataset prep + training
│
├── models/                           # local: best.onnx (gitignored)
├── certs/                            # local: AWS IoT mTLS (gitignored)
├── data/                             # local: SLP + custom datasets
├── runs/                             # local: training outputs
└── docs/
    └── assets/
        ├── system-architecture.png
        └── human-body-keypoints.png
```

---

## Hardware Wiring

| Component | Bus / Pin | Driver |
|---|---|---|
| IR Fisheye Camera | CSI / Picamera2 | `picamera2` |
| HC-SR501 PIR | **BCM 17** (via level shifter) | `gpiozero.MotionSensor` |
| MPU-6050 IMU | **I²C `0x68`** (SDA / SCL = BCM 2 / 3) | `smbus2` |
| DHT22 | **D4 (BCM 4)** | `adafruit_dht` |
| DS18B20 body temp | **1-Wire `/sys/bus/w1/...`** | sysfs read |
| Buzzer | **BCM 18** (active-low) | `gpiozero` |

> [!WARNING]
> The PIR outputs 5 V — always go through the level shifter before any GPIO pin.

---

## Quick Start (Raspberry Pi 5)

```bash
# 1. Enable interfaces
sudo raspi-config            # → Interface Options: I2C, 1-Wire, Camera

# 2. System install for Picamera2 (apt, not pip)
sudo apt install -y python3-picamera2

# 3. Python deps
pip install -r requirements-pi.txt

# 4. Drop in your trained model
cp /path/to/best.onnx models/best.onnx

# 5. Place AWS IoT certs in certs/
#    - device certificate (.pem.crt)
#    - private key       (.pem.key)
#    - AmazonRootCA1.pem
#    (gitignored — never commit these)

# 6. Run
python main.py
# → http://<pi-ip>:5001
```

Override the port:

```bash
EDGEAI_FLASK_PORT=8080 python main.py
```

---

## Dashboard / API

| Method | Route | Purpose |
|---|---|---|
| GET  | `/`              | HTML dashboard |
| GET  | `/video_feed`    | MJPEG live stream (annotated) |
| GET  | `/api/status`    | Current `system_state` JSON |
| POST | `/api/toggle`    | Flip `monitoring_active` |
| POST | `/api/alert`     | Manual alert + MQTT publish |
| GET  | `/api/alerts`    | Recent alert log |
| POST | `/api/threshold` | Update `{ ankle, wrist }` thresholds |

---

## Dataset Strategy

| Stage | Source | Why |
|---|---|---|
| 1. Pretraining | **COCO** | YOLOv8 pose pretrained on standing poses |
| 2. Domain bridge | **SLP** (Simulated Lying Pose) | In-bed lying poses, blanket occlusion, IR / depth modalities |
| 3. Fine-tune | **Custom CVAT** captures | Real bed environment, fisheye geometry |

**Why SLP** — COCO performs poorly on lying-down patients with blanket occlusion and overhead fisheye. SLP adds 14 in-bed pose types, RGB + LWIR + depth + pressure modalities, and ~97.8 % PCKh@0.5 with LWIR + Depth fusion.

---

## Implemented vs Future

| Capability | Status |
|---|---|
| YOLOv8 pose ONNX inference | ✅ |
| Ankle / wrist rule engine | ✅ |
| Multimodal sensor polling | ✅ |
| Local buzzer alerts | ✅ |
| Flask LAN dashboard + MJPEG | ✅ |
| AWS IoT Core MQTT (3 topics) | ✅ |
| Runtime threshold tuning | ✅ |
| AWS Lambda rule routing | 🚀 |
| Amazon SNS / mobile push | 🚀 |
| Time-series storage + Grafana | 🚀 |
| OTA model updates from cloud | 🚀 |
| Multi-patient fleet view | 🚀 |
| Edge accelerator (TPU / NPU) | 🚀 |
| Federated fine-tuning | 🚀 |

---

## Course

**CM3603 — Edge Artificial Intelligence**
Group 22 — Coursework Project

---

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:00C9FF,100:92FE9D&height=120&section=footer" alt=""/>
</p>
