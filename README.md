# Edge AI Patient Monitoring System for Bed-Egress Detection

An Edge AI healthcare monitoring prototype designed for bedridden dementia patients using a Raspberry Pi 5. The system performs real-time on-device pose estimation and sensor-based monitoring to detect unsafe bed-egress behavior, seizure-like vibration events, and environmental risks.

## Project Overview

Falls are a major risk for bedridden and cognitively impaired patients, especially during unsupervised night-time movement. This project proposes a low-cost Edge AI monitoring system that runs locally on a Raspberry Pi 5 and detects early bed-exit intent using body keypoints, while also integrating supporting sensors for motion, vibration, and room-condition awareness.

The system is designed to:
- Detect significant ankle and wrist movement related to bed-exit attempts
- Run inference locally on-device for low latency and privacy
- Trigger alerts through LEDs/buzzer logic
- Monitor environmental and motion data using multiple sensors
- Support future cloud integration for dashboards and remote monitoring

## Main Objective

To develop a real-time Edge AI patient monitoring system that can detect bed-egress risk in bedridden dementia patients using pose estimation and multimodal sensor inputs on a Raspberry Pi 5.

## Core Features

- Real-time human pose estimation using YOLO Pose
- Wrist and ankle zone monitoring for bed-egress detection
- PIR-based motion wake-up logic
- MPU-6050-based bed vibration / seizure detection
- DHT22-based room temperature and humidity monitoring
- BMP280-based barometric pressure logging
- LED-based local alert indication
- Raspberry Pi 5 deployment with ONNX inference
- Planned cloud dashboard integration for remote monitoring

## Hardware Stack

- Raspberry Pi 5
- 5MP Fisheye Camera with IR lights
- HC-SR501 PIR Motion Sensor
- MPU-6050 Accelerometer / Gyroscope
- DHT22 / AM2302 Temperature and Humidity Sensor
- BMP280 Barometric Pressure Sensor
- 4-channel bi-directional logic level shifter
- Breadboard and jumper wires
- Assorted LEDs for status indication
- High-speed USB 3.0 pen drive for OS boot and storage

## AI / Software Stack

- Python
- YOLOv8-Pose / YOLO11-Pose
- ONNX Runtime
- OpenCV
- NumPy
- Ultralytics
- gpiozero / lgpio
- smbus2
- Adafruit sensor libraries

## Detection Logic

The vision model focuses on key body joints, especially:
- Left wrist
- Right wrist
- Left ankle
- Right ankle

These keypoints are used to define movement-based alert rules such as:
- Ankles moving below a bed-edge threshold
- Wrists reaching toward side rails
- Repeated motion patterns suggesting attempted bed exit

Additional sensor logic supports:
- PIR motion-triggered activation
- Bed vibration detection using MPU-6050
- Environmental condition monitoring using DHT22 and BMP280

## Dataset Strategy

This project uses a layered dataset approach:

### 1. COCO Pretrained Weights
Used as the initial foundation for pose estimation.

### 2. SLP Dataset
The Simulated Lying Pose (SLP) dataset is being considered for domain adaptation because it is more suitable for in-bed human pose estimation than general-purpose datasets.

### 3. Custom Dataset
A custom dataset of the actual bed environment is being collected and annotated using CVAT to improve real-world performance in the target scenario.

## Why SLP Matters

The SLP dataset provides major advantages for this project because it includes:
- In-bed lying postures
- Blanket occlusion conditions
- Night-time / low-visibility scenarios
- Multimodal data relevant to healthcare monitoring

This makes it much more suitable than general pose datasets for patient-bed monitoring tasks.

## Current Progress

- Hardware components purchased
- Raspberry Pi 5 configured to boot from USB pen drive
- Project structure prepared in PyCharm
- Pose estimation direction selected
- Sensor integration code prepared
- Requirements files separated for PC and Raspberry Pi
- CVAT selected for custom annotation workflow
- Formal dataset access request sent for SLP dataset
- Initial cloud component planning completed

## Project Structure

```bash
edge-ai-patient-monitor/
├── README.md
├── requirements-pc.txt
├── requirements-pi.txt
├── src/
│   ├── bed_egress_monitor_PC.py
│   ├── bed_egress_monitor.py
│   └── sensors_complete.py
├── models/
│   └── yolov8n-pose.onnx
├── data/
│   ├── custom_annotations/
│   └── slp_dataset/
└── docs/
```

## Installation

### PC Development
```bash
pip install -r requirements-pc.txt
```

### Raspberry Pi 5 Deployment
```bash
pip install -r requirements-pi.txt
```

Enable I2C on Raspberry Pi before using MPU-6050 and BMP280:
```bash
sudo raspi-config
```

## Planned Cloud Component

The cloud component is intended to complement the edge device rather than replace it. A future version may include:
- Cloud database for sensor and alert logs
- Grafana dashboard for visualization
- Remote threshold updates
- Alert acknowledgement and monitoring control

## Future Improvements

- Fine-tune pose model using SLP + custom data
- Add buzzer / SMS / app-based alerting
- Implement cloud-connected dashboard
- Improve night-time detection robustness
- Add event logging and analytics
- Optimize inference speed on Raspberry Pi 5

## Use Case

This system is designed for:
- Dementia patient monitoring
- Fall prevention in home-care environments
- Bed-exit risk detection
- Smart healthcare edge monitoring research

## Author

Third-Year Edge AI Coursework Project

## License

This project is for academic and research purposes.


---

## 🎯 Detection Logic

The ONNX model outputs **17 COCO keypoints** per detected person. The system focuses on four critical points:

| Keypoint | COCO Index | Alert Condition |
|---|---|---|
| Left Wrist | #9 | Y-coordinate drops below upper 25% of frame |
| Right Wrist | #10 | Y-coordinate drops below upper 25% of frame |
| Left Ankle | #15 | Y-coordinate exceeds lower 70% of frame |
| Right Ankle | #16 | Y-coordinate exceeds lower 70% of frame |

- **Ankle Egress** — detects legs sliding toward the edge of the bed
- **Wrist Rail-Reach** — detects arms reaching upward toward side rails
- **Keypoints below confidence 0.3** are ignored to reduce false positives
- **PIR gate** — inference only runs for 10 seconds after motion is detected, saving CPU

---

## 🔧 Hardware Stack

| Component | Purpose |
|---|---|
| Raspberry Pi 5 | Edge compute platform |
| 5MP Fisheye Camera with IR Lights | 24/7 overhead bed monitoring |
| HC-SR501 PIR Sensor | Motion-triggered wake-up gate |
| MPU-6050 Accelerometer / Gyro | Bed vibration and seizure detection |
| DHT22 / AM2302 | Room temperature and humidity |
| BMP280 | Barometric pressure and altitude |
| 4-Ch Bi-directional Level Shifter | 5V → 3.3V signal conversion for PIR |
| Breadboard + Jumper Wires | Prototyping connections |
| LED Pack (Red, Yellow, Green) | Visual alert indicators |
| USB 3.0 Pen Drive (High Speed) | OS boot and model storage |

---

## 💻 Software Stack

| Library | Version | Role |
|---|---|---|
| `ultralytics` | ≥ 8.0 | YOLOv8 training and ONNX export |
| `onnxruntime` | ≥ 1.17 | On-device AI inference |
| `opencv-python` | ≥ 4.9 | Camera capture and visualisation |
| `numpy` | ≥ 1.26 | ONNX tensor processing |
| `gpiozero` + `lgpio` | ≥ 2.0 | GPIO control on Raspberry Pi 5 |
| `smbus2` | ≥ 0.4 | I2C communication for MPU-6050 |
| `adafruit-circuitpython-bmp280` | ≥ 3.2 | BMP280 sensor driver |
| `adafruit-circuitpython-dht` | ≥ 3.7 | DHT22 sensor driver |
| `adafruit-blinka` | ≥ 8.0 | CircuitPython bridge for RPi |

---

## 📊 Dataset Strategy

This project uses a **three-stage dataset approach**:


### Why SLP (Simulated Lying Pose) Dataset?

The standard COCO dataset is designed for upright standing and walking poses. It performs poorly on:

- Lying-down patient postures
- Blanket and limb occlusion
- Overhead fisheye camera geometry
- Low-light and IR night conditions

The SLP dataset addresses all four weaknesses with:
- 14 in-bed lying pose types
- RGB, LWIR (thermal), depth, and pressure map modalities
- Covered and uncovered blanket conditions
- LWIR + Depth fusion achieving ~97.8% PCKh@0.5 accuracy

---

## 📁 Project Structure

```bash
edge-ai-patient-monitor/
│
├── README.md
├── requirements-pc.txt         # PC development install
├── requirements-pi.txt         # Raspberry Pi 5 install
│
├── src/
│   ├── bed_egress_monitor_PC.py    # Calibration and testing on PC
│   ├── bed_egress_monitor.py       # Full deployment on RPi 5
│   └── sensors_complete.py         # All sensor classes (PIR, MPU, DHT22, BMP280, LEDs)
│
├── models/
│   └── yolov8n-pose.onnx           # Exported ONNX model (add after export)
│
├── data/
│   ├── custom_annotations/         # CVAT exported labels
│   └── slp_dataset/                # SLP dataset files (pending access)
│
└── docs/
    └── SLP_Dataset_Advantages.pdf
```

---

## ⚙️ Installation

### PC Development
```bash
pip install -r requirements-pc.txt
```

### Raspberry Pi 5 — Full Deployment

**Step 1: Enable I2C**
```bash
sudo raspi-config
# Interface Options → I2C → Enable → Reboot
```

**Step 2: Install all dependencies**
```bash
pip install -r requirements-pi.txt
```

**Step 3: Verify sensors on I2C bus**
```bash
sudo i2cdetect -y 1
# Expected: 0x68 = MPU-6050 | 0x76 = BMP280
```

**Step 4: Run the system**
```bash
python src/bed_egress_monitor.py
```

---

## 🔌 Sensor Wiring

| Sensor | VCC | GND | Data Pin |
|---|---|---|---|
| HC-SR501 PIR | 5V (via Level Shifter) | GND | GPIO 4 |
| MPU-6050 | 3.3V | GND | SDA→GPIO2 / SCL→GPIO3 |
| BMP280 | 3.3V | GND | SDA→GPIO2 / SCL→GPIO3 |
| DHT22 | 3.3V | GND | GPIO 17 (+ 10kΩ pull-up) |
| Red LED | — | GND via 330Ω | GPIO 27 |
| Yellow LED | — | GND via 330Ω | GPIO 22 |
| Green LED | — | GND via 330Ω | GPIO 18 |

> ⚠️ The HC-SR501 outputs 5V. Always route through the logic level shifter before connecting to Raspberry Pi GPIO.

---

## ✅ Current Progress

- [x] All hardware components purchased
- [x] Raspberry Pi 5 configured to boot from USB pen drive
- [x] I2C sensors confirmed on bus
- [x] Sensor integration code written and documented
- [x] Pose estimation model direction confirmed (YOLOv8-Pose)
- [x] CVAT set up for custom annotation
- [x] Requirements files separated for PC and RPi
- [x] SLP dataset access request sent
- [ ] ONNX model export and deployment
- [ ] Custom annotation (100+ images)
- [ ] Cloud dashboard integration
- [ ] Final performance evaluation

---

## ☁️ Cloud Component (Planned)

The cloud component is designed to **complement, not replace** the edge device:

| Component | Role |
|---|---|
| **Cloud Backend** (AWS / Azure / Railway) | Receive alerts and sensor telemetry from Pi |
| **Database** (InfluxDB / Supabase) | Store event logs, sensor history, and alerts |
| **Grafana Dashboard** | Visualize alerts, keypoint events, room conditions |
| **Control API** | Send threshold updates and commands back to the Pi |

The Raspberry Pi will push data to the cloud and also receive configuration commands, enabling full bidirectional monitoring.

---

## 🚀 Future Improvements

- Fine-tune pose model on SLP + custom annotated data
- Add buzzer and SMS / push notification alerting
- Implement full cloud dashboard with remote controls
- Improve night-time detection robustness with IR-specific training
- Add event logging and per-shift summary reports
- Optimize ONNX inference speed further on RPi 5 CPU

---

## 👤 Author

Third Year Edge AI Coursework Project
Module: CM3603 — Edge Artificial Intelligence

---

## 📄 License

This project is developed for academic and research purposes only.
