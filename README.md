<div align="center">

# 🚗 Occupant Detection & Driver Monitoring System
### Autoliv India — Industry Project | NMAM Institute of Technology, Mangaluru

[![Python](https://img.shields.io/badge/Python-3.11-blue?style=flat-square&logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green?style=flat-square&logo=fastapi)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-18-61DAFB?style=flat-square&logo=react)](https://react.dev)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-purple?style=flat-square)](https://ultralytics.com)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10-orange?style=flat-square)](https://mediapipe.dev)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE)

An AI-powered automotive safety system for real-time occupant classification, driver behaviour monitoring, and contactless vital signs detection.

</div>

---

## Project Overview

This branch is a **research/demo prototype** for driver monitoring and basic
occupant presence detection. It is not an automotive-qualified safety system.

## Implemented in this branch

### Driver monitoring
- FaceAttribNet (ONNX Runtime) predicts eye openness, transparent eyeglasses,
  and sunglasses as separate attributes.
- Sunglasses scores are temporally smoothed. EAR/PERCLOS processing is blocked
  when the eye channel is classified as occluded or the model is unavailable.
- Sleeping uses consecutive closed-eye predictions, with EAR as a fallback
  when the learned eye state is uncertain.
- Drowsiness uses a 30-second rolling closed-eye ratio. This is a **PERCLOS
  proxy**, not a calibrated measurement of 80%-pupil occlusion.
- Head-turn distraction uses a canonical face model and a short neutral
  forward-facing calibration at startup.
- Phone detection uses YOLOv8 COCO class 67. It detects a phone object near the
  visible driver; it does not prove that the driver is holding or using it.

### Occupant detection
- YOLOv8 COCO detects visible people and a limited set of animals (cat, dog,
  horse, sheep, cow).
- The output is a frame-level person/pet count, not seat assignment.

### Vital-sign estimates
- rPPG provides experimental pulse and breathing-rate estimates from forehead
  color changes.
- The displayed BPM band is only a heart-rate proxy. HRV-based stress detection
  is **not implemented**.

### Alerts
- Driver alerts: drowsy, sleeping, distracted, and phone-object detection.
- Vital alerts: high/low BPM and abnormal breathing, subject to the experimental
  signal-quality gate.
- Alerts remain visible in the demo for a short active period and are logged
  to JSON.

## Not implemented in this branch

- Adult-versus-child-versus-infant classification.
- Infant-left-alone detection from live camera input.
- Seatbelt detection or per-seat occupancy mapping.
- Validated HRV-based stress estimation.
- A backend API or React dashboard in this branch.

See [the detection capability matrix](docs/detection_classes.md) and
[the sunglasses validation guide](docs/sunglasses_detection.md) for limitations
and required evaluation steps.

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Vision / Detection | YOLOv8n (Ultralytics) |
| Face Analysis | MediaPipe Face Mesh (468 landmarks) |
| Vital Signs | rPPG (custom implementation) |
| Signal Processing | SciPy + NumPy (Butterworth filter, FFT) |
| Computer Vision | OpenCV |
| Backend API | FastAPI + Uvicorn |
| WebSocket | FastAPI WebSocket |
| Frontend | React + Vite + Recharts |
| HTTP Client | Axios |
| Notifications | Plyer (Windows toast) |
| Version Control | GitHub (Private repo) |
| Runtime | Python 3.11 + Node.js |

---

## 📁 Project Structure

```
occupant-dms-autoliv/
│
├── src/
│   ├── occupant/
│   │   └── occupant_detector.py     # YOLOv8 occupant detection
│   ├── driver/
│   │   └── driver_monitor.py        # MediaPipe driver monitoring
│   ├── vitals/
│   │   └── rppg.py                  # rPPG vital signs
│   ├── alerts/
│   │   └── alert_engine.py          # Multi-level alert system
│   ├── backend/
│   │   ├── api.py                   # FastAPI + WebSocket
│   │   └── main.py                  # FastAPI entry
│   ├── dashboard/                   # React + Vite frontend
│   ├── main.py                      # Background service runner
│   └── demo_recorder.py             # Demo video recorder
│
├── data/
│   ├── raw/                         # Raw datasets (gitignored)
│   ├── processed/                   # Processed data
│   └── labels/                      # Annotation files
│
├── models/                          # Trained model weights (gitignored)
├── notebooks/                       # EDA and research notebooks
├── docs/                            # Documentation and reports
├── demo/                            # Demo videos and screenshots
├── logs/                            # Runtime logs (gitignored)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Installation

### Prerequisites
- Python 3.11+
- Node.js 18+
- Webcam

### 1. Clone the repository

```bash
git clone https://github.com/manvithh06/occupant-dms-autoliv.git
cd occupant-dms-autoliv
```

### 2. Create virtual environment

```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Install frontend dependencies

```bash
cd src/dashboard
npm install
cd ../..
```

---

## 🚀 Running the Project

### Option 1 — Full System (Backend + Dashboard)

**Terminal 1 — Backend:**
```bash
git checkout backend/abhinav
uvicorn src.backend.api:app --reload --host 0.0.0.0 --port 8000
```

**Terminal 2 — Dashboard:**
```bash
git checkout frontend/adish
cd src/dashboard
npm run dev
```

Open browser → `http://localhost:5173` → Click **START**

Also open → `http://localhost:8000/start` to start the camera loop.

---

### Option 2 — Background Service (Silent, with notifications)

```bash
git checkout ml/manvith
cd src
python main.py
```

---

### Option 3 — Demo Recorder (Camera view + video recording)

```bash
git checkout ml/manvith
cd src
python demo_recorder.py
```

---

### Option 4 — Run Individual Modules

```bash
# Occupant detection only
python src/occupant/occupant_detector.py

# Driver monitoring only
python src/driver/driver_monitor.py

# rPPG vital signs only
python src/vitals/rppg.py

# Alert engine test
python src/alerts/alert_engine.py
```

---

## 📊 Live Results

| Module | Metric | Observed Result |
|--------|--------|----------------|
| Occupant Detection | Confidence | 87% average on webcam |
| Driver Monitoring | Sleeping detection | Within 20 frames of eye closure |
| Driver Monitoring | Distraction | Detected at >20° head yaw |
| Driver Monitoring | Phone detection | YOLOv8 class 67 working |
| Vital Signs (rPPG) | Heart rate | 78 BPM measured live |
| Vital Signs (rPPG) | Breathing rate | 12 /min measured live |
| Alert Engine | Alert types | 9 alert types firing correctly |
| Backend API | WebSocket | ~500ms live update interval |

---

## 🔔 Alert Types

| Alert | Level | Trigger |
|-------|-------|---------|
| Driver Sleeping | CRITICAL | EAR < 0.25 for ≥ 20 frames |
| Phone Use | CRITICAL | YOLOv8 detects phone |
| Infant Alone | CRITICAL | Infant detected, no adult |
| Low Heart Rate | CRITICAL | BPM < 50 |
| Driver Drowsy | WARNING | PERCLOS > 80% |
| Driver Distracted | WARNING | Head yaw > 20° |
| High Heart Rate | WARNING | BPM > 100 |
| High Stress | WARNING | Stress level = high |
| Abnormal Breathing | WARNING | < 8 or > 25 breaths/min |

---

## 🛣️ Roadmap

- [x] Phase 1 — Research, datasets, project setup
- [x] Phase 2 — Occupant detection (YOLOv8)
- [x] Phase 3 — Driver monitoring (MediaPipe + EAR + PERCLOS)
- [x] Phase 4 — Vital signs (rPPG)
- [x] Phase 5 — Alert engine
- [x] Phase 6 — FastAPI backend + WebSocket
- [x] Phase 7 — React dashboard
- [x] Phase 8 — Background service + Windows notifications
- [x] Phase 9 — Demo recorder
- [ ] Phase 10 — rPPG accuracy validation (UBFC-rPPG dataset)
- [ ] Phase 11 — Hardware integration (RealSense D435i + Jetson)
- [ ] Phase 12 — mmWave radar vital signs (TI IWR6843AOP)
- [ ] Phase 13 — In-vehicle deployment

---

 Team Autoliv — NMAM Institute of Technology, Mangaluru
</div>

---

## Drowsiness calibration and STM32 output

The vision thresholds and safety-board UART settings are in
`config/drowsiness.toml`. `ear_closed = 0.22` is provisional; calibrate it with
labelled OV9281 captures before a vehicle test. The service writes a vision CSV
to `logs/` for every run. Use `DMS_SESSION_LABEL=open` and
`DMS_SESSION_LABEL=closed` for calibration recordings, then run:

```sh
PYTHONPATH=src python tools/calibrate_ear.py logs/vision_open.csv logs/vision_closed.csv
```

The serial safety output is disabled by default. On the Pi, install
`requirements-pi.txt`, set `[output].enabled = true`, choose the STM32 UART
device, and run the service. It sends newline-delimited JSON at 10 Hz. See
[`docs/pi_validation_and_dataset.md`](docs/pi_validation_and_dataset.md) for the
hardware acceptance checklist, protocol, eyewear behavior, and dataset process.


## Sunglasses-aware eye monitoring

The current driver-monitoring branch uses FaceAttribNet (ONNX Runtime) to classify sunglasses separately from transparent eyeglasses. Install ONNX Runtime and download the model before starting the live monitor:

```powershell
python -m pip install onnxruntime
python tools/download_face_attribute_model.py
```

See [the sunglasses detection and validation guide](docs/sunglasses_detection.md) for details and limitations.
