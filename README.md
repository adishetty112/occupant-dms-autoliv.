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

## Frozen normal-camera baseline

This branch preserves the existing non-thermal RGB/webcam pipeline as the
reference implementation. It uses the current OpenCV camera path, MediaPipe
Face Mesh, FaceAttribNet ONNX, YOLOv8n COCO, and experimental rPPG components.
Thermal-camera capture, thermal-specific models, and RGB/thermal sensor fusion
are **not included**. Develop those later on a separate feature branch; do not
replace or mix thermal logic into this baseline. The optional OV9281/850 nm
near-infrared setup described in the Pi validation guide is NIR, not thermal.

## Implemented in this branch

### Driver monitoring
- FaceAttribNet (ONNX Runtime) predicts eye openness, transparent eyeglasses,
  and sunglasses as separate attributes.
- Sunglasses scores are temporally smoothed. EAR/PERCLOS processing is blocked
  when the eye channel is classified as occluded or the model is unavailable.
- Sleeping uses consecutive closed-eye predictions, with EAR as a fallback
  when the learned eye state is uncertain.
- Drowsiness uses a 10-second rolling bilateral closed-eye ratio, with at least
  6 seconds of valid coverage, a 25% threshold, 0.5-second confirmation, and
  0.4-second open-eye recovery. This is a responsive prototype **PERCLOS
  proxy**, not a standards-calibrated measurement.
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

## Tech Stack

| Area | Implemented technology |
|---|---|
| Object detection | YOLOv8n pretrained on COCO |
| Face landmarks | MediaPipe Face Mesh |
| Eye / eyewear attributes | FaceAttribNet ONNX + ONNX Runtime |
| Image processing | OpenCV |
| Numerical processing | NumPy + SciPy |
| Pulse / breathing prototype | rPPG signal processing |
| Alerts | Python alert engine + JSON log |
| Camera demo | OpenCV VideoCapture / VideoWriter |

A FastAPI backend and React dashboard are not included in the current branch.

## Project Structure

```text
occupant-dms-autoliv/
├── config/
│   └── drowsiness.toml
├── docs/
│   ├── detection_classes.md
│   ├── pi_validation_and_dataset.md
│   └── sunglasses_detection.md
├── models/                         # downloaded model files (gitignored)
├── src/
│   ├── alerts/alert_engine.py
│   ├── communication/safety_sender.py
│   ├── driver/
│   │   ├── driver_monitor.py
│   │   └── face_attribute.py
│   ├── occupant/occupant_detector.py
│   ├── vitals/rppg.py
│   ├── telemetry/csvlog.py
│   ├── demo_recorder.py
│   └── main.py
├── tests/
├── tools/
│   ├── calibrate_ear.py
│   ├── download_face_attribute_model.py
│   ├── evaluate_driver_conditions.py
│   └── evaluate_sunglasses_video.py
├── yolov8n.pt
├── requirements.txt
└── README.md
```

## Installation (Windows)

Use Python 3.11 and run commands from the repository root.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install onnxruntime
python tools/download_face_attribute_model.py
```

The FaceAttribNet ONNX weights are downloaded separately and checksum-verified.
Do not commit the downloaded model file to Git.

## Run the Demo Recorder

Open Camo Studio first and confirm its live preview is visible. The current
branch defaults to camera index 1 at 1280x720, but the index can be changed
without editing code.

```powershell
$env:DMS_CAMERA_INDEX = "1"
$env:PYTHONPATH = "$PWD\src"
python -m src.demo_recorder
```

Press **Q** to stop. The MP4 is saved under `demo/`.

## Run Tests

```powershell
python -m unittest discover -s tests -v
```

## Evaluate a Saved Driver-Monitoring Clip

Start each clip with the subject facing forward for about one second so neutral
head-pose calibration can complete. Use staged, parked footage only.

```powershell
python tools/evaluate_driver_conditions.py "path\to\test_video.mp4" --csv logs/driver_condition_eval.csv
python tools/evaluate_sunglasses_video.py "path\to\test_video.mp4" --csv logs/sunglasses_eval.csv
```

Review the CSV against manually labelled segments. Do not use adjacent frames
from the same recording as independent train/test samples.

## Current Alert Inputs

| Alert | Current trigger source |
|---|---|
| Sleeping | Both eyes must be classified closed continuously for 3 seconds; the timer resets on reopening, loss of face/eye visibility, or a long observation gap. |
| Drowsy | Time-weighted bilateral closed-eye ratio over 10 seconds; requires at least 6 seconds of valid observations and a 25% ratio, then 0.5 seconds of confirmation. It clears after 0.4 seconds of continuously open eyes. This is a prototype proxy, not standards-compliant PERCLOS. |
| Distracted | Head yaw relative to neutral startup baseline |
| Phone detected | YOLOv8 COCO phone object detection |
| High / low heart rate | Experimental rPPG BPM estimate |
| Abnormal breathing | Experimental rPPG breathing estimate |

Infant-alone, seatbelt-off, and physiological high-stress alerts have no live
detector in this branch and are not claimed as implemented.

## Validation Status

No automotive accuracy claim is made. Each condition must be evaluated on
separate recordings from multiple people, camera positions, lighting levels and
eyewear types. The model and thresholds in this branch are starting points for
research, not production safety limits.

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
