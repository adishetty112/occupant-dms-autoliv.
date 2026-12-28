# Dual RGB and Thermal Driver Monitoring Architecture

## Goal

Support the same DMS application and common driver-state/alert interface with
either a conventional visible-light RGB camera or a long-wave-infrared (LWIR)
thermal camera.

This does **not** mean reusing the same RGB model weights on thermal images.
The current RGB branch uses MediaPipe Face Mesh and FaceAttribNet ONNX, whose
published RGB examples do not establish thermal-domain performance. Thermal
frames require their own trained perception checkpoint and calibrated
preprocessing. Both branches should emit the same core state fields so the
existing alert engine can consume them.

## Branch boundaries

- Frozen normal-camera reference: `baseline/normal-camera-v1`.
- Thermal development: `feature/thermal-camera`.
- Do not add thermal implementation to the baseline branch or alter the
  existing RGB DriverMonitor while implementing the thermal backend.

## Current code in this feature branch

- `src/thermal/frame.py`: preserves single-channel pixels, timestamp, units,
  and sensor identity without changing source bit depth.
- `src/thermal/preprocessing.py`: deterministic fixed-range normalization to
  a one-channel NCHW model tensor. Raw counts and temperature units require
  explicit calibration bounds; per-frame auto-normalization is intentionally
  avoided.
- `src/thermal/onnx_driver_model.py`: thermal-specific ONNX Runtime adapter.
- `src/thermal/driver_monitor.py`: maps thermal model outputs into the common
  DMS driver-state fields and reuses the existing temporal-condition classes.
- `src/thermal/opencv_source.py`: strict monochrome UVC capture adapter.
- `src/driver/monitor_factory.py`: selects RGB or thermal perception based on
  `DMS_CAMERA_MODE`.
- `tools/run_thermal_demo.py`: previews a UVC thermal camera and shows the
  inference status.

## Thermal ONNX output contract

The thermal ONNX file is expected at
`models/thermal_driver_v1.onnx` and must take one float32 NCHW tensor
`[1, 1, H, W]`. It must return one tensor containing exactly five values:

1. `face_probability` in [0, 1].
2. `left_eye_open_probability` in [0, 1].
3. `right_eye_open_probability` in [0, 1].
4. `relative_yaw_degrees` in [-90, 90], relative to a forward-facing pose.
5. `relative_pitch_degrees` in [-90, 90], relative to a forward-facing pose.

The checkpoint must be trained and exported to this contract before thermal
drowsiness/distraction inference is available. If the checkpoint is absent or
fails, the monitor reports `vision_unavailable`; it must not fabricate an
`alert`/awake state.

## Sensor input and preprocessing

The OpenCV adapter currently accepts a single-channel monochrome UVC stream.
A vendor SDK adapter should implement the `ThermalSource` protocol when a
camera exposes radiometric raw counts or calibrated temperature arrays.

A pseudocolor three-channel preview is rejected. For raw counts, Celsius, or
Kelvin frames, configure fixed `input_min` and `input_max` values from the
camera calibration and training data. These bounds and preprocessing must be
identical during training and inference. Keep original 14/16-bit data for
storage and annotation; display normalization must never replace model input.

## Camera selection

Use the unified launcher for either modality. The existing RGB demo remains
unchanged and remains the default.

```powershell
# Existing normal camera
$env:DMS_CAMERA_MODE = "rgb"
python tools/run_dms.py

# Thermal camera
$env:DMS_CAMERA_MODE = "thermal"
$env:DMS_THERMAL_CAMERA_INDEX = "0"
$env:DMS_THERMAL_UNITS = "grayscale"
python tools/run_dms.py
```

Thermal camera index and units can also be set in `config/thermal.toml`.
For radiometric input, use `raw_counts`, `celsius`, or `kelvin` and set
matching fixed `input_min` / `input_max` values in that file.

The monitor factory can also select the backend programmatically:

```python
from driver.monitor_factory import create_driver_monitor

monitor = create_driver_monitor("rgb")      # existing RGB monitor
monitor = create_driver_monitor("thermal")  # thermal ONNX monitor
```

The current thermal path supports thermal driver face/eye-state/head-pose
outputs only. RGB-specific rPPG pulse estimation, sunglasses classification,
YOLO phone detection, and occupant/pet detection are not automatically
available on thermal frames. They need separate validation or thermal models.

## Dataset and model training status

No trained thermal ONNX checkpoint is committed in this repository yet.
The public ThermalImagesDataset associated with Knapik et al. (2024) is a
useful academic starting point for thermal face/yawning/head-pose work, but its
repository restricts use to academic/research purposes and explicitly excludes
commercial use. Its in-vehicle data includes six people, so it is not adequate
alone for broad generalization. Check the dataset terms directly before use:

- https://github.com/mat02/ThermalImagesDataset
- https://www.mdpi.com/2079-9292/13/17/3502

The model must be trained and evaluated using subject-independent splits. Keep
all frames from a participant/session in one split to prevent adjacent-frame
leakage. Collect additional labelled footage from the target camera at the
actual mounting position, including eyewear, face angles, yawning, normal
talking, eye closure, different cabin temperatures, and different drivers.

## Validation gate

Before enabling thermal alerts beyond a research demo:

- Verify camera SDK format, bit depth, radiometric mode, frame rate, timestamps,
  and dropped-frame behavior.
- Confirm that the model's face/eye/head-pose outputs are calibrated on the
  target camera.
- Evaluate per-person sensitivity, specificity, false alerts per hour,
  missed events, latency, and unavailable-camera behavior.
- Test glasses, facial occlusion, sunlight/thermal reflections, cabin HVAC,
  camera vibration, and changes in ambient temperature.
- Keep RGB and thermal results separately reported until cross-modal fusion is
  evaluated.

This repository remains a research/demo prototype, not an automotive-qualified
safety system.
