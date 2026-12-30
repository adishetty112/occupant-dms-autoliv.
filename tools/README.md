# Developer Tools

The complete application is launched from the repository root:

```powershell
python run_dms.py
```

The root launcher starts the integrated RGB DMS demo and its NORMAL RGB /
THERMAL / BOTH preview selector. The scripts below are supporting utilities
for calibration, capture, model experiments and evaluation. They are not
required to start the complete application.

File paths are intentionally kept stable so existing commands and project
notes do not break. Run commands from the repository root unless a script
explicitly documents otherwise.

## Compatibility launcher

| Script | Purpose |
|---|---|
| `run_dms.py` | Compatibility wrapper; delegates to the root `python run_dms.py`. |

Prefer the root launcher in new instructions.

## Setup and calibration

| Script | Purpose / command |
|---|---|
| `download_face_attribute_model.py` | Download and SHA-256 verify FaceAttribNet: `python tools/download_face_attribute_model.py`. |
| `calibrate_ear.py` | Derive EAR thresholds from labelled open/closed eye CSV recordings. |

## Camera and sensor capture

| Script | Purpose / command |
|---|---|
| `collect_webcam_rgb_pseudolabels.py` | Capture webcam frames with MediaPipe pseudo-labels for the separate RGB adaptation experiment. |
| `run_mlx90640_capture.py` | Preview and collect labelled real MLX90640 temperature frames. |
| `run_webcam_rgb_ear_monitor.py` | Experimental webcam EAR/closure monitor; not the full DMS. |

## Evaluation and visual audit

| Script | Purpose |
|---|---|
| `evaluate_driver_conditions.py` | Evaluate driver-condition output on a saved video. |
| `evaluate_sunglasses_video.py` | Evaluate eyewear/visibility behavior on a saved video. |
| `compare_sftl_checkpoints.py` | Compare thermal landmark checkpoints on a fixed split. |
| `visualize_sftl_test.py` | Export landmark predictions and visual error overlays. |

## Training and export

| Script | Purpose |
|---|---|
| `train_mlx90640_presence.py` | Train the experimental coarse presence model using labelled MLX90640 data. |
| `mlx90640_presence_model.py` | Model definition used by the MLX90640 trainer and runner. |
| `train_sftl_landmarks_aug.py` | Train the separate SF-TL54 thermal landmark experiment. |
| `train_webcam_rgb_adaptation.py` | Train the separate MediaPipe-pseudo-label webcam experiment. |
| `export_sftl_landmarks_onnx.py` | Export the thermal landmark model to ONNX. |

## Isolated thermal and webcam experiments

| Script | Purpose |
|---|---|
| `run_mlx90640_presence.py` | Run the MLX90640 presence experiment with a locally trained checkpoint. |
| `run_thermal_demo.py` | Stand-alone thermal-camera/model diagnostic. |
| `run_thermal_landmarks.py` | ONNX thermal landmark diagnostic. |
| `run_thermal_landmarks_pt.py` | PyTorch thermal landmark diagnostic. |
| `run_thermal_landmarks_webcam.py` | Webcam smoke test for the thermal landmark model. |
| `run_thermal_webcam_demo.py` | Pseudo-thermal webcam experiment using the webcam-adapted model. |

## Preservation and status

- Trained checkpoints, downloaded ONNX files, captured frames, datasets and
  generated reports are local artifacts and are normally gitignored.
- The MLX90640 32×24 channel is not an eye/yawn/sleep detector. The presence
  model requires real sensor captures and separate validation.
- Experimental thermal landmark and webcam adaptation scripts are not part of
  the standard full DMS runtime.
