# Sunglasses and eye-visibility detection

## Why this was changed

The previous eye-visibility check treated grayscale texture and contrast as proof
that eyelids were visible. The submitted screen recording showed false
`occluded` results while the driver's eyes were uncovered, followed by
inconsistent transitions when dark sunglasses were put on and removed. Those
image heuristics have been removed from the eye-visibility decision.

## Model

The project now uses FaceAttribNet through ONNX Runtime. The model accepts a
128x128 RGB face crop and returns five independent probabilities:

- `left_eye_open`
- `right_eye_open`
- `eyeglasses`
- `mask`
- `sunglasses`

The `sunglasses` head is evaluated separately from `eyeglasses`. Clear
prescription glasses are therefore not automatically treated as eye occlusion.
The model's output probabilities are independent; they must not be treated as a
five-class softmax.

Source and model information:
- https://github.com/yakhyo/face-attribute
- https://huggingface.co/yakhyo/uniface-weights

## Setup (Windows PowerShell)

Run from the repository root with the project virtual environment active:

```powershell
python -m pip install onnxruntime
python tools/download_face_attribute_model.py
```

The download script checks the ONNX file's SHA-256 before placing it at
`models/face_attrib_net.onnx`. The binary model is not committed to Git.

## Runtime behaviour

1. MediaPipe supplies face landmarks.
2. A padded full-face crop is created from those landmarks.
3. FaceAttribNet is evaluated every few frames.
4. The sunglasses probability is smoothed over recent predictions and passed
   through entry/exit hysteresis.
5. When sunglasses are confirmed, eye-derived EAR/PERCLOS values are cleared
   and reported as unavailable. The system does not infer that the driver is
   alert.
6. When clear eyes are confirmed, eye monitoring resumes. Transparent glasses
   can remain present without being treated as opaque sunglasses.

The demo HUD displays the visibility state and sunglasses probability. EAR and
PERCLOS display `N/A` while eye monitoring is unavailable.

## Configuration

The `[vision]` section in `config/drowsiness.toml` controls model path,
inference interval, CPU threads and temporal thresholds. The initial enter and
exit thresholds are conservative starting values, not universal calibrated
values. Do not lower the enter threshold merely to make one clip pass.

## Evaluate a recording

Use the demo monitor and record the actual camera feed with:
- no eyewear,
- transparent eyeglasses,
- dark and tinted sunglasses,
- normal and low illumination,
- forward and turned head poses,
- the glasses being put on and removed.

Review the CSV/video predictions across all conditions. Split evaluation by
recording/person rather than randomly splitting adjacent video frames. Adjacent
frames are highly correlated and can make accuracy appear misleadingly high.

## Safety limitation

This is a research/demo implementation, not a validated automotive safety
function. A single webcam recording cannot establish general accuracy. Before
using this in a vehicle, measure false-positive and false-negative rates on
multiple participants, camera positions, eyewear styles and lighting
conditions. When the model is missing, fails, or is uncertain, the eye channel
is marked unavailable rather than treated as clear.
