# Detection and condition capability matrix

This file describes what the current branch actually detects. Do not treat
placeholder alert rules or UI labels as implemented sensors.

## Driver monitoring

| Condition | Current source | Status and limitation |
|---|---|---|
| Sunglasses / eye occlusion | FaceAttribNet ONNX | Implemented as a face-level attribute prediction with temporal smoothing. Must be validated on the target camera, especially NIR. |
| Transparent eyeglasses | FaceAttribNet ONNX | Reports eyeglasses separately from sunglasses. Not a guarantee that reflections never obscure an eye. |
| Eye open / closed | FaceAttribNet left/right eye-open probabilities, with two-eye EAR fallback | Stable eye states are debounced. If either eye is clearly classified open, bilateral sleeping closure is rejected. Thresholds remain provisional and require labelled calibration. |
| Sleeping | Continuous bilateral eye closure timer | Triggers after 3.0 seconds of closed-eye observations. A confirmed reopening, loss of eye visibility, face loss, or observation gap over 0.75 seconds resets the timer. |
| Drowsiness | Time-weighted bilateral closed-eye ratio | Uses a 30-second rolling window, at least 25 seconds of valid eye observations, a provisional 0.20 ratio threshold, and 2 seconds of sustained threshold exceedance. This is a binary closed-eye proxy, not standards-compliant PERCLOS (80%-pupil-occlusion measurement). |
| Head-turn distraction | MediaPipe landmarks + solvePnP canonical face model | Basic yaw-based proxy. A neutral forward-facing baseline is collected for the first 30 valid frames after face detection. It needs validation across people and head poses and does not detect all forms of distraction or gaze direction. |
| Phone | YOLOv8n COCO class 67 | Detects a phone-shaped object. It does not prove the driver is holding or using it. Detection now runs even if the eye channel is occluded. |

## Occupant monitoring

| Condition | Current source | Status and limitation |
|---|---|---|
| Person present | YOLOv8n COCO person class | Basic person detection only. It does not classify adult versus child or assign a vehicle seat. |
| Pet present | YOLOv8n COCO classes cat/dog/horse/sheep/cow | Limited COCO animal subset. It is not a complete pet detector. |
| Infant / child left alone | None | Not implemented by the current model. The alert rule is not evidence that an infant detector exists. |
| Seatbelt status | None | Not implemented. Requires a trained seatbelt/occupant-region detector and known camera/seat geometry. |
| Per-seat occupancy | None | Current output is a frame-level person/pet count, not a seat map. |

## Vital-sign estimates

The rPPG module estimates pulse/breathing proxies from a forehead color signal.
Its current implementation assumes a fixed 30 FPS sampling rate and uses a
simple BPM band as a stress proxy. These outputs are experimental and are not
medical measurements or validated driver-state signals.

## Testing requirements

For every implemented detector, evaluate on recordings separated by person and
session. Include clear and dark eyewear, transparent glasses, eyes open/closed,
blinks, deliberate longer closures, head turns, phones both present and absent,
multiple people, lighting changes, and camera movement. Report confusion
matrices, false-positive rates, false-negative rates, and latency. Adjacent
frames from the same clip must not be split across training and test sets.
