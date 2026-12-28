# Raspberry Pi validation and dataset collection

## Pi 5 + OV9281 acceptance run

1. Install ONNX Runtime and download the FaceAttribNet model using
   `python tools/download_face_attribute_model.py`. Confirm that
   `models/face_attrib_net.onnx` exists and its checksum is verified.
2. Connect the OV9281 and 850 nm illuminator, confirm the camera appears in
   `rpicam-hello --list-cameras`, then start the service from `src/` with
   `python main.py`.
3. Run in a dark cabin for at least 15 minutes. Record FPS and Pi temperature;
   verify sustained performance without thermal throttling. FaceAttribNet was
   demonstrated on visible-light face imagery in its published examples. Its
   behaviour on monochrome OV9281/850 nm near-infrared frames is **not
   established** by those examples and must be validated separately before
   relying on the sunglasses result for that camera.
4. Test no eyewear, transparent glasses, dark sunglasses, tinted lenses,
   head turns, and transitions when glasses are put on/removed. Confirm that
   clear eyes return to `vision_status: "available"`, while detected sunglasses
   produce `vision_status: "occluded"` and suppress EAR/PERCLOS. Missing or
   failed models must remain unavailable, not be treated as clear eyes.

## EAR calibration

Record separate, labelled captures for each of 2–3 participants at the mounted
camera position: 30 seconds naturally open (`label=open`) and several deliberate
eye closures (`label=closed`). Give each run its label with
`DMS_SESSION_LABEL=open python main.py` or `DMS_SESSION_LABEL=closed python main.py`.
Exclude `vision_status != available` rows, then run:

```sh
PYTHONPATH=src python tools/calibrate_ear.py logs/vision_open.csv logs/vision_closed.csv
```

Set the printed value as `drowsiness.ear_closed` in `config/drowsiness.toml` only
when the open/closed distributions do not overlap. Preserve the raw video and
CSV under a participant pseudonym, with consent, and include normal driving,
blinks, microsleeps, and yawns in the simulator dataset.

## STM32 UART protocol

Set `output.enabled = true`, configure `output.port`, and install `pyserial` on
the Pi. At 10 Hz the program writes one UTF-8 NDJSON line, e.g.:

```json
{"level":1,"ear":0.21,"perclos":0.18,"reason":"drowsy","vision_status":"available","vision_available":true}
```

`vision_available: false` is the hand-off signal for the STM32 fusion logic to
weight ECG/PPG, steering-grip, and seat-breathing inputs rather than eye data.
The physical UART voltage levels, pin mapping, watchdog timeout, and CAN frame
format must be agreed with the safety-board firmware team before vehicle use.
