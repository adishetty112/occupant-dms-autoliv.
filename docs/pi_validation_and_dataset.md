# Raspberry Pi validation and dataset collection

## Pi 5 + OV9281 acceptance run

1. Connect the OV9281 and 850 nm illuminator, confirm the camera appears in
   `rpicam-hello --list-cameras`, then start the service from `src/` with
   `python main.py`.
2. Run in a dark cabin for at least 15 minutes with the illuminator on. Record
   the FPS reported by the camera pipeline and Pi temperature; accept only a
   sustained 30 FPS or more without thermal throttling. The processing path
   applies CLAHE to mono OV9281 frames before they reach MediaPipe.
3. Verify at least one run with no eyewear, clear glasses, and dark sunglasses.
   With dark glasses the output must become `vision_status: "occluded"` after
   the configured debounce, never `sleeping` based on synthetic eye landmarks.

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
