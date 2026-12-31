# Integrated RGB and MLX90640 preview

The full Occupant DMS is one application in one repository. Use the root
launcher; do not start the RGB and thermal channels as separate application
processes.

## Canonical run command

From the repository root with the Python 3.11 environment activated:

```powershell
$env:DMS_CAMERA_INDEX = "1"
python run_dms.py
```

This starts the complete demo pipeline: RGB driver monitoring, occupant
detection, rPPG estimates, alerts, recording, and the shared preview selector.
Press Q to exit.

## Preview controls

- **NORMAL RGB** — show the RGB camera with the DMS overlay.
- **THERMAL** — show the raw MLX90640 32×24 temperature array.
- **BOTH** — show the RGB DMS preview and thermal map side by side.

The RGB DriverMonitor continues analyzing every RGB frame in all three display
modes. Thermal acquisition is initialized when THERMAL or BOTH is selected.
The thermal pane is currently a temperature visualization/acquisition path;
it does not detect eyes, yawns, sleep or drowsiness. Validated RGB/thermal
inference fusion is not implemented.

## Other entry points

- `tools/run_dms.py` is a compatibility wrapper for the root launcher. It
  starts the same complete demo.
- `src/main.py` is a smaller RGB/telemetry service, not the full demo.
- `tools/run_thermal_demo.py` and other experimental runners are for isolated
  hardware/model development, not the standard integrated application.

## Hardware behavior

Thermal hardware is initialized only after selecting THERMAL or BOTH. RGB-only
use does not require Raspberry Pi I²C packages. On the Raspberry Pi, install
`requirements-mlx90640.txt` and verify the exact breakout pinout, I²C wiring,
logic voltage and sensor address before testing.

Thermal initialization and polling run on a background worker so a slow I²C
read does not block the RGB processing loop. If the sensor is missing or
fails, the thermal pane displays an error while RGB monitoring continues.
The worker is stopped when the application exits.

The heat map is a visualization of raw Celsius readings, not a trained person
classifier. A 32×24 MLX90640 array cannot provide facial landmarks or reliable
eye, yawn or head-pose measurements.


## Automatic eyewear priority

When the RGB FaceAttribNet model reports stable eyeglasses or sunglasses
probabilities, the selector automatically changes the preview to THERMAL.
The switch uses separate enter/exit thresholds and consecutive-frame
hysteresis to reduce display flicker. After eyewear confidence remains below
the exit threshold, an automatically selected THERMAL view returns to NORMAL
RGB. The operator can still use the preview buttons to select a view manually.

RGB driver analysis continues to run while THERMAL is displayed. The MLX90640
pane remains a raw 32x24 temperature visualization only. It does not provide
facial landmarks or validated eye, yawn, or drowsiness analysis. If the
FaceAttribNet model is missing, eyewear probabilities are unavailable and
automatic switching is not triggered. Download and verify that model with:

```powershell
python tools/download_face_attribute_model.py
```
