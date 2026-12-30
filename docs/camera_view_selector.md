# Clickable RGB and MLX90640 preview

The repository contains one DMS application with an RGB driver-monitoring
pipeline and an optional MLX90640 thermal display. No second repository or
separate application folder is required.

## Preview controls

Both supported entry points expose the same three preview choices:

- **NORMAL RGB** — show the normal camera and its DMS overlay.
- **THERMAL** — show the raw MLX90640 32×24 temperature array.
- **BOTH** — show the RGB DMS preview and thermal map side by side.

Click the controls at the top of the OpenCV window. Press Q to exit.
The RGB DriverMonitor continues analyzing every RGB frame in all three
display modes. The thermal channel is a display/acquisition channel only;
it does not currently detect eyes, yawns, sleep, or drowsiness, and no
validated RGB/thermal fusion decision is made.

## Run

From the repository root with the Python 3.11 environment activated:

    $env:PYTHONPATH = "$PWD\src"
    python -m src.main

The full demo recorder (occupant detection, rPPG display, alerts, and optional
recording) also has the selector:

    $env:PYTHONPATH = "$PWD\src"
    python -m src.demo_recorder

## Hardware behavior

Thermal hardware is initialized only after selecting THERMAL or BOTH. RGB-only
use does not import or require Raspberry Pi I2C packages at runtime. Install
requirements-mlx90640.txt on the Raspberry Pi and verify the exact breakout,
I2C wiring, logic voltage, and address before testing the sensor.

Thermal initialization and polling run on a background worker so a slow I2C
read does not block the RGB processing loop. If the sensor is missing or fails,
the thermal pane displays an error while RGB monitoring continues. The worker
is stopped when the application exits.

The heat map is a visualization of raw Celsius readings, not a trained person
classifier. A 32×24 MLX90640 cannot provide facial landmarks or reliable eye,
yawn, or head-pose measurements. Do not describe this as validated sensor
fusion.
