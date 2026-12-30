# MLX90640 55° thermal-array model

This branch targets the MLX90640 55° × 35° 32×24 thermal array listed in the
hardware specification. It does NOT use or resize the SF-TL54 54-landmark model.

## What this sensor-specific model does

The initial MLX90640 model is a coarse **person-presence classifier** over the
raw 32×24 Celsius temperature map. It is not a face-landmark, eye-closure,
drowsiness, or breathing detector. The MLX90640 provides 768 thermal pixels;
upsampling them does not create additional spatial detail.

The RGB Raspberry Pi Global Shutter camera remains the primary source for
eye closure, head pose, and detailed face monitoring. The MLX90640 is a
separate thermal channel for presence/temperature experiments.

## Raspberry Pi setup

1. Enable I2C using `sudo raspi-config` → Interface Options → I2C.
2. Connect the breakout to 3.3V, GND, SDA and SCL. Check the exact breakout
   pinout before powering it.
3. From the repository root, install:
   `python3 -m pip install -r requirements-mlx90640.txt`
4. Check the I2C address (normally 0x33) with `i2cdetect -y 1`.
5. Preview and collect labelled data:
   `python tools/run_mlx90640_capture.py --split train`
   Press P when a person is in the sensor's installed field of view and N
   when nobody is in it. Capture multiple positions and cabin conditions.
6. Stop the program. Start a separate validation session:
   `python tools/run_mlx90640_capture.py --split val`
   Capture person/no-person examples from a different session.

## Train

Copy `data/mlx90640_presence/` from the Raspberry Pi to this repository.
Then run on a machine with PyTorch:

`python tools/train_mlx90640_presence.py --epochs 30`

The checkpoint is written to
`models/mlx90640_presence_v1.pt`. It is intentionally not committed.

## Run on Raspberry Pi

After copying the checkpoint into `models/`:

`python tools/run_mlx90640_presence.py`

The model uses CPU inference; the input remains the calibrated 24×32 temperature
array. Do not feed a colourized display image into the model.

## Data and validation requirements

Use the sensor in its final physical mounting position. Collect balanced
person-present and no-person examples across different cabin temperatures,
seating positions, clothing, and times. Keep validation recordings separate
from training sessions. A useful initial target is at least 100–200 samples
per class in each split; more is preferable. Review false positives and false
negatives before considering integration.

This is an experimental presence model and is not a safety-rated occupant or
driver monitor. It does not infer eye closure, yawning, head pose, or reliable
breathing from this low-resolution sensor.
