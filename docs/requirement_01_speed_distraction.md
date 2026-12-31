# Requirement 1 — speed-gated sideways distraction

## Vehicle-speed input

The full DMS reads `logs/vehicle_speed.json` by default. A real CAN/OBD/GPS
bridge must atomically replace this file with an object containing numeric
`speed_kmh`, for example:

```json
{"speed_kmh": 52.4}
```

The file must be refreshed at least once per second. The DMS rejects values
older than 1.5 seconds, non-numeric values, negative values, and values above
300 km/h. Override the path with `DMS_VEHICLE_SPEED_FILE`; change the freshness
limit with `DMS_VEHICLE_SPEED_STALE_SECONDS`.

No speed is synthesized by the DMS. Until a real vehicle-data bridge writes
the file, the monitor reports speed unavailable and does not raise this
speed-dependent distraction alert.

## Implemented rule

- Below 40 km/h: distraction detection is disabled.
- Exactly 40 km/h: no evaluation; the supplied requirement leaves this
  boundary unspecified.
- Above 40 km/h: calibrated sideways yaw is monitored.
- Trigger ALERT only after sideways yaw persists for strictly more than
  10 seconds.
- Looking up/down (pitch) alone does not count as sideways distraction.
- Forward recovery, missing/stale speed, unavailable head pose, or a camera
  observation gap over 0.75 seconds resets the timer.

The sideways yaw enter/exit thresholds reuse existing configured head-pose
thresholds. The requirements PDF does not specify degrees, so those remain
configuration values.

## Validation

Automated tests cover the speed boundary, low-speed disable, strict timing,
forward recovery, stale/missing speed and dropped-frame gaps. End-to-end vehicle
validation still requires the actual CAN/OBD/GPS speed producer.
