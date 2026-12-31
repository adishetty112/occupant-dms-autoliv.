# Daydreaming detection

## Requirement
The supplied DMS requirements specify a daydreaming condition when the face is
stable, the driver is looking straight, and both eyes are looking straight for
MORE than 10 seconds. The first occurrence produces three beeps, the second a
louder beep, and the third a CRITICAL alert.

## Current implementation
- The RGB Face Mesh path requires a valid face and calibrated head pose.
- Relative yaw and pitch must stay inside configured neutral limits and remain
  stable over the configured pose-stability window.
- The face centre and apparent width (cheek landmarks) must also remain stable
  in-frame over the configured face-stability window.
- Both iris centres from the refined 478-point Face Mesh must lie within the
  configured horizontal and vertical centre tolerances.
- Eye visibility must be reliable. Sunglasses, missing eye-attribute model
  output, and no-face frames cannot start a new daydreaming interval.
- Normal short blinks/uncertain samples are tolerated for the configured gaze
  grace interval.
- One continuous episode emits only one event. The detector re-arms only after
  the condition has been absent for the configured re-arm interval.
- Occurrence count is scoped to the detected-driver session and resets after
  15 consecutive no-face frames.

## Configurable engineering thresholds
The PDF does not supply numerical gaze/pose tolerances, pose/face-stability
windows, face translation/scale limits, blink grace, or episode re-arm interval. Initial values are in
`config/drowsiness.toml`. Validate them using recorded driver footage from the
actual camera position, driver seating position, lighting and eyewear.

## Audio response
The first event plays three short beeps. The second plays one longer beep with
a higher PCM amplitude at the same system output volume. The third plays a
three-tone critical pattern and logs/shows a CRITICAL alert. Windows uses
standard-library `winsound`; Linux/macOS use `aplay`, `paplay`, or `afplay`
when available. If no audio backend is installed, the DMS retains the visual
and log alert and writes a warning to the application log.

## Validation boundary
Unit tests cover gaze geometry, pose stability, strict greater-than-10-second
timing, one-event-per-episode latching, occurrence escalation, audio WAV
generation and alert severity. They do not replace live camera testing. Check
normal blinking, head motion, day/night lighting, glasses and camera angle
before treating the condition as safety-critical.
