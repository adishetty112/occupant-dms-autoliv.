# Handoff

## Goal

Complete the Autoliv dual-camera Driver Monitoring System requirements in the canonical repository `adishetty112/occupant-dms-autoliv.` (local folder: `occupant-dms-autoliv-dual-camera`). Implement each requirement from the supplied DMS requirements PDF one at a time, preserve existing working behaviour, and validate each change with automated tests and real-camera testing before moving on. Requirement 2 is implemented but still needs live webcam/speaker validation; the next requirement is Requirement 3 (one-eye closure -> Critical).

## Current State

- Canonical repository: `adishetty112/occupant-dms-autoliv.`; branch: `main`.
- Latest known remote HEAD: `64af8bfe1a59ccff74cb0ee81590100b1e1c9c40` — `test: reset daydreaming on off-centre gaze with uncertain eye state`.
- Requirement 1 (speed-gated sideways distraction) already exists on `main` from earlier work. Do not replace or regress it.
- Requirement 2 (daydreaming) is implemented in the RGB Face Mesh path: stable face position/scale, stable calibrated head pose, centred iris gaze in both eyes, and a strict >10-second timer. First event plays three beeps; second plays a longer/louder beep; third logs/shows CRITICAL and plays a critical audio pattern.
- Latest CI run for HEAD `64af8bfe1a59ccff74cb0ee81590100b1e1c9c40` passed: https://github.com/adishetty112/occupant-dms-autoliv./actions/runs/52943755371. The workflow compiled integration modules and ran the tests successfully (7 test groups, 57 tests in total in the log).
- Requirement 2 has NOT yet been tested on the user's actual webcam or speakers. Do not describe it as field-validated or safety-certified.
- User's VS Code Explorer showed modified local files/folders (including `.gitignore`, `README.md`, `requirements.txt`, and indicators on `.github`, `config`, `docs`, `src`). Exact local Git status was not collected. Preserve these changes; do not reset, checkout-overwrite, stash, or force-pull.
- No source changes for Requirement 3 have been made yet.

## Files in Play

Files changed remotely for Requirement 2:
- `src/driver/daydreaming.py` — new detector; stable head pose, in-frame face centre/scale, iris-centre gaze, episode timing and escalation.
- `src/alerts/audio_alerts.py` — new WAV-based asynchronous beep player; Windows uses `winsound`; Linux/macOS use `aplay`, `paplay`, or `afplay`.
- `src/driver/driver_monitor.py` — integrates daydreaming monitor into the existing RGB Face Mesh driver pipeline and exposes daydreaming state/event fields.
- `src/alerts/alert_engine.py` — adds INFO first/second occurrence rules and CRITICAL third occurrence rule, plus `process_daydreaming_event`.
- `src/demo_recorder.py` — handles events, plays audio, shows daydreaming progress in HUD, closes audio player on shutdown.
- `config/drowsiness.toml` — adds configurable timing, pose, face-stability, gaze and grace thresholds.
- `tests/test_daydreaming.py` — gaze, pose/face stability, >10-second trigger, episode latch, escalation and uncertain-eye regression tests.
- `tests/test_audio_alerts.py` — beep patterns and WAV generation tests.
- `tests/test_alert_engine_conditions.py` — INFO/CRITICAL alert mapping tests.
- `.github/workflows/dual-camera-fusion-tests.yml` — compiles new modules and runs daydreaming/audio tests in CI.
- `README.md` — documents daydreaming condition and validation.
- `docs/daydreaming_detection.md` — implementation details, configurable thresholds and validation limits.
- `handoff.md` — this handoff document.

Other existing relevant files (do not assume they were changed for Requirement 2):
- `src/driver/temporal_conditions.py` — existing timing/debouncing helpers, including Requirement 1 speed-gated distraction support.
- `src/telemetry/vehicle_speed.py` — existing speed input for Requirement 1.
- `src/driver/driver_monitor.py` — also contains existing eye-closure/drowsiness and head-pose logic; inspect before implementing Requirement 3.
- `src/demo_recorder.py` — canonical live demo integration path.
- `tests/` — existing tests; run focused and full suites before concluding.

## Changes Made

- Added `DaydreamingMonitor`, `PoseStabilityGate`, `FaceStabilityGate`, `DaydreamingEscalator`, and `estimate_eye_gaze` in `src/driver/daydreaming.py`.
- The daydreaming condition uses MediaPipe refined 478-point Face Mesh iris landmarks (indices 468 and 473) and eye-corner/eyelid landmarks. Both eyes must be centred within configurable tolerances.
- Head pose must be calibrated and remain in neutral yaw/pitch limits with limited variation over a stability window. Face centre and apparent width must also remain stable over a window.
- Timer fires only when elapsed time is strictly greater than 10 seconds (not at exactly 10.0).
- One continuous episode emits one event only. It re-arms after the condition is false for 2 seconds. Occurrence count resets after the existing prolonged no-face boundary (15 consecutive no-face frames in the current driver monitor).
- Added three occurrence patterns to `AudioAlertPlayer`: first = three short beeps; second = one longer beep at higher PCM amplitude; third = three-tone critical pattern. Audio playback is on a daemon worker thread.
- Added alert rules: first and second events are INFO; third is CRITICAL.
- Added configuration keys in `config/drowsiness.toml`: `daydreaming_seconds`, `daydreaming_rearm_seconds`, `daydream_pose_stability_seconds`, `daydream_face_stability_seconds`, `daydream_face_center_span`, `daydream_face_scale_variation`, `daydream_max_yaw_span_degrees`, `daydream_max_pitch_span_degrees`, `daydream_neutral_yaw_degrees`, `daydream_neutral_pitch_degrees`, `daydream_gaze_center_x`, `daydream_gaze_center_y`, `daydream_gaze_horizontal_tolerance`, `daydream_gaze_vertical_tolerance`, and `daydream_gaze_grace_seconds`.
- No new Python package was added for Requirement 2. Audio uses the Python standard library.
- Latest known CI for final code SHA passed; still needs local and live validation.

## Dead Ends — Do Not Retry

- Do not work in the older `occupant-dms-autoliv-main` folder. It is reference/backup only. The canonical folder is `occupant-dms-autoliv-dual-camera`.
- Do not modify the friend repository or older repo. The canonical remote is `https://github.com/adishetty112/occupant-dms-autoliv..` (the repository name ends with a period).
- Do not create ZIPs or ask the user to manually copy changed source files. Make authorised source changes directly in the canonical GitHub repository and give exact local `git pull`/test commands.
- Do not claim GitHub edits have automatically changed the user's Windows working tree. They must sync with Git after first preserving/checking local modifications.
- Do not blindly run `git pull` while the working tree is dirty. User's VS Code Explorer visibly showed modified files; exact status is unknown.
- Do not reinstall Python or project dependencies without a concrete import/install failure. User already has a working project-local Python 3.11 environment and has successfully launched `run_dms.py`.
- Avoid installing both `opencv-python` and `opencv-contrib-python` distributions together; they can overwrite shared `cv2` files and caused earlier import trouble. The repository requirements were set to one OpenCV distribution.
- Do not claim the MLX90640 thermal camera can scan face/eyes/forehead. It is only 32x24 thermal data and cannot provide detailed facial landmarks. A higher-resolution thermal imager and a suitable validated model would be required.
- A previous daydreaming CI run failed after an incomplete stability-window test setup. The test was corrected to provide the full window; the final run at SHA `64af8bfe1a59ccff74cb0ee81590100b1e1c9c40` passed. Do not revert the corrected test.

## Key Decisions & Assumptions

- Work only in `occupant-dms-autoliv-dual-camera`, remote `adishetty112/occupant-dms-autoliv.`, branch `main`.
- Keep requirements PDF semantics: straight face/head/eyes for MORE than 10 seconds; first three beeps, second louder beep, third Critical.
- The PDF does not define gaze/pose tolerances, how long a condition must clear before re-arming, or the exact loudness. Current values are initial engineering assumptions, not user-approved calibration values. Verify them on real video and speaker hardware.
- “Looking straight for >10 seconds” can describe normal attentive driving. This is a potential false-positive risk inherent in the supplied requirement. Do not silently change the requested condition, but explicitly report this risk and seek user direction if calibration/testing shows unacceptable false alerts.
- Face gaze is only available when refined Face Mesh iris landmarks and reliable eye visibility are available. Sunglasses/occlusion may make this condition unavailable; do not infer straight gaze from missing landmarks.
- The first and second alert levels are INFO in the alert log because the PDF only specifies audio escalation for those occurrences. The third is CRITICAL.
- Occurrence counter currently resets after the driver's face has been absent for 15 consecutive frames. This session boundary is an implementation choice and should be checked with the user if they want escalation to persist across brief camera loss or driver changes.
- Existing app runtime is Windows, Python 3.11, VS Code PowerShell. User has successfully run the DMS using camera index 1.
- User prefers one requirement at a time, exact commands, no unnecessary dependency reinstall, no speculative success claims, and preserving existing work.

## Next Steps

1. **First action next session: inspect local changes without modifying anything.** In VS Code PowerShell, from the canonical repo root run:
   ```powershell
   git status --short
   git branch --show-current
   git rev-parse HEAD
   git remote -v
   ```
   Review and preserve the user's local modifications. Do not reset/revert them.
2. Compare local HEAD and dirty files with remote `main`. If the local modifications are unrelated, preserve them (commit or stash only with the user's approval) before syncing. Then fast-forward safely:
   ```powershell
   git pull --ff-only origin main
   ```
3. Activate/use the existing environment; do not reinstall packages:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   python --version
   ```
   Expected interpreter is Python 3.11.
4. Run Requirement 2 focused tests:
   ```powershell
   python -m unittest discover -s tests -p "test_daydreaming.py" -v
   python -m unittest discover -s tests -p "test_audio_alerts.py" -v
   python -m unittest discover -s tests -p "test_alert_engine_conditions.py" -v
   ```
5. If focused tests pass, launch live DMS:
   ```powershell
   $env:DMS_CAMERA_INDEX = "1"
   python run_dms.py
   ```
   Test straight-ahead gaze for >10 seconds, look away long enough to re-arm, repeat for the second and third events; confirm the three-beep pattern, louder second beep, third CRITICAL alert, and no repeated alerts during one uninterrupted episode. Record false positives/negatives and actual speaker audibility. Do not call Requirement 2 complete until live validation is reported.
6. Only after Requirement 2 validation, start Requirement 3 (one-eye closure -> Critical). First inspect existing eye-state classifier, eye filters/timers, state priority, alert engine, and tests. Reuse existing eye landmarks/classification; add a robust one-eye-only closure condition without breaking bilateral sleep/drowsiness handling. Implement and test Requirement 3 alone.
7. Continue one PDF requirement at a time. Preserve Requirement 1 and 2 behaviour; run relevant tests and CI after each change.

## Open Questions

- Does the user want the daydreaming occurrence counter to persist across short face-loss/camera interruptions, or is the current 15-frame no-face reset acceptable?
- What exact audio loudness should the second beep have? The current implementation uses higher PCM amplitude, but perceived loudness depends on speaker and OS volume.
- Does the user accept the current initial gaze/pose thresholds after live testing, or should they be calibrated from representative driver video?
- What should count as a separate daydreaming occurrence if the condition clears only briefly? Current re-arm interval is 2 seconds.
- Requirement 1 depends on a vehicle-speed source and threshold handling; verify its actual source and behaviour during full integration rather than assuming a physical CAN/OBD feed is connected.

## Environment Notes

- Windows + VS Code PowerShell.
- Canonical local project directory:
  `C:\Users\ADISH SHETTY\Downloads\occupant-dms-autoliv-main-extracted (2)\occupant-dms-autoliv-dual-camera`
- Local virtual environment: `.venv`; activate with:
  `\.venv\Scripts\Activate.ps1`
- Use Python 3.11. User previously confirmed MediaPipe 0.10.21, OpenCV 4.11.0, NumPy 1.26.4, and Ultralytics installed; `python run_dms.py` opened successfully.
- Camera index used successfully: `$env:DMS_CAMERA_INDEX = "1"`.
- Current known Git branch is intended to be `main`; verify locally. Remote branch is `origin/main`.
- Local working tree is likely dirty. Screenshot showed modified `.gitignore`, `README.md`, `requirements.txt` and folder change indicators; exact filenames/status are unknown. Inspect before syncing.
- Do not launch MT5, submit trading orders, or interact with the separate GoldAIBot project. This handoff is only for the Autoliv dual-camera DMS.
