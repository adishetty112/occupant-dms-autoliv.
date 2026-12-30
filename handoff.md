# Handoff

## Goal
Provide a DMS demo that keeps the existing normal RGB driver-monitoring pipeline running and lets the operator switch the preview between NORMAL RGB, THERMAL, and BOTH. When the MLX90640 arrives, verify live sensor acquisition and side-by-side display without breaking RGB monitoring; do not claim thermal drowsiness/yawn/eye detection or validated sensor fusion.

## Current State
- Remote integration branch: `feature/dual-camera-fusion`. Latest known commit: `dd63bc2d04aed82c0d2cf3989ea7771cc165347e`.
- `src/demo_recorder.py` now contains clickable preview controls and optional lazy MLX90640 initialization. RGB analysis continues in all display modes. BOTH displays the RGB DMS preview beside a rendered 32x24 thermal temperature map.
- Thermal hardware is not available yet. The thermal display and I2C read path are therefore NOT hardware-tested.
- Thermal is only a raw temperature visualization. No trained/validated MLX90640 presence model is integrated into the DMS UI; no thermal eye, yawn, sleep, or drowsiness capability exists.
- Existing RGB driver monitoring and the rest of the DMS pipeline were not redesigned in this UI change. Their normal operation has not been re-tested as part of this change.
- Unit tests already present for `DualCameraMonitor` cover RGB-only, raw thermal data reporting, and thermal read failure fallback. They have NOT been run in this session. A GitHub Actions run was not returned for the latest commit when checked; CI success is unverified.
- Local Windows checkout state is unverified. Last known local branch was `feature/thermal-camera` at `9c863af3`; a prior status showed 22,685 tracked `.venv` files and many local environment changes. Do not assume the user has switched to the integration branch or successfully stashed anything.

## Files in Play
- `src/demo_recorder.py` — modified on `feature/dual-camera-fusion`; adds preview controls, lazy MLX90640 connection/read, thermal heat-map rendering, and RGB/thermal/both display selection. Not runtime-tested.
- `README.md` — modified; documents the three preview modes and thermal limitations.
- `docs/dual_camera_architecture.md` — modified; documents preview behavior and the distinction between raw thermal display and validated fusion.
- `.github/workflows/dual-camera-fusion-tests.yml` — modified; CI compile step now includes `src/demo_recorder.py`.
- `src/fusion/dual_camera_monitor.py` — existing integration module; runs RGB analysis and polls optional thermal source, reports sensor status and temperature range only.
- `src/thermal/mlx90640_source.py` — existing MLX90640 I2C source; imports Adafruit hardware dependencies lazily in its constructor and returns a 24x32 Celsius array.
- `src/main.py` — existing optional thermal integration entry point; thermal config defaults disabled. The new clickable selector was added to `src/demo_recorder.py`, not this entry point.
- `config/drowsiness.toml` — contains `[thermal]` settings; `enabled = false`, `refresh_hz = 2`, `poll_seconds = 0.5`.
- `tests/test_dual_camera_monitor.py` — existing three mocked integration tests; execution remains unverified.
- `requirements-mlx90640.txt` — Raspberry Pi sensor dependencies: Adafruit Blinka and MLX90640 driver, NumPy, OpenCV.
- Local-only issue to inspect separately: `.venv/` is tracked by Git in the Windows checkout; `.gitignore` alone cannot untrack it. A local `requirements.backup.txt` and an accidental untracked file named `how --stat --oneline HEAD` were also reported. Their current presence/content is unverified. Do not delete or overwrite them without inspection.

## Changes Made
- Added a camera-mode state dictionary and mouse callback in `src/demo_recorder.py`. Clicking the top preview controls selects `rgb`, `thermal`, or `both`.
- Added `_draw_camera_selector()` to render the controls.
- Added `_thermal_preview()` to scale the MLX90640 24x32 raw temperature array into a display-only heat map, with min/max Celsius labels and an explicit limitation label.
- Added `_update_thermal_input()` to initialize the MLX90640 only after a thermal view is selected and poll it at 0.5-second intervals. Missing dependencies/sensor errors are shown in the thermal panel; RGB analysis continues.
- Added thermal-source cleanup on normal demo shutdown.
- Kept the existing RGB analysis path and RGB-only recording output. The thermal view is currently a preview, not a validated fused inference input.
- Updated README and dual-camera architecture documentation.
- Updated the GitHub Actions compile command to include `src/demo_recorder.py`.
- No dependency installation, local Windows file edits, hardware test, or verified test run was performed in this session.

## Dead Ends — Do Not Retry
- Treating an MLX90640 32x24 array as a high-resolution face camera is invalid. It cannot provide facial landmarks, eye contours, yawning geometry, or head pose. Use it only for coarse thermal patterns / possible person-presence research.
- Do not claim thermal presence classification from raw temperature min/max. Raw temperatures are not a trained classifier.
- Do not blindly restore `requirements.backup.txt` as `requirements.txt`. The reported backup contains a large environment-style package list and conflicting OpenCV pins; it is not established as the canonical project dependency file.
- Do not expect `.gitignore` to remove already tracked `.venv` files. The local Git index reportedly contains 22,685 tracked environment files.
- Do not run `git reset --hard`, `git clean`, `git checkout --`, or broad destructive cleanup to fix the local environment. The checkout has user-local changes and tracked virtual-environment files.
- Do not assume the prior suggested `git stash push -u` or branch-switch commands were executed. There is no user-provided confirmation or terminal output.
- Do not report tests or GitHub Actions as passing without fetching an actual successful run. No run was returned for the latest commit when checked.

## Key Decisions & Assumptions
- The integration work is isolated on `feature/dual-camera-fusion`; do not merge it into `main` or the frozen normal-camera baseline without review and validation.
- RGB remains the primary detailed driver-monitoring sensor. Thermal acquisition is optional and must fail independently.
- Thermal initialization is lazy in the demo UI so RGB-only use does not require Raspberry Pi thermal packages or attached hardware.
- The MLX90640 driver uses Adafruit CircuitPython APIs and I2C address 0x33 by default; actual breakout pinout, power/logic voltage, bus compatibility, and address must be checked against the purchased board.
- The DMS preview uses OpenCV mouse callbacks. Verify controls are clickable in the actual fullscreen/window mode and that the control overlay does not obscure important HUD information.
- Recording currently writes the RGB DMS frame, not the thermal panel or a synchronized dual-camera recording. Confirm desired recording behavior with the user before changing it.
- Thermal preview is polled synchronously in the main demo loop. If sensor reads block too long, this can reduce RGB display responsiveness; measure on hardware before deciding whether a worker/thread is needed.
- The code's UI mode is separate from `src/main.py`'s optional `DualCameraMonitor` path. Decide which entry point is the intended primary demo before consolidating them.

## Next Steps
1. In the existing Windows checkout, run these non-destructive checks first:
   ```powershell
   git status --short --untracked-files=normal
   git branch --show-current
   git log -1 --oneline
   git remote -v
   ```
   Review the output before switching branches or stashing. Preserve all local changes.
2. Fetch and verify the remote integration branch:
   ```powershell
   git fetch origin
   git log -1 --oneline origin/feature/dual-camera-fusion
   ```
3. If the working tree is clean or all local changes have been safely backed up, create a separate worktree rather than disturbing the current checkout:
   ```powershell
   git worktree add ..\occupant-dms-autoliv-dual-camera origin/feature/dual-camera-fusion
   code ..\occupant-dms-autoliv-dual-camera
   ```
   Check that the target folder does not already exist first.
4. In the integration worktree, inspect the diff and compile the changed Python files:
   ```powershell
   git diff origin/feature/dual-camera-fusion~4..HEAD -- src/demo_recorder.py README.md docs/dual_camera_architecture.md .github/workflows/dual-camera-fusion-tests.yml
   python -m py_compile src/demo_recorder.py src/main.py src/fusion/dual_camera_monitor.py src/thermal/mlx90640_source.py
   ```
   Adjust the diff range if the branch history changes.
5. Run the focused tests in an environment with NumPy and OpenCV installed:
   ```powershell
   python -m unittest discover -s tests -p "test_dual_camera_monitor.py" -v
   ```
   Then run the repository's full test suite if dependencies are available:
   ```powershell
   python -m unittest discover -s tests -v
   ```
6. Inspect GitHub Actions for the latest branch commit and read job logs. Record actual pass/fail results; do not infer success from workflow file presence.
7. With RGB hardware only, test the normal RGB preview and confirm no import/runtime regression. Select THERMAL and BOTH to confirm a clear unavailable status while RGB monitoring continues. Do not require sensor packages on Windows just to use RGB.
8. When the MLX90640 arrives, verify its exact model/breakout, pinout, logic voltage, I2C wiring, and address. On the target Raspberry Pi, install `requirements-mlx90640.txt`, verify I2C detection, then test raw sensor reads and the three UI modes. Keep thermal disabled in `config/drowsiness.toml` unless using the separate `src/demo_recorder.py` selector and the sensor is confirmed working.
9. Measure thermal read latency and its effect on RGB frame rate. If blocking reads cause stalls, move acquisition to a bounded background worker with stale-frame/error reporting and tests.
10. Only after tests and hardware checks, decide whether to integrate the trained MLX90640 person-presence model. Keep it separate from RGB eye/yawn/drowsiness logic until independent validation supports an explicit fusion rule.

## Open Questions
- Has the user already switched the local checkout to `feature/dual-camera-fusion`, or is it still on `feature/thermal-camera`?
- Did the user run any stash or branch-switch commands after the previous instruction? No confirmation is available.
- Is the target hardware definitely the MLX90640 55-degree breakout, and which exact board/vendor and Raspberry Pi model will be used?
- Should the final demo record only the RGB DMS output, or should it also record the thermal panel / synchronized two-camera output?
- Is `src/demo_recorder.py` the intended primary application, or should the camera selector also be integrated into `src/main.py`?
- Should THERMAL mode replace the RGB view (current behavior) or should RGB analysis remain visible in a smaller pane even in THERMAL mode (current code continues RGB analysis but hides its preview)?

## Environment Notes
- Repository: `adishetty112/occupant-dms-autoliv.` (the trailing period is part of the repository name).
- Integration branch: `feature/dual-camera-fusion`; latest known commit `dd63bc2d04aed82c0d2cf3989ea7771cc165347e`.
- Windows local checkout last known path: `C:\Users\ADISH SHETTY\Downloads\occupant-dms-autoliv-main-extracted (2)\occupant-dms-autoliv-main`.
- Local Python environment previously shown as `(dms311)`; project targets Python 3.11.
- Previous local Git status showed `feature/thermal-camera` ahead of `origin/feature/thermal-camera` by one commit, with many tracked `.venv` modifications/deletions, modified `.gitignore` and `requirements.txt`, and untracked `requirements.backup.txt` plus `how --stat --oneline HEAD`. Current status is unknown.
- Thermal hardware dependencies belong in `requirements-mlx90640.txt`; do not install Pi-specific dependencies on Windows unless intentionally testing that environment.
- No MT5/trading software is relevant to this repository.
