"""Experimental webcam eye-closure prototype from the RGB-adapted landmark model.

This uses six predicted landmarks per eye to calculate EAR. Press C to
recalibrate while looking forward with both eyes open. The output is an
experimental indicator only, not a validated driver-monitoring/safety system.

Run:
    python tools/run_webcam_rgb_ear_monitor.py --camera 1
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from driver.temporal_conditions import (
    EyeStateDebouncer,
    RollingClosedEyeRatio,
    SustainedConditionTimer,
    SustainedEyeClosureTimer,
)
from run_thermal_landmarks_pt import (
    ThermalLandmarkNet,
    preprocess,
    decode,
)

DEFAULT_CHECKPOINT = ROOT / "models" / "webcam_rgb_landmarks_resnet18.pt"


def eye_aspect_ratio(points: np.ndarray) -> float | None:
    """EAR for six points ordered outer, upper1, upper2, inner, lower2, lower1."""
    pts = np.asarray(points, dtype=np.float32)
    if pts.shape != (6, 2) or not np.isfinite(pts).all():
        return None
    horizontal = float(np.linalg.norm(pts[0] - pts[3]))
    if horizontal < 2.0:
        return None
    vertical_a = float(np.linalg.norm(pts[1] - pts[5]))
    vertical_b = float(np.linalg.norm(pts[2] - pts[4]))
    value = (vertical_a + vertical_b) / (2.0 * horizontal)
    if not np.isfinite(value) or value < 0.02 or value > 0.8:
        return None
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--camera", type=int,
        default=int(os.environ.get("DMS_WEBCAM_INDEX", "1")),
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--calibration-seconds", type=float, default=4.0)
    parser.add_argument("--sleep-seconds", type=float, default=3.0)
    parser.add_argument("--perclos-window", type=float, default=10.0)
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        raise SystemExit(f"Webcam checkpoint not found: {args.checkpoint}")
    if args.calibration_seconds < 1.0 or args.sleep_seconds <= 0:
        raise SystemExit("Calibration must be >=1 second and sleep threshold positive.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise SystemExit("Invalid webcam checkpoint: model_state_dict missing.")

    model = ThermalLandmarkNet().to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    backend = cv2.CAP_DSHOW if os.name == "nt" else 0
    camera = cv2.VideoCapture(args.camera, backend)
    if not camera.isOpened():
        camera.release()
        raise SystemExit(f"Cannot open webcam index {args.camera}.")

    baseline_samples = {"left": [], "right": []}
    baseline = None
    calibration_started = time.monotonic()
    calibration_deadline = calibration_started + args.calibration_seconds
    recalibration_needed = False

    eye_filter = EyeStateDebouncer(
        closed_confirm_frames=2,
        open_confirm_frames=2,
        uncertain_hold_seconds=0.20,
    )
    sleep_timer = SustainedEyeClosureTimer(
        required_seconds=args.sleep_seconds,
        maximum_observation_gap_seconds=0.75,
    )
    perclos = RollingClosedEyeRatio(
        window_seconds=args.perclos_window,
        minimum_coverage_seconds=min(6.0, args.perclos_window),
        maximum_sample_gap_seconds=1.0,
    )
    perclos_timer = SustainedConditionTimer(required_seconds=0.5)

    previous = time.perf_counter()
    fps = 0.0
    state = "calibrating"
    closed_seconds = 0.0
    banner = "CALIBRATING - KEEP EYES OPEN"
    banner_color = (0, 200, 255)

    print("Loaded webcam-adapted checkpoint:", args.checkpoint)
    print("CALIBRATION: look forward and keep BOTH eyes comfortably open.")
    print("Press C to recalibrate | Q to quit.")
    print("Experimental eye-closure prototype only; not safety validated.")

    try:
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                print("Webcam frame read failed.")
                break

            if frame.ndim == 3 and frame.shape[2] == 3:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            elif frame.ndim == 2:
                gray = frame
            else:
                raise RuntimeError(f"Unsupported webcam frame shape: {frame.shape}")

            tensor = preprocess(
                gray, value_min=0.0, value_max=255.0, device=device
            )
            with torch.inference_mode():
                raw = model(tensor).squeeze(0).detach().cpu().numpy()

            box, points = decode(raw, gray.shape[1], gray.shape[0])
            left_ear = eye_aspect_ratio(points[36:42])
            right_ear = eye_aspect_ratio(points[42:48])
            now = time.monotonic()

            if baseline is None:
                if left_ear is not None and right_ear is not None:
                    baseline_samples["left"].append(left_ear)
                    baseline_samples["right"].append(right_ear)

                if (
                    now >= calibration_deadline
                    and len(baseline_samples["left"]) >= 20
                    and len(baseline_samples["right"]) >= 20
                ):
                    baseline = {
                        "left": float(np.median(baseline_samples["left"])),
                        "right": float(np.median(baseline_samples["right"])),
                    }
                    # Reject implausible landmark calibration rather than
                    # creating a nearly-zero threshold and false state.
                    if not (0.08 <= baseline["left"] <= 0.65 and
                            0.08 <= baseline["right"] <= 0.65):
                        baseline = None
                        baseline_samples = {"left": [], "right": []}
                        calibration_deadline = now + args.calibration_seconds
                    else:
                        state = "uncertain"
                        banner = "CALIBRATION COMPLETE - MONITORING"
                        banner_color = (0, 200, 255)
                        print(
                            "EAR calibration complete:",
                            f"left={baseline['left']:.3f},",
                            f"right={baseline['right']:.3f}",
                        )
                elif now >= calibration_deadline:
                    # Continue sampling instead of calibrating from too few frames.
                    calibration_deadline = now + 1.0
            else:
                raw_eye_state = "uncertain"
                if left_ear is not None and right_ear is not None:
                    left_closed = left_ear <= baseline["left"] * 0.68
                    right_closed = right_ear <= baseline["right"] * 0.68
                    left_open = left_ear >= baseline["left"] * 0.82
                    right_open = right_ear >= baseline["right"] * 0.82

                    if left_closed and right_closed:
                        raw_eye_state = "closed"
                    elif left_open and right_open:
                        raw_eye_state = "open"

                state = eye_filter.update(raw_eye_state, now=now)
                perclos.update(state, now=now)
                closed_seconds = sleep_timer.update(state == "closed", now=now)
                ratio = perclos.value(now=now)
                high_ratio = ratio is not None and ratio >= 0.25
                perclos_duration = perclos_timer.update(high_ratio, now=now)
                sleeping_like = sleep_timer.triggered(now=now)
                drowsy_like = perclos_timer.triggered(now=now)

                if sleeping_like:
                    banner = "SUSTAINED EYE CLOSURE - EXPERIMENTAL"
                    banner_color = (0, 0, 255)
                elif drowsy_like:
                    banner = "HIGH CLOSED-EYE RATIO - EXPERIMENTAL"
                    banner_color = (0, 165, 255)
                elif state == "closed":
                    banner = "EYES CLOSED - EXPERIMENTAL"
                    banner_color = (0, 165, 255)
                elif state == "open":
                    banner = "EYES OPEN - EXPERIMENTAL"
                    banner_color = (0, 180, 0)
                else:
                    banner = "EYE STATE UNCERTAIN"
                    banner_color = (180, 180, 180)

            now_perf = time.perf_counter()
            instant_fps = 1.0 / max(now_perf - previous, 1e-6)
            fps = instant_fps if fps == 0 else 0.85 * fps + 0.15 * instant_fps
            previous = now_perf

            output = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            x1, y1, x2, y2 = box
            cv2.rectangle(output, (x1, y1), (x2, y2), (0, 220, 255), 2)
            for start, end, color in (
                (36, 42, (0, 255, 0)),
                (42, 48, (255, 0, 255)),
            ):
                for px, py in points[start:end]:
                    cv2.circle(output, (int(px), int(py)), 3, color, -1, cv2.LINE_AA)

            cv2.rectangle(output, (0, 0), (output.shape[1], 118), (15, 15, 15), -1)
            if baseline is None:
                progress = min(
                    len(baseline_samples["left"]),
                    len(baseline_samples["right"]),
                )
                cv2.putText(
                    output,
                    f"CALIBRATING - KEEP EYES OPEN ({progress} samples)",
                    (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.54,
                    (0, 200, 255), 2, cv2.LINE_AA,
                )
                cv2.putText(
                    output, "Look straight at camera | press C to restart",
                    (8, 51), cv2.FONT_HERSHEY_SIMPLEX, 0.44,
                    (255, 255, 255), 1, cv2.LINE_AA,
                )
                cv2.putText(
                    output, "WEBCAM RGB PROTOTYPE - NOT THERMAL / NOT SAFETY VALIDATED",
                    (8, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.40,
                    (0, 180, 255), 1, cv2.LINE_AA,
                )
            else:
                cv2.putText(
                    output, banner,
                    (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                    banner_color, 2, cv2.LINE_AA,
                )
                cv2.putText(
                    output,
                    f"EAR L:{left_ear if left_ear is not None else -1:.3f} "
                    f"R:{right_ear if right_ear is not None else -1:.3f} "
                    f"State:{state} Closed:{closed_seconds:.1f}s FPS:{fps:.1f}",
                    (8, 51), cv2.FONT_HERSHEY_SIMPLEX, 0.43,
                    (255, 255, 255), 1, cv2.LINE_AA,
                )
                ratio = perclos.value(now=now)
                ratio_text = "warming up" if ratio is None else f"{ratio * 100:.1f}%"
                cv2.putText(
                    output, f"PERCLOS-like closed ratio: {ratio_text} | press C to recalibrate",
                    (8, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.40,
                    (255, 255, 255), 1, cv2.LINE_AA,
                )
                cv2.putText(
                    output, "WEBCAM RGB PROTOTYPE - NOT THERMAL / NOT SAFETY VALIDATED",
                    (8, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (0, 180, 255), 1, cv2.LINE_AA,
                )
            cv2.imshow("Experimental Webcam Eye Monitor", output)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                baseline = None
                baseline_samples = {"left": [], "right": []}
                calibration_deadline = time.monotonic() + args.calibration_seconds
                eye_filter.reset()
                sleep_timer.reset()
                perclos.reset()
                perclos_timer.reset()
                state = "calibrating"
                closed_seconds = 0.0
                print("Recalibration started. Keep both eyes comfortably open.")
    finally:
        camera.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
