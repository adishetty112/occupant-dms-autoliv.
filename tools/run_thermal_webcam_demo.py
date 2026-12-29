"""Pseudo-thermal webcam demo using the separately adapted RGB landmark model.

This runs on an ordinary webcam or Camo virtual camera. It converts RGB input
to grayscale for inference and uses an inferno palette for display only.
It is NOT real thermal data and does not estimate temperature.

Default camera index is 1 because that was the working laptop-webcam index in
the documented setup. Override with --camera 0 for Camo when its feed is live.

Run:
    python tools/run_thermal_webcam_demo.py
    python tools/run_thermal_webcam_demo.py --camera 0
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from run_thermal_landmarks_pt import (
    ThermalLandmarkNet,
    preprocess,
    decode,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "models" / "webcam_rgb_landmarks_resnet18.pt"


def open_camera(index: int):
    """Try Windows capture backends and return the first live, nonblank feed."""
    if os.name == "nt":
        backends = [
            ("DSHOW", cv2.CAP_DSHOW),
            ("MSMF", cv2.CAP_MSMF),
        ]
    else:
        backends = [("AUTO", cv2.CAP_ANY)]

    errors = []
    for name, backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            errors.append(f"{name}: could not open")
            cap.release()
            continue

        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        # Read a few frames because virtual cameras can need time to start.
        usable = None
        for _ in range(30):
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                time.sleep(0.03)
                continue
            if float(np.mean(frame)) < 1.0 and float(np.std(frame)) < 1.0:
                time.sleep(0.03)
                continue
            usable = frame
            break

        if usable is not None:
            print(
                f"Camera {index} opened with {name}: "
                f"{usable.shape[1]}x{usable.shape[0]}, "
                f"mean={float(np.mean(usable)):.1f}, "
                f"std={float(np.std(usable)):.1f}"
            )
            return cap, usable, name

        errors.append(f"{name}: opened but returned blank frames")
        cap.release()

    raise RuntimeError(
        f"No live image from camera index {index}. "
        + "; ".join(errors)
        + ". Try --camera 1 (laptop camera) or --camera 0 (Camo), "
          "and confirm Camo Studio preview is live."
    )


def make_pseudo_thermal_display(gray: np.ndarray) -> np.ndarray:
    """Apply a palette for presentation only; inference still uses grayscale."""
    return cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--camera", type=int,
        default=int(os.environ.get("DMS_WEBCAM_INDEX", "1")),
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        raise SystemExit(
            f"Webcam-adapted checkpoint not found: {args.checkpoint}\n"
            "Train it with: python tools/train_webcam_rgb_adaptation.py --epochs 15"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Inference device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    checkpoint = torch.load(
        args.checkpoint, map_location="cpu", weights_only=False
    )
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise SystemExit("Invalid checkpoint: model_state_dict is missing.")

    model = ThermalLandmarkNet().to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    try:
        camera, first_frame, backend = open_camera(args.camera)
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc

    print("Loaded webcam-adapted checkpoint:", args.checkpoint)
    print("Display: INFERNO pseudo-thermal palette (visual effect only)")
    print("Press Q to quit.")

    pending = first_frame
    previous = time.perf_counter()
    fps = 0.0
    blank_count = 0

    try:
        while True:
            if pending is not None:
                frame = pending
                pending = None
                ok = True
            else:
                ok, frame = camera.read()

            if not ok or frame is None:
                print("Camera stopped delivering frames.")
                break

            if frame.ndim == 3 and frame.shape[2] == 3:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            elif frame.ndim == 2:
                gray = frame
            else:
                raise RuntimeError(f"Unsupported camera frame shape: {frame.shape}")

            # Do not run model inference on a camera placeholder / blank frame.
            if float(np.mean(gray)) < 1.0 and float(np.std(gray)) < 1.0:
                blank_count += 1
                if blank_count >= 10:
                    print(
                        "Camera is returning blank frames. Check Camo Studio "
                        "or switch the camera index."
                    )
                    break
                continue
            blank_count = 0

            tensor = preprocess(
                gray,
                value_min=0.0,
                value_max=255.0,
                device=device,
            )
            with torch.inference_mode():
                raw = model(tensor).squeeze(0).detach().cpu().numpy()

            box, points = decode(raw, gray.shape[1], gray.shape[0])
            output = make_pseudo_thermal_display(gray)

            x1, y1, x2, y2 = box
            cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 255), 2)
            groups = [
                (0, 17, (255, 180, 0)),
                (17, 27, (255, 0, 255)),
                (27, 36, (0, 255, 255)),
                (36, 48, (0, 255, 0)),
                (48, 54, (255, 255, 255)),
            ]
            for start, end, color in groups:
                for px, py in points[start:end]:
                    cv2.circle(
                        output, (int(px), int(py)), 2, color, -1, cv2.LINE_AA
                    )

            now = time.perf_counter()
            instant_fps = 1.0 / max(now - previous, 1e-6)
            fps = instant_fps if fps == 0.0 else 0.85 * fps + 0.15 * instant_fps
            previous = now

            cv2.rectangle(
                output, (0, 0), (output.shape[1], 88), (15, 15, 15), -1
            )
            cv2.putText(
                output, "PSEUDO-THERMAL WEBCAM DEMO",
                (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                (0, 220, 255), 2, cv2.LINE_AA,
            )
            cv2.putText(
                output, "RGB WEBCAM INPUT - NOT REAL THERMAL / NO TEMPERATURE DATA",
                (8, 51), cv2.FONT_HERSHEY_SIMPLEX, 0.40,
                (255, 255, 255), 1, cv2.LINE_AA,
            )
            cv2.putText(
                output, f"Camera {args.camera} | {backend} | {fps:.1f} FPS | Q: quit",
                (8, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.40,
                (255, 255, 255), 1, cv2.LINE_AA,
            )
            cv2.imshow("Thermal Camera Demo - Webcam Simulation", output)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
