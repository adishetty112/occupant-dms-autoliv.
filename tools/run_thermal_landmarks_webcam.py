"""Webcam smoke test for the SF-TL54 thermal landmark checkpoint.

This converts an ordinary RGB webcam image to grayscale only to verify the
inference pipeline. It is NOT thermal imagery and cannot validate thermal
accuracy, eye closure, drowsiness, or deployment performance.

Run:
    python tools/run_thermal_landmarks_webcam.py
    python tools/run_thermal_landmarks_webcam.py --camera 1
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
    DEFAULT_CHECKPOINT,
    ROOT,
    ThermalLandmarkNet,
    preprocess,
    decode,
    draw,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--camera", type=int,
        default=int(os.environ.get("DMS_WEBCAM_INDEX", "0")),
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise SystemExit("Invalid checkpoint: model_state_dict is missing.")

    model = ThermalLandmarkNet().to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    backend = cv2.CAP_DSHOW if os.name == "nt" else 0
    camera = cv2.VideoCapture(args.camera, backend)
    if not camera.isOpened():
        camera.release()
        raise SystemExit(
            f"Cannot open webcam index {args.camera}. Try --camera 1."
        )

    print("Loaded:", args.checkpoint)
    print("WEBCAM SIMULATION ONLY — this is not thermal-camera validation.")
    print("Press Q to quit.")

    previous = time.perf_counter()
    fps = 0.0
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
                gray,
                value_min=0.0,
                value_max=255.0,
                device=device,
            )
            with torch.inference_mode():
                raw = model(tensor).squeeze(0).detach().cpu().numpy()

            box, points = decode(raw, gray.shape[1], gray.shape[0])
            now = time.perf_counter()
            instant_fps = 1.0 / max(now - previous, 1e-6)
            fps = instant_fps if fps == 0.0 else 0.85 * fps + 0.15 * instant_fps
            previous = now

            output = draw(gray, box, points, fps)
            cv2.rectangle(output, (0, 0), (output.shape[1], 82), (20, 20, 20), -1)
            cv2.putText(
                output, "WEBCAM SIMULATION - NOT THERMAL DATA",
                (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 180, 255), 2,
                cv2.LINE_AA,
            )
            cv2.putText(
                output, "Landmark smoke test only - no drowsiness alerts",
                (8, 51), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1,
                cv2.LINE_AA,
            )
            cv2.imshow("Thermal Model - Webcam Simulation", output)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
