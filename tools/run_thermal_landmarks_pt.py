"""Direct PyTorch live inference for the trained SF-TL54 thermal landmark model.

No ONNX export is required. Uses CUDA when available.
This predicts a face box and 54 facial landmarks only. It does NOT predict
eye-open/closed state, drowsiness, sleep, sunglasses, or head pose.

Run:
    python tools/run_thermal_landmarks_pt.py
    python tools/run_thermal_landmarks_pt.py --camera 1
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "models" / "thermal_landmarks_resnet18_aug_best.pt"
MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


class ThermalLandmarkNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = resnet18(weights=None)
        self.backbone.fc = nn.Linear(512, 112)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.backbone(x))


def preprocess(
    gray: np.ndarray,
    *,
    value_min: float,
    value_max: float,
    device: torch.device,
) -> torch.Tensor:
    image = np.asarray(gray)
    if image.ndim != 2:
        raise ValueError(f"Expected a 2-D monochrome frame, got {image.shape}")
    if image.size == 0 or not np.isfinite(image).all():
        raise ValueError("Camera frame is empty or contains non-finite pixels")
    if not np.isfinite(value_min) or not np.isfinite(value_max) or value_max <= value_min:
        raise ValueError("Require finite normalization bounds with max > min")

    scaled = np.clip(image.astype(np.float32), value_min, value_max)
    scaled = (scaled - value_min) / (value_max - value_min)
    resized = cv2.resize(scaled, (256, 192), interpolation=cv2.INTER_AREA)
    three = np.repeat(resized[None, :, :], 3, axis=0)
    normalized = (three - MEAN) / STD
    array = np.ascontiguousarray(normalized[None, ...], dtype=np.float32)
    return torch.from_numpy(array).to(device, non_blocking=True)


def decode(prediction: np.ndarray, width: int, height: int):
    values = np.asarray(prediction, dtype=np.float32).reshape(-1)
    if values.size != 112 or not np.isfinite(values).all():
        raise RuntimeError(f"Expected 112 finite outputs, received {values.shape}")

    cx, cy, bw, bh = np.clip(values[:4], 0.0, 1.0)
    x1 = int(np.clip((cx - bw / 2) * width, 0, width - 1))
    y1 = int(np.clip((cy - bh / 2) * height, 0, height - 1))
    x2 = int(np.clip((cx + bw / 2) * width, 0, width - 1))
    y2 = int(np.clip((cy + bh / 2) * height, 0, height - 1))
    pts = np.clip(values[4:].reshape(54, 2), 0.0, 1.0)
    pts_px = np.column_stack((pts[:, 0] * width, pts[:, 1] * height)).astype(np.int32)
    return (x1, y1, x2, y2), pts_px


def draw(gray: np.ndarray, box, points: np.ndarray, fps: float) -> np.ndarray:
    canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    x1, y1, x2, y2 = box
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 255), 2)
    groups = [
        (0, 17, (255, 180, 0)),
        (17, 27, (255, 0, 255)),
        (27, 36, (0, 255, 255)),
        (36, 48, (0, 255, 0)),
        (48, 54, (255, 80, 80)),
    ]
    for start, end, color in groups:
        for x, y in points[start:end]:
            cv2.circle(canvas, (int(x), int(y)), 2, color, -1, cv2.LINE_AA)

    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 57), (18, 18, 18), -1)
    cv2.putText(canvas, f"THERMAL LANDMARKS | {fps:.1f} FPS",
                (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 255, 80), 1, cv2.LINE_AA)
    cv2.putText(canvas, "54 landmarks + face box | NO DROWSINESS CLASSIFIER",
                (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 200, 255), 1, cv2.LINE_AA)
    return canvas


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=int(os.environ.get("DMS_THERMAL_CAMERA_INDEX", "0")))
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--input-min", type=float, default=float(os.environ.get("DMS_THERMAL_INPUT_MIN", "0")))
    parser.add_argument("--input-max", type=float, default=float(os.environ.get("DMS_THERMAL_INPUT_MAX", "255")))
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        raise SystemExit(
            f"Checkpoint not found: {args.checkpoint}\n"
            "Place thermal_landmarks_resnet18_aug_best.pt inside the repository models folder."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise SystemExit("Checkpoint format is invalid: model_state_dict is missing.")
    model = ThermalLandmarkNet().to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    if int(checkpoint.get("output_count", 112)) != 112:
        raise SystemExit("Checkpoint is not the expected 112-output SF-TL54 model.")

    backend = cv2.CAP_DSHOW if os.name == "nt" else 0
    camera = cv2.VideoCapture(args.camera, backend)
    if not camera.isOpened():
        camera.release()
        raise SystemExit(f"Cannot open camera index {args.camera}.")

    print("Loaded checkpoint:", args.checkpoint)
    print(f"Camera index: {args.camera}")
    print("Press Q to quit.")
    last_time = time.perf_counter()
    fps = 0.0
    color_message_printed = False

    try:
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                print("Camera frame read failed.")
                break

            # Accept grayscale replicated into three identical UVC channels.
            # Do not turn a false-color palette/RGB feed into fake thermal data.
            if frame.ndim == 3 and frame.shape[2] == 3:
                if np.array_equal(frame[:, :, 0], frame[:, :, 1]) and np.array_equal(
                    frame[:, :, 1], frame[:, :, 2]
                ):
                    frame = frame[:, :, 0]
                else:
                    preview = frame.copy()
                    cv2.putText(preview, "PREVIEW ONLY - COLOR UVC FRAME",
                                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
                    cv2.putText(preview, "Select raw monochrome thermal output / vendor SDK",
                                (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
                    cv2.imshow("Thermal Landmark Model", preview)
                    if not color_message_printed:
                        print(
                            "Camera supplied a non-grayscale color image. This is display-only; "
                            "the model was not run on converted pseudo-color pixels."
                        )
                        color_message_printed = True
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                    continue

            if frame.ndim == 2:
                tensor = preprocess(
                    frame,
                    value_min=args.input_min,
                    value_max=args.input_max,
                    device=device,
                )
                with torch.inference_mode():
                    output = model(tensor).squeeze(0).detach().cpu().numpy()
                box, points = decode(output, frame.shape[1], frame.shape[0])

                now = time.perf_counter()
                instant_fps = 1.0 / max(now - last_time, 1e-6)
                fps = instant_fps if fps == 0 else (0.85 * fps + 0.15 * instant_fps)
                last_time = now
                cv2.imshow(
                    "Thermal Landmark Model",
                    draw(frame, box, points, fps),
                )
            else:
                raise RuntimeError(f"Unsupported camera frame shape: {frame.shape}")

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
