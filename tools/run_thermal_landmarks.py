"""Live thermal-camera 54-point landmark demo using the trained SF-TL54 model.

This is a face-landmark inference demo, NOT a validated drowsiness/alert system.
The training set has no eye-open/closed or temporal drowsiness labels.
Three/four-channel UVC feeds are preview-only until a raw thermal channel is
provided by the camera or vendor SDK.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "thermal_landmarks_resnet18_aug_best.onnx"

IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


def make_input(
    gray: np.ndarray,
    *,
    width: int = 256,
    height: int = 192,
    value_min: float = 0.0,
    value_max: float = 255.0,
) -> np.ndarray:
    """Match the training script exactly: resize, replicate, ImageNet normalize."""
    pixels = np.asarray(gray)
    if pixels.ndim != 2:
        raise ValueError(f"Expected a single-channel frame, got {pixels.shape}")
    if not np.isfinite(pixels).all():
        raise ValueError("Camera frame contains NaN or infinite values")
    if not np.isfinite(value_min) or not np.isfinite(value_max) or value_max <= value_min:
        raise ValueError("Input normalization needs finite max > min")

    scaled = np.clip(pixels.astype(np.float32), value_min, value_max)
    scaled = (scaled - value_min) / (value_max - value_min)
    resized = cv2.resize(scaled, (width, height), interpolation=cv2.INTER_AREA)
    three = np.repeat(resized[None, :, :], 3, axis=0)
    normalized = (three - IMAGENET_MEAN[:, None, None]) / IMAGENET_STD[:, None, None]
    return np.ascontiguousarray(normalized[None, ...], dtype=np.float32)


def decode_output(raw: np.ndarray, frame_width: int, frame_height: int):
    values = np.asarray(raw, dtype=np.float32).reshape(-1)
    if values.size != 112 or not np.isfinite(values).all():
        raise ValueError(f"Expected 112 finite model outputs, got {values.shape}")
    if np.any(values < -0.01) or np.any(values > 1.01):
        raise ValueError("Model outputs are outside the trained normalized 0..1 range")

    cx, cy, box_w, box_h = np.clip(values[:4], 0.0, 1.0)
    x1 = int(np.clip((cx - box_w / 2) * frame_width, 0, frame_width - 1))
    y1 = int(np.clip((cy - box_h / 2) * frame_height, 0, frame_height - 1))
    x2 = int(np.clip((cx + box_w / 2) * frame_width, 0, frame_width - 1))
    y2 = int(np.clip((cy + box_h / 2) * frame_height, 0, frame_height - 1))

    points = np.clip(values[4:].reshape(54, 2), 0.0, 1.0)
    points_px = np.column_stack(
        [points[:, 0] * frame_width, points[:, 1] * frame_height]
    ).astype(np.int32)
    return (x1, y1, x2, y2), points_px


def draw_predictions(frame: np.ndarray, box, points: np.ndarray) -> np.ndarray:
    canvas = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    x1, y1, x2, y2 = box
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 255), 2)

    # Color groups follow the SF-TL54 annotation order.
    groups = [
        (0, 17, (255, 180, 0)),    # chin
        (17, 27, (255, 0, 255)),   # eyebrows
        (27, 36, (0, 255, 255)),   # nose
        (36, 48, (0, 255, 0)),     # eyes
        (48, 54, (255, 80, 80)),   # lips
    ]
    for start, end, color in groups:
        for x, y in points[start:end]:
            cv2.circle(canvas, (int(x), int(y)), 2, color, -1, cv2.LINE_AA)

    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 56), (20, 20, 20), -1)
    cv2.putText(
        canvas, "THERMAL LANDMARK MODEL - INFERENCE ACTIVE",
        (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (80, 255, 80), 1, cv2.LINE_AA,
    )
    cv2.putText(
        canvas, "LANDMARKS ONLY - DROWSINESS ALERTS NOT ENABLED",
        (8, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 200, 255), 1, cv2.LINE_AA,
    )
    return canvas


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=int(os.environ.get("DMS_THERMAL_CAMERA_INDEX", "0")))
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--input-min", type=float, default=float(os.environ.get("DMS_THERMAL_INPUT_MIN", "0")))
    parser.add_argument("--input-max", type=float, default=float(os.environ.get("DMS_THERMAL_INPUT_MAX", "255")))
    args = parser.parse_args()

    if not args.model.is_file():
        raise SystemExit(
            f"ONNX model missing: {args.model}\n"
            "Run: python tools/export_sftl_landmarks_onnx.py"
        )
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise SystemExit(
            "onnxruntime missing. Run: python -m pip install onnxruntime"
        ) from exc

    available = ort.get_available_providers()
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if "CUDAExecutionProvider" in available
        else ["CPUExecutionProvider"]
    )
    session = ort.InferenceSession(str(args.model), providers=providers)
    model_input = session.get_inputs()[0]
    output = session.get_outputs()[0]
    shape = model_input.shape
    if len(shape) != 4 or shape[1] != 3:
        raise SystemExit(f"Expected ONNX input [N,3,H,W], got {shape}")
    height = int(shape[2]) if isinstance(shape[2], int) else 192
    width = int(shape[3]) if isinstance(shape[3], int) else 256
    if (width, height) != (256, 192):
        raise SystemExit(f"Expected trained input 256x192, got {width}x{height}")

    camera = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        camera.release()
        raise SystemExit(f"Could not open camera index {args.camera}")

    print("Thermal landmark model loaded:", args.model)
    print("ONNX providers:", session.get_providers())
    print(f"Camera index: {args.camera}")
    print("Press Q to quit.")
    preview_only_logged = False

    try:
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                print("Camera frame read failed.")
                break

            if frame.ndim == 3:
                preview = frame.copy()
                cv2.putText(
                    preview, "PREVIEW ONLY - 3-CHANNEL UVC INPUT",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 255), 2,
                )
                cv2.putText(
                    preview, "Raw single-channel thermal feed required for model inference",
                    (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1,
                )
                if not preview_only_logged:
                    print(
                        "Camera is returning a color image. Displaying preview only; "
                        "not converting false-color/RGB pixels into fake thermal input."
                    )
                    preview_only_logged = True
                cv2.imshow("Thermal Landmark Model", preview)
            elif frame.ndim == 2:
                tensor = make_input(
                    frame,
                    width=width,
                    height=height,
                    value_min=args.input_min,
                    value_max=args.input_max,
                )
                raw = session.run([output.name], {model_input.name: tensor})[0]
                box, points = decode_output(raw, frame.shape[1], frame.shape[0])
                cv2.imshow(
                    "Thermal Landmark Model",
                    draw_predictions(frame, box, points),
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
