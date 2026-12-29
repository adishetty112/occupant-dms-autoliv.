"""Run the trained MLX90640 person-presence model on the real sensor."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from mlx90640_presence_model import MLX90640PresenceNet
from thermal.mlx90640_source import MLX90640Source


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
CHECKPOINT = ROOT / "models" / "mlx90640_presence_v1.pt"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--refresh-hz", type=int, default=2)
    parser.add_argument("--i2c-frequency", type=int, default=400000)
    parser.add_argument("--present-threshold", type=float, default=0.70)
    parser.add_argument("--absent-threshold", type=float, default=0.30)
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        raise SystemExit(
            f"Model not found: {args.checkpoint}. Capture MLX90640 data and train first."
        )
    if not 0.5 < args.present_threshold < 1.0:
        raise SystemExit("present-threshold must be between 0.5 and 1.")
    if not 0.0 < args.absent_threshold < 0.5:
        raise SystemExit("absent-threshold must be between 0 and 0.5.")

    device = torch.device("cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = MLX90640PresenceNet().to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    mean = float(checkpoint["mean_c"])
    std = float(checkpoint["std_c"])
    if not np.isfinite(mean) or not np.isfinite(std) or std <= 0:
        raise SystemExit("Invalid temperature normalization in model checkpoint.")

    source = MLX90640Source(
        refresh_hz=args.refresh_hz,
        i2c_frequency=args.i2c_frequency,
    )
    print("MLX90640 model loaded:", args.checkpoint)
    print("Running on CPU; input is the 32x24 Celsius temperature array.")
    print("Q = quit.")

    try:
        while True:
            frame = source.read()
            normalized = np.clip((frame - mean) / std, -5.0, 5.0)
            tensor = torch.from_numpy(normalized[None, None, :, :].copy())
            with torch.inference_mode():
                probabilities = torch.softmax(model(tensor), dim=1)[0].numpy()

            p_absent = float(probabilities[0])
            p_present = float(probabilities[1])
            if p_present >= args.present_threshold:
                status = "PERSON PRESENT"
                color = (40, 220, 40)
            elif p_present <= args.absent_threshold:
                status = "NO PERSON"
                color = (0, 180, 255)
            else:
                status = "UNCERTAIN"
                color = (0, 200, 255)

            low, high = float(frame.min()), float(frame.max())
            scaled = np.clip((frame - 18.0) * (255.0 / 20.0), 0, 255).astype(np.uint8)
            heat = cv2.applyColorMap(
                cv2.resize(scaled, (640, 480), interpolation=cv2.INTER_NEAREST),
                cv2.COLORMAP_INFERNO,
            )
            cv2.rectangle(heat, (0, 0), (640, 76), (15, 15, 15), -1)
            cv2.putText(
                heat, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.75, color, 2, cv2.LINE_AA,
            )
            cv2.putText(
                heat,
                f"person={p_present:.2f} | no-person={p_absent:.2f} | "
                f"temp range={low:.1f}..{high:.1f} C",
                (10, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (255, 255, 255), 1, cv2.LINE_AA,
            )
            cv2.imshow("MLX90640 Person Presence", heat)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        source.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
