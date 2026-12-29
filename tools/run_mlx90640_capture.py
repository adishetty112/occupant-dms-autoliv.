"""Live MLX90640 thermal-array viewer and labelled-data collector.

This is for the MLX90640 32x24 temperature array, not the RGB/global-shutter
camera. Press P to save a person-present sample, N to save a no-person sample,
and Q to quit. Use --split train, then a separate session with --split val.
"""
from __future__ import annotations

import argparse
import sys
import json
import time
from pathlib import Path

import cv2
import numpy as np

from thermal.mlx90640_source import MLX90640Source


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
DATA_ROOT = ROOT / "data" / "mlx90640_presence"


def render_heatmap(frame_c: np.ndarray, low: float, high: float) -> np.ndarray:
    clipped = np.clip(frame_c, low, high)
    scaled = ((clipped - low) * (255.0 / (high - low))).astype(np.uint8)
    enlarged = cv2.resize(scaled, (640, 480), interpolation=cv2.INTER_NEAREST)
    colored = cv2.applyColorMap(enlarged, cv2.COLORMAP_INFERNO)
    return colored


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train", "val"), default="train")
    parser.add_argument("--refresh-hz", type=int, default=2)
    parser.add_argument("--i2c-frequency", type=int, default=400000)
    parser.add_argument("--display-min-c", type=float, default=18.0)
    parser.add_argument("--display-max-c", type=float, default=38.0)
    args = parser.parse_args()

    if args.display_max_c <= args.display_min_c:
        raise SystemExit("display-max-c must be greater than display-min-c")

    source = MLX90640Source(
        refresh_hz=args.refresh_hz,
        i2c_frequency=args.i2c_frequency,
    )
    output_dir = DATA_ROOT / args.split
    output_dir.mkdir(parents=True, exist_ok=True)
    index = len(list(output_dir.glob("*.npy"))) + 1

    print("MLX90640 connected.")
    print("Sensor frame: 32x24 actual temperatures in Celsius.")
    print(f"Split: {args.split}")
    print("P = save PERSON PRESENT | N = save NO PERSON | Q = quit")
    print("Keep sensor fixed in its intended cabin mounting position.")

    try:
        while True:
            try:
                frame = source.read()
            except Exception as exc:
                print(f"Sensor read warning: {exc}")
                time.sleep(0.1)
                continue

            image = render_heatmap(
                frame,
                args.display_min_c,
                args.display_max_c,
            )
            cv2.putText(
                image,
                f"MLX90640 32x24 | {args.split.upper()} | "
                f"min {frame.min():.1f}C max {frame.max():.1f}C",
                (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                (255, 255, 255), 1, cv2.LINE_AA,
            )
            cv2.putText(
                image,
                "P: PERSON PRESENT   N: NO PERSON   Q: QUIT",
                (8, 462), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                (255, 255, 255), 1, cv2.LINE_AA,
            )
            cv2.imshow("MLX90640 Thermal Array", image)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key in (ord("p"), ord("n")):
                label = "person_present" if key == ord("p") else "no_person"
                stamp = time.strftime("%Y%m%d_%H%M%S")
                filename = f"{args.split}_{label}_{stamp}_{index:05d}.npy"
                path = output_dir / filename
                np.save(path, frame.astype(np.float32))

                manifest_path = DATA_ROOT / "manifest.jsonl"
                row = {
                    "split": args.split,
                    "label": label,
                    "image": str(path.relative_to(DATA_ROOT)).replace("\\", "/"),
                    "shape": [24, 32],
                    "units": "celsius",
                    "sensor": "MLX90640",
                    "timestamp_unix": time.time(),
                }
                with manifest_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row) + "\n")
                index += 1
                print(
                    f"Saved {label}: {filename} | "
                    f"min={frame.min():.2f}C max={frame.max():.2f}C"
                )
    finally:
        source.close()
        cv2.destroyAllWindows()

    print("Dataset folder:", DATA_ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
