#!/usr/bin/env python3
"""Evaluate driver-monitor conditions on a saved video and export frame-level CSV.

Start each clip with the subject facing the camera for the first second so the
neutral head-pose baseline can be calibrated. Use parked/staged footage only.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from driver.driver_monitor import DriverMonitor  # noqa: E402


FIELDS = [
    "frame", "timestamp_s", "state", "vision_status", "eye_visibility",
    "eye_state", "raw_eye_state", "eyes_reliable", "ear", "perclos",
    "closed_eye_ratio", "eyes_closed_seconds", "sleeping_threshold_seconds",
    "sleeping_progress", "drowsy_condition_seconds", "drowsy_threshold",
    "yaw", "yaw_raw",
    "head_pose_calibrated", "left_eye_open_probability",
    "right_eye_open_probability", "sunglasses_probability",
    "eyeglasses_probability", "phone_detected", "alert",
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="Recorded test video")
    parser.add_argument(
        "--csv", type=Path, default=ROOT / "logs" / "driver_condition_eval.csv"
    )
    parser.add_argument("--max-frames", type=int, default=0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.video.is_file():
        print(f"[ERROR] Video not found: {args.video}", file=sys.stderr)
        return 2

    monitor = DriverMonitor()
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        print(f"[ERROR] Could not open video: {args.video}", file=sys.stderr)
        return 2

    fps = capture.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    last_state = None
    frame_index = 0

    try:
        with args.csv.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=FIELDS)
            writer.writeheader()

            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if args.max_frames > 0 and frame_index >= args.max_frames:
                    break

                _, info = monitor.analyze(frame, draw=False)
                state = info.get("state", "unknown")
                counts[state] += 1

                if state != last_state:
                    print(
                        f"[FRAME {frame_index:06d} | {frame_index / fps:7.2f}s] "
                        f"{last_state or 'START'} -> {state} | "
                        f"eye={info.get('eye_state')} | "
                        f"EAR={info.get('ear')} | "
                        f"ratio={info.get('perclos')} | "
                        f"yaw={info.get('yaw')} | "
                        f"phone={info.get('phone_detected', False)} | "
                        f"vision={info.get('vision_status')}"
                    )
                    last_state = state

                row = {
                    "frame": frame_index,
                    "timestamp_s": round(frame_index / fps, 3),
                }
                row.update({field: info.get(field) for field in FIELDS if field not in row})
                writer.writerow(row)
                frame_index += 1
    finally:
        capture.release()
        monitor.face_mesh.close()

    print(f"\n[OK] Processed {frame_index} frames from {args.video}")
    print(f"[OK] CSV saved to {args.csv}")
    print("State frame counts:")
    for state, count in sorted(counts.items()):
        print(f"  {state:20s} {count:8d} ({count / max(frame_index, 1):6.1%})")
    print("These are model outputs, not accuracy scores; compare them with the clip's labels.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
