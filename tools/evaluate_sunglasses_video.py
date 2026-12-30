#!/usr/bin/env python3
"""Evaluate FaceAttribNet sunglasses predictions on a saved video.

Example:
    python tools/evaluate_sunglasses_video.py "recording.mp4" --csv logs/sunglasses_eval.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import mediapipe as mp

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from driver.face_attribute import FaceAttributeModel, TemporalSunglassesGate  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="Input video path")
    parser.add_argument("--csv", type=Path, default=ROOT / "logs" / "sunglasses_eval.csv")
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "face_attrib_net.onnx")
    parser.add_argument("--interval", type=int, default=3, help="Run inference every N frames")
    parser.add_argument("--preview", action="store_true", help="Show the annotated evaluation window")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.video.is_file():
        print(f"[ERROR] Video not found: {args.video}", file=sys.stderr)
        return 2
    if args.interval < 1:
        print("[ERROR] --interval must be at least 1", file=sys.stderr)
        return 2

    model = FaceAttributeModel(args.model)
    gate = TemporalSunglassesGate()
    face_mesh = mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        static_image_mode=False,
    )
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        print(f"[ERROR] Could not open video: {args.video}", file=sys.stderr)
        face_mesh.close()
        return 2

    fps = capture.get(cv2.CAP_PROP_FPS) or 0.0
    if fps <= 0:
        fps = 30.0

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    try:
        with args.csv.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(
                output,
                fieldnames=[
                    "frame", "timestamp_s", "visibility",
                    "sunglasses_probability", "smoothed_sunglasses_probability",
                    "eyeglasses_probability", "left_eye_open_probability",
                    "right_eye_open_probability",
                ],
            )
            writer.writeheader()

            frame_index = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                current_index = frame_index
                frame_index += 1
                if current_index % args.interval != 0:
                    continue

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = face_mesh.process(rgb)
                row = {
                    "frame": current_index,
                    "timestamp_s": round(current_index / fps, 3),
                    "visibility": "no_face",
                    "sunglasses_probability": "",
                    "smoothed_sunglasses_probability": "",
                    "eyeglasses_probability": "",
                    "left_eye_open_probability": "",
                    "right_eye_open_probability": "",
                }

                if result.multi_face_landmarks:
                    landmarks = result.multi_face_landmarks[0].landmark
                    prediction = model.predict(frame, landmarks)
                    if prediction is not None:
                        gate_result = gate.update(prediction["sunglasses"])
                        row.update({
                            "visibility": gate_result["status"],
                            "sunglasses_probability": round(prediction["sunglasses"], 5),
                            "smoothed_sunglasses_probability": round(
                                gate_result["probability"], 5
                            ),
                            "eyeglasses_probability": round(prediction["eyeglasses"], 5),
                            "left_eye_open_probability": round(
                                prediction["left_eye_open"], 5
                            ),
                            "right_eye_open_probability": round(
                                prediction["right_eye_open"], 5
                            ),
                        })

                writer.writerow(row)
                rows += 1

                if args.preview:
                    label = (
                        f'{row["visibility"]}  sunglasses='
                        f'{row["smoothed_sunglasses_probability"]}'
                    )
                    cv2.putText(
                        frame, label, (20, 35), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 0, 255) if row["visibility"] == "sunglasses"
                        else (0, 255, 0), 2,
                    )
                    cv2.imshow("Sunglasses evaluation (Q to quit)", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

    finally:
        capture.release()
        face_mesh.close()
        if args.preview:
            cv2.destroyAllWindows()

    print(f"[OK] Wrote {rows} sampled predictions to {args.csv}")
    print("Review clear-eye and sunglasses sections separately; do not judge from one clip alone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
