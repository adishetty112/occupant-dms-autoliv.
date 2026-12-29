"""Collect RGB webcam frames with MediaPipe pseudo-landmarks for a SEPARATE webcam model.

This does not modify the thermal checkpoint. Labels are MediaPipe-generated
pseudo-labels, not human annotations and not thermal ground truth.

Controls:
  R = start/stop recording at 2 frames/second
  V = switch between train and val split (recording stops)
  Q = quit

Recommended: record 80-150 train frames with varied head poses/lighting,
then switch to val and record 20-40 different frames.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "webcam_rgb_adaptation"
IMAGE_DIR = OUT / "images"
MANIFEST = OUT / "manifest.jsonl"

# 54 approximate correspondences in the SF-TL54 order:
# chin(17), brows(5+5), nose bridge(4), nose tip(5), eyes(6+6), lips(6).
LANDMARK_MAP = [
    234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397,
    70, 63, 105, 66, 107,
    336, 296, 334, 293, 300,
    168, 6, 197, 195,
    1, 2, 98, 327, 4,
    362, 385, 387, 263, 373, 380,
    33, 160, 158, 133, 153, 144,
    61, 13, 291, 78, 14, 308,
]
assert len(LANDMARK_MAP) == 54


def next_index(split: str) -> int:
    if not MANIFEST.is_file():
        return 1
    count = 0
    with MANIFEST.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip() and json.loads(line).get("split") == split:
                count += 1
    return count + 1


def main() -> int:
    camera_index = int(os.environ.get("DMS_WEBCAM_INDEX", "1"))
    cap = cv2.VideoCapture(
        camera_index, cv2.CAP_DSHOW if os.name == "nt" else 0
    )
    if not cap.isOpened():
        cap.release()
        raise SystemExit(
            f"Cannot open webcam index {camera_index}. Try "
            "'$env:DMS_WEBCAM_INDEX=0' or set it to 1."
        )

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    counters = {"train": next_index("train"), "val": next_index("val")}
    split = "train"
    recording = False
    record_interval = 0.5
    last_record = 0.0
    saved_this_run = {"train": 0, "val": 0}

    face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=False,
        min_detection_confidence=0.55,
        min_tracking_confidence=0.55,
    )

    print("RGB webcam pseudo-label collector")
    print("R = record on/off | V = switch train/val | Q = quit")
    print("Labels are MediaPipe pseudo-labels, NOT human/thermal ground truth.")
    print(f"Camera index: {camera_index}")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Webcam frame read failed.")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = face_mesh.process(rgb)
            detected = bool(result.multi_face_landmarks)

            preview = frame.copy()
            record_data = None
            if detected:
                landmarks = result.multi_face_landmarks[0].landmark
                h, w = gray.shape
                all_xy = np.asarray(
                    [[float(p.x), float(p.y)] for p in landmarks],
                    dtype=np.float32,
                )
                selected = all_xy[np.asarray(LANDMARK_MAP, dtype=np.int32)]
                selected = np.clip(selected, 0.0, 1.0)

                x1 = float(np.clip(all_xy[:, 0].min(), 0.0, 1.0))
                y1 = float(np.clip(all_xy[:, 1].min(), 0.0, 1.0))
                x2 = float(np.clip(all_xy[:, 0].max(), 0.0, 1.0))
                y2 = float(np.clip(all_xy[:, 1].max(), 0.0, 1.0))
                if x2 - x1 > 0.05 and y2 - y1 > 0.05:
                    record_data = {
                        "landmarks_xy_norm": selected.tolist(),
                        "landmark_mask": [True] * 54,
                        "face_box_xyxy_norm": [x1, y1, x2, y2],
                        "width": int(w),
                        "height": int(h),
                    }
                    cv2.rectangle(
                        preview,
                        (int(x1 * w), int(y1 * h)),
                        (int(x2 * w), int(y2 * h)),
                        (0, 220, 255), 2,
                    )
                    for px, py in (selected * np.asarray([w, h])).astype(int):
                        cv2.circle(preview, (int(px), int(py)), 2, (0, 255, 0), -1)

            status = (
                f"SPLIT: {split.upper()} | REC: {'ON' if recording else 'OFF'}"
                f" | SAVED train={saved_this_run['train']} val={saved_this_run['val']}"
            )
            cv2.rectangle(preview, (0, 0), (preview.shape[1], 76), (15, 15, 15), -1)
            cv2.putText(
                preview, "RGB WEBCAM - PSEUDO-LABEL COLLECTION",
                (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 200, 255), 1,
            )
            cv2.putText(
                preview, status, (8, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1,
            )
            cv2.putText(
                preview, "R record | V switch split | Q quit",
                (8, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 200, 200), 1,
            )
            if not detected:
                cv2.putText(
                    preview, "NO FACE - improve lighting / face camera",
                    (10, preview.shape[0] - 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2,
                )
            cv2.imshow("RGB webcam data collection", preview)

            now = time.monotonic()
            if recording and record_data is not None and now - last_record >= record_interval:
                index = counters[split]
                filename = f"{split}_{index:05d}.png"
                image_path = IMAGE_DIR / filename
                if not cv2.imwrite(str(image_path), gray):
                    raise RuntimeError(f"Could not save webcam frame: {image_path}")

                row = {
                    "split": split,
                    "image": f"images/{filename}",
                    **record_data,
                    "source": "mediapipe_pseudo_label",
                }
                with MANIFEST.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row) + "\n")

                counters[split] += 1
                saved_this_run[split] += 1
                last_record = now
                print(
                    f"Saved {split}: {filename} "
                    f"(train={saved_this_run['train']}, val={saved_this_run['val']})"
                )

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                recording = not recording
                last_record = 0.0
                print("Recording:", "ON" if recording else "OFF", "| split:", split)
            if key == ord("v"):
                recording = False
                split = "val" if split == "train" else "train"
                last_record = 0.0
                print("Switched split to:", split, "| recording stopped")
    finally:
        face_mesh.close()
        cap.release()
        cv2.destroyAllWindows()

    print("Saved this run:", saved_this_run)
    print("Manifest:", MANIFEST)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
