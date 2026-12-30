"""Face attribute inference used to gate eye-based driver monitoring.

Uses FaceAttribNet (ONNX): eye-open probabilities, eyeglasses, mask and
sunglasses probabilities. The model is distributed separately; see
tools/download_face_attribute_model.py.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np


ATTRIBUTE_NAMES = (
    "left_eye_open",
    "right_eye_open",
    "eyeglasses",
    "mask",
    "sunglasses",
)


class FaceAttributeModel:
    """Run FaceAttribNet on a MediaPipe face-landmark crop."""

    def __init__(self, model_path: str | Path, cpu_threads: int = 2) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Face attribute model not found: {self.model_path}. "
                "Run: python tools/download_face_attribute_model.py"
            )
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "onnxruntime is required for sunglasses classification. "
                "Install it with: python -m pip install onnxruntime"
            ) from exc

        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, int(cpu_threads))
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        input_info = self.session.get_inputs()[0]
        self.input_name = input_info.name
        self.output_name = self.session.get_outputs()[0].name
        self.input_size = (128, 128)

    @staticmethod
    def _face_crop(frame: np.ndarray, landmarks: Any) -> np.ndarray | None:
        """Build a padded full-face crop from normalized MediaPipe landmarks."""
        h, w = frame.shape[:2]
        points = np.asarray(
            [(float(point.x) * w, float(point.y) * h) for point in landmarks],
            dtype=np.float32,
        )
        if points.shape[0] < 100 or not np.isfinite(points).all():
            return None

        x_min, y_min = points.min(axis=0)
        x_max, y_max = points.max(axis=0)
        face_w, face_h = float(x_max - x_min), float(y_max - y_min)
        if face_w < 40 or face_h < 40:
            return None

        # MediaPipe's face oval omits some forehead/hairline area. Expand the
        # crop to resemble the full-face crops used by the attribute model.
        x1 = max(0, int(round(x_min - 0.14 * face_w)))
        x2 = min(w, int(round(x_max + 0.14 * face_w)))
        y1 = max(0, int(round(y_min - 0.20 * face_h)))
        y2 = min(h, int(round(y_max + 0.10 * face_h)))
        if x2 - x1 < 40 or y2 - y1 < 40:
            return None
        return frame[y1:y2, x1:x2]

    @staticmethod
    def _to_blob(face: np.ndarray) -> np.ndarray:
        """Official model preprocessing: letterbox, BGR->RGB, [0,1], NCHW."""
        target_h = target_w = 128
        h, w = face.shape[:2]
        scale = min(target_h / h, target_w / w)
        new_h = int(np.floor(h * scale))
        new_w = int(np.floor(w * scale))
        if target_h / h < target_w / w:
            new_h = target_h
        else:
            new_w = target_w

        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        resized = cv2.resize(face, (new_w, new_h), interpolation=interpolation)
        canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        top = (target_h - new_h) // 2
        left = (target_w - new_w) // 2
        canvas[top:top + new_h, left:left + new_w] = resized

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        blob = rgb.astype(np.float32) / 255.0
        return np.transpose(blob, (2, 0, 1))[np.newaxis, ...]

    def predict(self, frame: np.ndarray, landmarks: Any) -> dict[str, float] | None:
        """Return independent attribute probabilities in the range [0, 1]."""
        crop = self._face_crop(frame, landmarks)
        if crop is None:
            return None
        blob = self._to_blob(crop)
        output = self.session.run(
            [self.output_name], {self.input_name: blob}
        )[0]
        values = np.asarray(output, dtype=np.float32).reshape(-1)
        if values.size != len(ATTRIBUTE_NAMES) or not np.isfinite(values).all():
            raise RuntimeError(
                f"Unexpected FaceAttribNet output shape/values: {values.shape}"
            )
        values = np.clip(values, 0.0, 1.0)
        return {name: float(value) for name, value in zip(ATTRIBUTE_NAMES, values)}


class TemporalSunglassesGate:
    """Debounce model scores to prevent flickering between visible/occluded."""

    def __init__(
        self,
        enter_threshold: float = 0.65,
        exit_threshold: float = 0.30,
        enter_predictions: int = 2,
        exit_predictions: int = 2,
        history_size: int = 3,
    ) -> None:
        if not 0.0 <= exit_threshold < enter_threshold <= 1.0:
            raise ValueError("Require 0 <= exit_threshold < enter_threshold <= 1")
        self.enter_threshold = float(enter_threshold)
        self.exit_threshold = float(exit_threshold)
        self.enter_predictions = max(1, int(enter_predictions))
        self.exit_predictions = max(1, int(exit_predictions))
        self.history: deque[float] = deque(maxlen=max(2, int(history_size)))
        self.detected = False
        self._high_count = 0
        self._low_count = 0

    def reset(self) -> None:
        self.history.clear()
        self.detected = False
        self._high_count = 0
        self._low_count = 0

    def update(self, probability: float) -> dict[str, float | bool | str]:
        score = float(np.clip(probability, 0.0, 1.0))
        self.history.append(score)
        smoothed = float(np.mean(self.history))

        if smoothed >= self.enter_threshold:
            self._high_count += 1
            self._low_count = 0
        elif smoothed <= self.exit_threshold:
            self._low_count += 1
            self._high_count = 0
        else:
            self._high_count = 0
            self._low_count = 0

        if not self.detected and self._high_count >= self.enter_predictions:
            self.detected = True
            self._high_count = 0
        elif self.detected and self._low_count >= self.exit_predictions:
            self.detected = False
            self._low_count = 0

        if self.detected:
            status = "sunglasses"
        elif len(self.history) >= 2 and smoothed <= self.exit_threshold:
            status = "visible"
        else:
            status = "checking"

        return {
            "sunglasses": self.detected,
            "probability": smoothed,
            "status": status,
        }
