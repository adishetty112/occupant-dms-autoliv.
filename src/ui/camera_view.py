"""Shared RGB / MLX90640 preview selector for the DMS applications.

RGB analysis is always run by the caller. This module only controls display:
NORMAL RGB, THERMAL, or BOTH. Sensor initialization and reads run in a
background worker so a slow I2C read cannot block the RGB monitoring loop.
"""
from __future__ import annotations

import threading
import time
from typing import Callable

import cv2
import numpy as np

from thermal.mlx90640_source import MLX90640Source


class CameraViewSelector:
    MODES = (("rgb", "NORMAL RGB", 12, 142),
             ("thermal", "THERMAL", 154, 302),
             ("both", "BOTH", 314, 442))

    def __init__(
        self,
        *,
        refresh_hz: int = 2,
        poll_seconds: float = 0.5,
        thermal_factory: Callable[[], object] | None = None,
    ) -> None:
        self.mode = "rgb"
        self.poll_seconds = max(0.1, float(poll_seconds))
        self.thermal_factory = thermal_factory or (
            lambda: MLX90640Source(refresh_hz=int(refresh_hz))
        )
        self.thermal_source = None
        self.thermal_attempted = False
        self.thermal_error: str | None = None
        self.thermal_frame: np.ndarray | None = None
        self.last_thermal_read = 0.0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._worker: threading.Thread | None = None

    def on_mouse(self, event: int, x: int, y: int, flags: int, userdata: object) -> None:
        """OpenCV callback for the three preview buttons."""
        del flags, userdata
        if event != cv2.EVENT_LBUTTONDOWN or not 52 <= y <= 108:
            return
        for mode, _label, left, right in self.MODES:
            if left <= x <= right:
                self.set_mode(mode)
                return

    def set_mode(self, mode: str) -> None:
        if mode not in {"rgb", "thermal", "both"}:
            raise ValueError("mode must be 'rgb', 'thermal', or 'both'")
        self.mode = mode
        if mode != "rgb" and self._worker is None:
            self.thermal_attempted = False

    def _start_worker(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop.clear()
        self._worker = threading.Thread(
            target=self._thermal_worker,
            name="mlx90640-preview",
            daemon=True,
        )
        self._worker.start()

    def _thermal_worker(self) -> None:
        source = None
        try:
            source = self.thermal_factory()
            with self._lock:
                self.thermal_source = source
                self.thermal_error = None
            while not self._stop.is_set():
                try:
                    frame = np.asarray(source.read(), dtype=np.float32)
                    if frame.shape != (24, 32) or not np.isfinite(frame).all():
                        raise RuntimeError("MLX90640 returned an invalid 24x32 frame")
                    with self._lock:
                        self.thermal_frame = frame.copy()
                        self.thermal_error = None
                        self.last_thermal_read = time.monotonic()
                except Exception as exc:
                    with self._lock:
                        self.thermal_frame = None
                        self.thermal_error = str(exc)
                self._stop.wait(self.poll_seconds)
        except Exception as exc:
            with self._lock:
                self.thermal_error = str(exc)
                self.thermal_frame = None
        finally:
            if source is not None and self._stop.is_set():
                close = getattr(source, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass

    def _update_thermal(self) -> None:
        if self.mode == "rgb":
            return
        if not self.thermal_attempted:
            self.thermal_attempted = True
            self._start_worker()
        elif self._worker is not None and not self._worker.is_alive():
            # Allow a later click to retry after an initialization failure.
            with self._lock:
                failed = self.thermal_source is None and self.thermal_error is not None
            if failed:
                self.thermal_attempted = False

    @staticmethod
    def _thermal_panel(frame: np.ndarray | None, width: int, height: int,
                       error: str | None) -> np.ndarray:
        panel = np.zeros((height, width, 3), dtype=np.uint8)
        if frame is None:
            message = (error or "THERMAL SENSOR NOT CONNECTED").replace("\n", " ")[:58]
            cv2.putText(panel, message, (18, max(42, height // 2)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2, cv2.LINE_AA)
            cv2.putText(panel, "Check MLX90640 I2C wiring and dependencies",
                        (18, max(76, height // 2 + 34)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
            return panel

        low, high = float(np.min(frame)), float(np.max(frame))
        scaled = np.clip((frame - low) * (255.0 / max(high - low, 0.1)),
                         0, 255).astype(np.uint8)
        panel = cv2.resize(cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO),
                           (width, height), interpolation=cv2.INTER_NEAREST)
        cv2.putText(panel, f"MLX90640 RAW TEMPERATURE  |  MIN {low:.1f} C  MAX {high:.1f} C",
                    (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                    (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(panel, "32x24 thermal array - not eye/yawn/drowsiness detection",
                    (14, height - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (255, 255, 255), 1, cv2.LINE_AA)
        return panel

    def _draw_controls(self, frame: np.ndarray) -> np.ndarray:
        for mode, label, left, right in self.MODES:
            active = self.mode == mode
            fill = (35, 105, 55) if active else (45, 45, 55)
            border = (0, 255, 140) if active else (150, 150, 150)
            cv2.rectangle(frame, (left, 58), (right, 100), fill, -1)
            cv2.rectangle(frame, (left, 58), (right, 100), border, 2)
            cv2.putText(frame, label, (left + 9, 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.46,
                        (255, 255, 255), 1, cv2.LINE_AA)
        return frame

    def render(self, rgb_frame: np.ndarray) -> np.ndarray:
        """Return the selected preview; caller must run RGB analysis first."""
        self._update_thermal()
        with self._lock:
            thermal_frame = (self.thermal_frame.copy()
                             if self.thermal_frame is not None else None)
            thermal_error = self.thermal_error
        height, width = rgb_frame.shape[:2]
        if self.mode == "thermal":
            shown = self._thermal_panel(thermal_frame, width, height, thermal_error)
        elif self.mode == "both":
            left_width = max(1, width // 2)
            right_width = max(1, width - left_width)
            rgb_panel = cv2.resize(rgb_frame, (left_width, height),
                                   interpolation=cv2.INTER_AREA)
            thermal_panel = self._thermal_panel(
                thermal_frame, right_width, height, thermal_error
            )
            shown = np.hstack((rgb_panel, thermal_panel))
            cv2.line(shown, (left_width, 0), (left_width, height), (255, 255, 255), 2)
        else:
            shown = rgb_frame.copy()
        return self._draw_controls(shown)

    def status(self) -> dict:
        with self._lock:
            frame = self.thermal_frame.copy() if self.thermal_frame is not None else None
            error = self.thermal_error
        info = {
            "camera_view_mode": self.mode,
            "thermal_sensor_status": "available" if frame is not None
                                     else ("error" if error else
                                           ("not_connected" if self.mode == "rgb"
                                            else "initializing")),
            "thermal_presence_status": "unclassified",
        }
        if frame is not None:
            info["thermal_min_c"] = round(float(np.min(frame)), 2)
            info["thermal_max_c"] = round(float(np.max(frame)), 2)
        elif error:
            info["thermal_error"] = error
        return info

    def close(self) -> None:
        self._stop.set()
        worker = self._worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=2.0)
        with self._lock:
            source = self.thermal_source
            self.thermal_source = None
        if source is not None and not worker:
            close = getattr(source, "close", None)
            if callable(close):
                close()
