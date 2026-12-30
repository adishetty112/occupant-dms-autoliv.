"""Run the RGB driver monitor and optional MLX90640 thermal channel together.

The MLX90640 is a 32x24 temperature array. Until a separately trained and
validated presence model is available, this module reports sensor health and
temperature range only; it never claims to detect eyes, yawns, or drowsiness.
"""
from __future__ import annotations

import time
from typing import Any


class DualCameraMonitor:
    def __init__(
        self,
        rgb_monitor: Any,
        thermal_source: Any | None = None,
        thermal_poll_seconds: float = 0.5,
    ) -> None:
        self.rgb_monitor = rgb_monitor
        self.thermal_source = thermal_source
        self.thermal_poll_seconds = max(float(thermal_poll_seconds), 0.1)
        self._last_thermal_poll = 0.0
        self._last_thermal_read: float | None = None
        self._thermal_stats: dict[str, Any] = {
            "thermal_sensor_status": "not_configured",
            "thermal_presence_status": "not_available",
            "thermal_min_c": None,
            "thermal_max_c": None,
            "thermal_frame_age_seconds": None,
        }

    def _poll_thermal(self, now: float) -> None:
        if self.thermal_source is None:
            return
        if now - self._last_thermal_poll < self.thermal_poll_seconds:
            return
        self._last_thermal_poll = now
        try:
            frame = self.thermal_source.read()
            self._last_thermal_read = now
            self._thermal_stats = {
                "thermal_sensor_status": "available",
                # Raw temperatures are not a person-presence classification.
                "thermal_presence_status": "unclassified",
                "thermal_min_c": round(float(frame.min()), 2),
                "thermal_max_c": round(float(frame.max()), 2),
                "thermal_frame_age_seconds": 0.0,
            }
        except Exception as exc:
            self._last_thermal_read = None
            self._thermal_stats = {
                "thermal_sensor_status": "error",
                "thermal_presence_status": "unavailable",
                "thermal_min_c": None,
                "thermal_max_c": None,
                "thermal_frame_age_seconds": None,
                "thermal_error": str(exc),
            }

    def analyze(self, rgb_frame: Any, draw: bool = True) -> tuple[Any, dict]:
        annotated, rgb_info = self.rgb_monitor.analyze(rgb_frame, draw=draw)
        now = time.monotonic()
        self._poll_thermal(now)
        if self._last_thermal_read is not None:
            self._thermal_stats["thermal_frame_age_seconds"] = round(
                max(0.0, now - self._last_thermal_read), 3
            )
        combined = dict(rgb_info)
        combined.update(self._thermal_stats)
        combined["fusion_mode"] = (
            "rgb_plus_thermal"
            if self._thermal_stats["thermal_sensor_status"] == "available"
            else "rgb_only"
        )
        return annotated, combined

    def close(self) -> None:
        close = getattr(self.thermal_source, "close", None)
        if callable(close):
            close()
        close = getattr(self.rgb_monitor, "close", None)
        if callable(close):
            close()
        face_mesh = getattr(self.rgb_monitor, "face_mesh", None)
        face_mesh_close = getattr(face_mesh, "close", None)
        if callable(face_mesh_close):
            face_mesh_close()
