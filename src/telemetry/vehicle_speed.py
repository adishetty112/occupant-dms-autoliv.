"""Fresh vehicle-speed input adapter for the DMS.

A CAN/OBD/GPS bridge writes speed_kmh to a JSON file. File modification time
acts as the freshness signal; stale values are never used for distraction.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any


class VehicleSpeedFileSource:
    """Read fresh numeric speed_kmh values from an atomically-updated JSON file."""

    def __init__(
        self,
        path: str | Path,
        *,
        max_age_seconds: float = 1.5,
        poll_interval_seconds: float = 0.1,
        maximum_speed_kmh: float = 300.0,
    ) -> None:
        if max_age_seconds <= 0 or poll_interval_seconds <= 0:
            raise ValueError("Speed freshness and poll intervals must be positive")
        if maximum_speed_kmh <= 0:
            raise ValueError("maximum_speed_kmh must be positive")
        self.path = Path(path)
        self.max_age_seconds = float(max_age_seconds)
        self.poll_interval_seconds = float(poll_interval_seconds)
        self.maximum_speed_kmh = float(maximum_speed_kmh)
        self._last_poll = 0.0
        self._cached: dict[str, Any] = {
            "speed_kmh": None,
            "status": "not_available",
            "age_seconds": None,
        }

    def read(self) -> dict[str, Any]:
        now_mono = time.monotonic()
        if now_mono - self._last_poll < self.poll_interval_seconds:
            return dict(self._cached)
        self._last_poll = now_mono

        try:
            stat = self.path.stat()
        except FileNotFoundError:
            self._cached = {
                "speed_kmh": None, "status": "not_available", "age_seconds": None
            }
            return dict(self._cached)
        except OSError as exc:
            self._cached = {
                "speed_kmh": None, "status": "read_error",
                "age_seconds": None, "error": str(exc)
            }
            return dict(self._cached)

        age = max(0.0, time.time() - stat.st_mtime)
        if age > self.max_age_seconds:
            self._cached = {
                "speed_kmh": None, "status": "stale", "age_seconds": round(age, 3)
            }
            return dict(self._cached)

        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            value = payload.get("speed_kmh") if isinstance(payload, dict) else None
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("JSON must contain numeric speed_kmh")
            speed = float(value)
            if not math.isfinite(speed) or not 0.0 <= speed <= self.maximum_speed_kmh:
                raise ValueError(
                    f"speed_kmh must be finite and between 0 and {self.maximum_speed_kmh:g}"
                )
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            self._cached = {
                "speed_kmh": None, "status": "invalid",
                "age_seconds": round(age, 3), "error": str(exc)
            }
            return dict(self._cached)

        self._cached = {
            "speed_kmh": speed,
            "status": "available",
            "age_seconds": round(age, 3),
        }
        return dict(self._cached)
