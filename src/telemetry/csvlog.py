"""CSV capture for calibration and simulator data collection."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


FIELDS = ("timestamp_utc", "label", "state", "vision_status", "ear", "perclos", "yaw", "pitch")


class VisionCsvLogger:
    def __init__(self, path: str | Path, label: str = "unlabelled"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.label = label
        self._file = self.path.open("a", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=FIELDS)
        if self._file.tell() == 0:
            self._writer.writeheader()

    def write(self, info: dict[str, Any], label: str | None = None) -> None:
        self._writer.writerow({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "label": label or self.label,
            "state": info.get("state"),
            "vision_status": info.get("vision_status"),
            "ear": info.get("ear"),
            "perclos": info.get("perclos"),
            "yaw": info.get("yaw"),
            "pitch": info.get("pitch"),
        })

    def close(self) -> None:
        self._file.close()
