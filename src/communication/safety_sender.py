"""Rate-limited NDJSON sender for the STM32 safety board.

The serial protocol is deliberately simple: UTF-8 JSON followed by ``\\n``.
The receiver can therefore process messages one line at a time and discard a
partial line after a reset.  The module does not require pyserial unless serial
output is enabled.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any


STATE_LEVELS = {
    "alert": 0,
    "drowsy": 1,
    "distracted": 1,
    "sleeping": 2,
    "phone_use": 2,
}


class SafetySender:
    def __init__(self, config: dict[str, Any], logger: logging.Logger | None = None):
        self.enabled = bool(config.get("enabled", False))
        self.period_seconds = max(float(config.get("period_ms", 100)) / 1000.0, 0.01)
        self.port = str(config.get("port", "/dev/serial0"))
        self.baudrate = int(config.get("baudrate", 115200))
        self.log = logger or logging.getLogger(__name__)
        self._serial = None
        self._last_sent = 0.0

        if self.enabled:
            self._open()

    def _open(self) -> None:
        try:
            import serial  # Optional dependency on non-Pi development hosts.

            self._serial = serial.Serial(self.port, self.baudrate, timeout=0, write_timeout=0)
            self.log.info("Safety sender connected on %s at %d baud", self.port, self.baudrate)
        except Exception as exc:
            self.enabled = False
            self.log.error("Safety sender disabled: cannot open %s (%s)", self.port, exc)

    @staticmethod
    def payload(driver_info: dict[str, Any]) -> dict[str, Any]:
        state = driver_info.get("state", "alert")
        vision_status = driver_info.get("vision_status", "unavailable")
        reason = "vision_occluded" if vision_status == "occluded" else state
        return {
            "level": STATE_LEVELS.get(state, 0),
            "ear": driver_info.get("ear"),
            "perclos": driver_info.get("perclos"),
            "reason": reason,
            "vision_status": vision_status,
            "vision_available": vision_status == "available",
        }

    def send(self, driver_info: dict[str, Any]) -> bool:
        """Send at most once per configured period. Returns true when sent."""
        now = time.monotonic()
        if not self.enabled or self._serial is None or now - self._last_sent < self.period_seconds:
            return False
        try:
            message = json.dumps(self.payload(driver_info), separators=(",", ":"), allow_nan=False)
            self._serial.write((message + "\n").encode("utf-8"))
            self._last_sent = now
            return True
        except Exception as exc:
            self.log.error("Safety sender write failed: %s", exc)
            self.close()
            return False

    def close(self) -> None:
        if self._serial is not None:
            try:
                self._serial.close()
            finally:
                self._serial = None
