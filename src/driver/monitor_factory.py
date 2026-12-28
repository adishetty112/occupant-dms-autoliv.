"""Select a camera-specific perception backend behind the DMS state API.

The RGB implementation and its model weights remain unchanged. Thermal mode
uses a separate thermal-trained ONNX checkpoint; both return the same core
driver-state keys consumed by AlertEngine.
"""
from __future__ import annotations

import os
from typing import Any


def create_driver_monitor(
    camera_mode: str | None = None,
    config: dict[str, Any] | None = None,
):
    mode = (camera_mode or os.environ.get("DMS_CAMERA_MODE", "rgb")).strip().lower()

    if mode == "rgb":
        from .driver_monitor import DriverMonitor

        return DriverMonitor(config=config)

    if mode == "thermal":
        from thermal.driver_monitor import ThermalDriverMonitor

        return ThermalDriverMonitor(config=config)

    raise ValueError(
        f"Unsupported DMS_CAMERA_MODE {mode!r}; expected 'rgb' or 'thermal'"
    )
