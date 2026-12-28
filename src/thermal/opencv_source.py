"""OpenCV adapter for thermal cameras exposed as monochrome UVC devices.

Some thermal cameras expose only a rendered 8-bit preview through UVC. Others
require a vendor SDK to access radiometric counts/temperatures. This adapter is
intentionally strict: it rejects 3-channel pseudocolor frames instead of
mistaking palette colors for physical temperature measurements.
"""
from __future__ import annotations

import time

import cv2

from .frame import ThermalFrame, ThermalUnits


class OpenCVThermalSource:
    def __init__(
        self,
        camera_index: int = 0,
        *,
        units: ThermalUnits = "grayscale",
        backend: int | None = None,
    ) -> None:
        self.camera_index = int(camera_index)
        self.units = units
        self.capture = (
            cv2.VideoCapture(self.camera_index)
            if backend is None
            else cv2.VideoCapture(self.camera_index, backend)
        )
        if not self.capture.isOpened():
            self.capture.release()
            raise RuntimeError(
                f"Could not open thermal camera at OpenCV index {self.camera_index}"
            )

    def read(self) -> ThermalFrame | None:
        ok, pixels = self.capture.read()
        if not ok or pixels is None:
            return None
        if pixels.ndim == 3 and pixels.shape[2] == 1:
            pixels = pixels[:, :, 0]
        elif pixels.ndim != 2:
            raise ValueError(
                "Thermal UVC source must provide a single-channel frame. "
                "A 3-channel pseudocolor preview is not radiometric thermal data; "
                "use the camera's monochrome output or a vendor-SDK adapter."
            )
        return ThermalFrame(
            pixels=pixels,
            timestamp_ns=time.monotonic_ns(),
            units=self.units,
            sensor_id=f"opencv-camera-{self.camera_index}",
        )

    def close(self) -> None:
        if self.capture is not None:
            self.capture.release()
