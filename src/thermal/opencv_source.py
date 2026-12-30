"""OpenCV adapter for monochrome or preview-only thermal UVC devices.

Single-channel frames are passed through as ThermalFrame. Three/four-channel
frames are returned as ThermalPreviewFrame for display only. They are NEVER
converted to grayscale and sent into the thermal inference model: a palette
preview or an ordinary RGB webcam image is not raw thermal sensor data.
"""
from __future__ import annotations

import time

import cv2

from .frame import ThermalFrame, ThermalPreviewFrame, ThermalSourceFrame, ThermalUnits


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

    def read(self) -> ThermalSourceFrame | None:
        ok, pixels = self.capture.read()
        if not ok or pixels is None:
            return None

        timestamp_ns = time.monotonic_ns()
        sensor_id = f"opencv-camera-{self.camera_index}"

        if pixels.ndim == 2:
            return ThermalFrame(
                pixels=pixels,
                timestamp_ns=timestamp_ns,
                units=self.units,
                sensor_id=sensor_id,
            )

        if pixels.ndim == 3 and pixels.shape[2] == 1:
            return ThermalFrame(
                pixels=pixels[:, :, 0],
                timestamp_ns=timestamp_ns,
                units=self.units,
                sensor_id=sensor_id,
            )

        if pixels.ndim == 3 and pixels.shape[2] in (3, 4):
            # Preserve the color preview for the user. Do not derive a fake
            # thermal mono channel from a false-color palette or RGB image.
            if pixels.shape[2] == 4:
                pixels = cv2.cvtColor(pixels, cv2.COLOR_BGRA2BGR)
            return ThermalPreviewFrame(
                pixels=pixels,
                timestamp_ns=timestamp_ns,
                sensor_id=sensor_id,
            )

        raise ValueError(
            f"Unsupported UVC frame shape {pixels.shape}; expected HxW "
            "monochrome, HxWx1, HxWx3, or HxWx4."
        )

    def close(self) -> None:
        if self.capture is not None:
            self.capture.release()
