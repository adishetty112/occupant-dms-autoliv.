"""Raspberry Pi I2C source for the MLX90640 32x24 thermal array."""
from __future__ import annotations

import time
from typing import Any

import numpy as np


class MLX90640Source:
    """Read calibrated per-pixel temperatures (Celsius) from an MLX90640.

    Tested API contract follows Adafruit's CircuitPython MLX90640 driver.
    The sensor is configured conservatively at 2 Hz to keep I2C reads reliable.
    """

    def __init__(
        self,
        *,
        refresh_hz: int = 2,
        i2c_frequency: int = 400_000,
        address: int = 0x33,
    ) -> None:
        try:
            import board
            import busio
            import adafruit_mlx90640
        except ImportError as exc:
            raise RuntimeError(
                "MLX90640 dependencies missing. On Raspberry Pi install "
                "requirements-mlx90640.txt inside the project environment."
            ) from exc

        self._driver_module: Any = adafruit_mlx90640
        self._i2c = busio.I2C(
            board.SCL,
            board.SDA,
            frequency=int(i2c_frequency),
        )
        self._sensor = adafruit_mlx90640.MLX90640(
            self._i2c,
            address=int(address),
        )
        refresh_values = {
            1: adafruit_mlx90640.RefreshRate.REFRESH_1_HZ,
            2: adafruit_mlx90640.RefreshRate.REFRESH_2_HZ,
            4: adafruit_mlx90640.RefreshRate.REFRESH_4_HZ,
            8: adafruit_mlx90640.RefreshRate.REFRESH_8_HZ,
        }
        if int(refresh_hz) not in refresh_values:
            raise ValueError("refresh_hz must be one of 1, 2, 4, or 8")
        self._sensor.refresh_rate = refresh_values[int(refresh_hz)]
        self._frame_buffer = [0.0] * (32 * 24)
        self.sensor_id = "MLX90640-0x33"
        self.refresh_hz = int(refresh_hz)

    def read(self) -> np.ndarray:
        """Return a finite float32 array of Celsius temperatures, shape (24,32)."""
        last_error: Exception | None = None
        for _ in range(4):
            try:
                self._sensor.getFrame(self._frame_buffer)
                frame = np.asarray(
                    self._frame_buffer,
                    dtype=np.float32,
                ).reshape(24, 32)
                if frame.shape != (24, 32) or not np.isfinite(frame).all():
                    raise RuntimeError("MLX90640 returned an invalid temperature frame")
                if float(frame.max() - frame.min()) < 0.01:
                    raise RuntimeError("MLX90640 frame has no measurable temperature variation")
                return frame.copy()
            except (ValueError, RuntimeError, OSError) as exc:
                last_error = exc
                time.sleep(0.02)
        raise RuntimeError(f"MLX90640 frame read failed after retries: {last_error}")

    def close(self) -> None:
        """Release the I2C bus when the underlying implementation supports it."""
        deinit = getattr(self._i2c, "deinit", None)
        if callable(deinit):
            deinit()
