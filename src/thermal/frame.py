"""Hardware-independent thermal frame contract.

Preserve source pixel values and bit depth. This module deliberately does not
apply display normalization, RGB conversion, temperature calibration, or
model inference.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

ThermalUnits = Literal["raw_counts", "celsius", "kelvin", "grayscale"]


@dataclass(frozen=True)
class ThermalFrame:
    """A single-channel frame delivered by a thermal-camera adapter.

    `pixels` is the original single-channel sensor output. For radiometric
    cameras, adapters should retain raw counts or calibrated temperatures and
    set `units` accordingly. An 8-bit grayscale preview is not radiometric
    temperature data and must use `units="grayscale"`.
    """

    pixels: NDArray[np.generic]
    timestamp_ns: int
    units: ThermalUnits
    sensor_id: str | None = None

    def __post_init__(self) -> None:
        pixels = np.asarray(self.pixels)

        if pixels.ndim != 2:
            raise ValueError(
                "ThermalFrame.pixels must be a 2-D single-channel array; "
                f"received shape {pixels.shape}"
            )
        if pixels.size == 0:
            raise ValueError("ThermalFrame.pixels cannot be empty")
        if not np.issubdtype(pixels.dtype, np.number) or np.issubdtype(
            pixels.dtype, np.complexfloating
        ):
            raise TypeError(f"Unsupported thermal pixel dtype: {pixels.dtype}")
        if np.issubdtype(pixels.dtype, np.floating) and not np.isfinite(pixels).all():
            raise ValueError("ThermalFrame.pixels contains NaN or infinite values")

        if isinstance(self.timestamp_ns, bool) or not isinstance(
            self.timestamp_ns, (int, np.integer)
        ):
            raise TypeError("timestamp_ns must be an integer monotonic timestamp")
        if int(self.timestamp_ns) < 0:
            raise ValueError("timestamp_ns cannot be negative")

        if self.units not in ("raw_counts", "celsius", "kelvin", "grayscale"):
            raise ValueError(
                "units must be one of: raw_counts, celsius, kelvin, grayscale"
            )
        if self.sensor_id is not None and not self.sensor_id.strip():
            raise ValueError("sensor_id must be non-empty when provided")

        # Keep the original numeric dtype and values. Do not silently turn a
        # 16-bit/radiometric frame into an 8-bit display image.
        object.__setattr__(self, "pixels", pixels)
        object.__setattr__(self, "timestamp_ns", int(self.timestamp_ns))


@runtime_checkable
class ThermalSource(Protocol):
    """Minimal interface implemented by a camera-SDK-specific adapter."""

    def read(self) -> ThermalFrame | None:
        """Return the next frame, or None when no frame is currently available."""
        ...

    def close(self) -> None:
        """Release the camera and any SDK resources."""
        ...
