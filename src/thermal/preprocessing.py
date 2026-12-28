"""Deterministic preprocessing for single-channel thermal model inputs.

Model preprocessing must match the data used during training. Do not auto-scale
each frame independently: doing so changes the meaning of intensity/temperature
between frames and can hide real thermal drift.
"""
from __future__ import annotations

import cv2
import numpy as np

from .frame import ThermalFrame


def prepare_thermal_input(
    frame: ThermalFrame,
    *,
    input_width: int = 224,
    input_height: int = 224,
    value_min: float | None = None,
    value_max: float | None = None,
) -> np.ndarray:
    """Return a normalized float32 NCHW tensor with shape [1, 1, H, W].

    For grayscale UVC preview frames, the default fixed range is 0..255.
    Radiometric temperature and raw sensor-count frames require explicit
    calibration bounds in the same units as the frame. The original
    ThermalFrame is never modified.
    """
    if not isinstance(frame, ThermalFrame):
        raise TypeError("frame must be a ThermalFrame")
    if isinstance(input_width, bool) or int(input_width) <= 0:
        raise ValueError("input_width must be a positive integer")
    if isinstance(input_height, bool) or int(input_height) <= 0:
        raise ValueError("input_height must be a positive integer")

    if value_min is None and value_max is None and frame.units == "grayscale":
        value_min, value_max = 0.0, 255.0
    elif value_min is None or value_max is None:
        raise ValueError(
            "Explicit value_min and value_max are required for raw_counts, "
            "celsius, and kelvin thermal frames"
        )

    lower = float(value_min)
    upper = float(value_max)
    if not np.isfinite(lower) or not np.isfinite(upper) or upper <= lower:
        raise ValueError("Normalization bounds must be finite and value_max > value_min")

    pixels = np.asarray(frame.pixels, dtype=np.float32)
    if not np.isfinite(pixels).all():
        raise ValueError("Thermal frame contains NaN or infinite values")

    clipped = np.clip(pixels, lower, upper)
    normalized = (clipped - lower) / (upper - lower)
    resized = cv2.resize(
        normalized,
        (int(input_width), int(input_height)),
        interpolation=cv2.INTER_AREA,
    )
    tensor = np.ascontiguousarray(resized[None, None, :, :], dtype=np.float32)
    return tensor
