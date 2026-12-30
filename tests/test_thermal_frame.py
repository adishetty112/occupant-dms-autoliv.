import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from thermal.frame import ThermalFrame


class ThermalFrameTests(unittest.TestCase):
    def test_preserves_uint16_pixel_values_and_dtype(self):
        source = np.array([[0, 1024, 4095], [12000, 30000, 65535]], dtype=np.uint16)

        frame = ThermalFrame(
            pixels=source,
            timestamp_ns=123456,
            units="raw_counts",
            sensor_id="test-sensor",
        )

        self.assertEqual(frame.pixels.dtype, np.uint16)
        np.testing.assert_array_equal(frame.pixels, source)
        self.assertEqual(frame.timestamp_ns, 123456)
        self.assertEqual(frame.units, "raw_counts")

    def test_accepts_calibrated_temperature_values(self):
        pixels = np.array([[22.5, 23.0], [24.25, 25.0]], dtype=np.float32)

        frame = ThermalFrame(
            pixels=pixels,
            timestamp_ns=1,
            units="celsius",
        )

        self.assertEqual(frame.pixels.dtype, np.float32)
        self.assertEqual(frame.units, "celsius")

    def test_rejects_three_channel_rgb_or_bgr_frame(self):
        with self.assertRaisesRegex(ValueError, "2-D single-channel"):
            ThermalFrame(
                pixels=np.zeros((10, 10, 3), dtype=np.uint8),
                timestamp_ns=1,
                units="grayscale",
            )

    def test_rejects_empty_frame(self):
        with self.assertRaisesRegex(ValueError, "cannot be empty"):
            ThermalFrame(
                pixels=np.empty((0, 0), dtype=np.uint16),
                timestamp_ns=1,
                units="raw_counts",
            )

    def test_rejects_non_numeric_pixels(self):
        with self.assertRaises(TypeError):
            ThermalFrame(
                pixels=np.array([["hot"]]),
                timestamp_ns=1,
                units="grayscale",
            )

    def test_rejects_non_finite_temperature_values(self):
        with self.assertRaisesRegex(ValueError, "NaN or infinite"):
            ThermalFrame(
                pixels=np.array([[21.0, np.nan]], dtype=np.float32),
                timestamp_ns=1,
                units="celsius",
            )

    def test_rejects_invalid_units(self):
        with self.assertRaisesRegex(ValueError, "units must be one of"):
            ThermalFrame(
                pixels=np.zeros((2, 2), dtype=np.uint16),
                timestamp_ns=1,
                units="fahrenheit",
            )

    def test_rejects_invalid_timestamp(self):
        with self.assertRaises(TypeError):
            ThermalFrame(
                pixels=np.zeros((2, 2), dtype=np.uint16),
                timestamp_ns=1.5,
                units="raw_counts",
            )


if __name__ == "__main__":
    unittest.main()
