import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from thermal.frame import ThermalFrame
from thermal.preprocessing import prepare_thermal_input


class ThermalPreprocessingTests(unittest.TestCase):
    def test_grayscale_input_has_nchw_shape_and_fixed_scaling(self):
        pixels = np.array([[0, 127, 255], [255, 127, 0]], dtype=np.uint8)
        frame = ThermalFrame(pixels, 10, "grayscale")

        tensor = prepare_thermal_input(
            frame, input_width=3, input_height=2
        )

        self.assertEqual(tensor.shape, (1, 1, 2, 3))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertAlmostEqual(float(tensor[0, 0, 0, 0]), 0.0)
        self.assertAlmostEqual(float(tensor[0, 0, 0, 1]), 127 / 255)
        self.assertAlmostEqual(float(tensor[0, 0, 0, 2]), 1.0)
        np.testing.assert_array_equal(frame.pixels, pixels)

    def test_radiometric_frame_requires_explicit_calibration(self):
        frame = ThermalFrame(
            np.array([[20.0, 25.0]], dtype=np.float32),
            10,
            "celsius",
        )
        with self.assertRaisesRegex(ValueError, "Explicit value_min"):
            prepare_thermal_input(frame)

    def test_16_bit_raw_counts_are_scaled_without_prior_8_bit_truncation(self):
        source = np.array([[0, 32768, 65535]], dtype=np.uint16)
        frame = ThermalFrame(source, 10, "raw_counts")

        tensor = prepare_thermal_input(
            frame,
            input_width=3,
            input_height=1,
            value_min=0,
            value_max=65535,
        )
        self.assertAlmostEqual(float(tensor[0, 0, 0, 1]), 32768 / 65535)
        self.assertEqual(frame.pixels.dtype, np.uint16)
        np.testing.assert_array_equal(frame.pixels, source)

    def test_rejects_invalid_normalization_range(self):
        frame = ThermalFrame(np.zeros((2, 2), dtype=np.uint8), 10, "grayscale")
        with self.assertRaisesRegex(ValueError, "value_max > value_min"):
            prepare_thermal_input(frame, value_min=10, value_max=10)


if __name__ == "__main__":
    unittest.main()
