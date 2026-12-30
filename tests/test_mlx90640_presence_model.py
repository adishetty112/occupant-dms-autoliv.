import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from mlx90640_presence_model import MLX90640PresenceNet


class MLX90640PresenceModelTests(unittest.TestCase):
    def test_forward_shape_for_native_sensor_frame(self):
        model = MLX90640PresenceNet().eval()
        with torch.inference_mode():
            output = model(torch.zeros(2, 1, 24, 32))
        self.assertEqual(tuple(output.shape), (2, 2))

    def test_rejects_upsampled_or_wrong_channel_input(self):
        model = MLX90640PresenceNet()
        with self.assertRaisesRegex(ValueError, "Expected MLX90640 input"):
            model(torch.zeros(1, 3, 192, 256))


if __name__ == "__main__":
    unittest.main()
