import sys
import time
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ui.camera_view import CameraViewSelector


class CameraViewSelectorTests(unittest.TestCase):
    def test_rgb_mode_does_not_initialize_thermal_hardware(self):
        factory = Mock(side_effect=AssertionError("thermal must be lazy"))
        selector = CameraViewSelector(thermal_factory=factory)
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        shown = selector.render(frame)
        self.assertEqual(shown.shape, frame.shape)
        factory.assert_not_called()
        self.assertEqual(selector.status()["camera_view_mode"], "rgb")
        selector.close()

    def test_both_mode_displays_rgb_and_thermal_in_one_preview(self):
        thermal = Mock()
        thermal.read.return_value = np.full((24, 32), 31.5, dtype=np.float32)
        selector = CameraViewSelector(poll_seconds=0.1, thermal_factory=lambda: thermal)
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        selector.set_mode("both")
        shown = selector.render(frame)
        deadline = time.monotonic() + 1.0
        while selector.status()["thermal_sensor_status"] != "available" and time.monotonic() < deadline:
            time.sleep(0.01)
        status = selector.status()
        self.assertEqual(shown.shape, frame.shape)
        self.assertEqual(status["thermal_sensor_status"], "available")
        self.assertEqual(status["thermal_presence_status"], "unclassified")
        self.assertEqual(status["thermal_min_c"], 31.5)
        selector.close()
        thermal.close.assert_called_once()

    def test_missing_sensor_reports_error_without_stopping_rgb_preview(self):
        selector = CameraViewSelector(
            thermal_factory=lambda: (_ for _ in ()).throw(RuntimeError("I2C unavailable"))
        )
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        selector.set_mode("thermal")
        shown = selector.render(frame)
        deadline = time.monotonic() + 1.0
        while selector.status()["thermal_sensor_status"] != "error" and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(shown.shape, frame.shape)
        self.assertEqual(selector.status()["thermal_sensor_status"], "error")
        selector.set_mode("rgb")
        self.assertEqual(selector.render(frame).shape, frame.shape)
        selector.close()

    def test_mouse_click_switches_preview_mode(self):
        selector = CameraViewSelector(thermal_factory=Mock())
        selector.on_mouse(1, 200, 80, 0, None)
        self.assertEqual(selector.mode, "thermal")
        selector.on_mouse(1, 350, 80, 0, None)
        self.assertEqual(selector.mode, "both")
        selector.on_mouse(1, 60, 80, 0, None)
        self.assertEqual(selector.mode, "rgb")
        selector.close()


if __name__ == "__main__":
    unittest.main()
