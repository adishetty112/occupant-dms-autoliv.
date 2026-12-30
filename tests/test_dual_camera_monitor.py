import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fusion.dual_camera_monitor import DualCameraMonitor


class DualCameraMonitorTests(unittest.TestCase):
    def test_rgb_runs_when_thermal_is_not_installed(self):
        rgb = Mock()
        rgb.analyze.return_value = ("annotated", {"state": "alert", "vision_status": "available"})
        monitor = DualCameraMonitor(rgb_monitor=rgb)
        frame, info = monitor.analyze("rgb-frame")
        self.assertEqual(frame, "annotated")
        self.assertEqual(info["state"], "alert")
        self.assertEqual(info["fusion_mode"], "rgb_only")
        self.assertEqual(info["thermal_sensor_status"], "not_configured")

    def test_thermal_data_is_reported_without_claiming_presence(self):
        rgb = Mock()
        rgb.analyze.return_value = ("annotated", {"state": "drowsy"})
        thermal = Mock()
        thermal.read.return_value = __import__("numpy").full((24, 32), 31.5)
        monitor = DualCameraMonitor(rgb_monitor=rgb, thermal_source=thermal,
                                    thermal_poll_seconds=0.1)
        monitor._last_thermal_poll = 0.0
        _, info = monitor.analyze("rgb-frame")
        self.assertEqual(info["fusion_mode"], "rgb_plus_thermal")
        self.assertEqual(info["thermal_sensor_status"], "available")
        self.assertEqual(info["thermal_presence_status"], "unclassified")
        self.assertEqual(info["thermal_min_c"], 31.5)

    def test_thermal_failure_does_not_stop_rgb_monitor(self):
        rgb = Mock()
        rgb.analyze.return_value = ("annotated", {"state": "alert"})
        thermal = Mock()
        thermal.read.side_effect = RuntimeError("sensor disconnected")
        monitor = DualCameraMonitor(rgb_monitor=rgb, thermal_source=thermal)
        _, info = monitor.analyze("rgb-frame")
        self.assertEqual(info["state"], "alert")
        self.assertEqual(info["fusion_mode"], "rgb_only")
        self.assertEqual(info["thermal_sensor_status"], "error")


if __name__ == "__main__":
    unittest.main()
