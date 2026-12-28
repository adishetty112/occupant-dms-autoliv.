import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from thermal.driver_monitor import ThermalDriverMonitor
from thermal.frame import ThermalFrame


class FakeThermalModel:
    def __init__(self, prediction=None, error=None):
        self.prediction = prediction or {
            "face_probability": 0.99,
            "left_eye_open_probability": 0.95,
            "right_eye_open_probability": 0.94,
            "yaw_degrees": 0.0,
            "pitch_degrees": 0.0,
        }
        self.error = error

    def predict(self, frame):
        if self.error:
            raise self.error
        return dict(self.prediction)


def make_frame(timestamp_seconds):
    return ThermalFrame(
        pixels=np.full((32, 32), 100, dtype=np.uint16),
        timestamp_ns=int(timestamp_seconds * 1_000_000_000),
        units="raw_counts",
        sensor_id="unit-test",
    )


TEST_CONFIG = {
    "input_min": 0,
    "input_max": 65535,
    "face_threshold": 0.5,
    "eye_closed_probability": 0.45,
    "eye_open_probability": 0.60,
    "sleep_closed_seconds": 3.0,
    "sleep_max_observation_gap_seconds": 0.75,
    "perclos_window_seconds": 10.0,
    "perclos_min_coverage_seconds": 6.0,
    "perclos_max_sample_gap_seconds": 1.0,
    "perclos_threshold": 0.25,
    "drowsy_confirm_seconds": 0.5,
    "drowsy_recovery_seconds": 0.4,
    "head_turn_enter_degrees": 25.0,
    "head_turn_exit_degrees": 15.0,
    "head_turn_persist_seconds": 0.5,
    "head_turn_clear_seconds": 0.25,
    "head_turn_history_size": 3,
    "head_pitch_enter_degrees": 20.0,
    "head_pitch_exit_degrees": 12.0,
}


class ThermalDriverMonitorTests(unittest.TestCase):
    def test_missing_model_fails_safe_as_vision_unavailable(self):
        monitor = ThermalDriverMonitor(config=TEST_CONFIG, model=None)
        _pixels, info = monitor.analyze(make_frame(1.0))
        self.assertEqual(info["state"], "vision_unavailable")
        self.assertFalse(info["eyes_reliable"])
        self.assertIn(info["vision_status"], ("model_missing", "model_error"))

    def test_clear_face_and_open_eyes_return_common_dms_state(self):
        monitor = ThermalDriverMonitor(
            config=TEST_CONFIG,
            model=FakeThermalModel(),
        )
        pixels, info = monitor.analyze(make_frame(1.0))

        self.assertEqual(pixels.shape, (32, 32))
        self.assertEqual(info["state"], "alert")
        self.assertEqual(info["modality"], "thermal")
        self.assertEqual(info["vision_status"], "available")
        self.assertIn("perclos", info)
        self.assertIn("yaw", info)
        self.assertIn("pitch", info)

    def test_low_face_probability_returns_no_face(self):
        prediction = dict(FakeThermalModel().prediction)
        prediction["face_probability"] = 0.1
        monitor = ThermalDriverMonitor(
            config=TEST_CONFIG,
            model=FakeThermalModel(prediction),
        )
        _pixels, info = monitor.analyze(make_frame(1.0))
        self.assertEqual(info["state"], "no_face")

    def test_three_seconds_of_closed_eyes_triggers_sleeping(self):
        prediction = {
            "face_probability": 0.99,
            "left_eye_open_probability": 0.10,
            "right_eye_open_probability": 0.12,
            "yaw_degrees": 0.0,
            "pitch_degrees": 0.0,
        }
        monitor = ThermalDriverMonitor(
            config=TEST_CONFIG,
            model=FakeThermalModel(prediction),
        )

        for timestamp in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0):
            _pixels, info = monitor.analyze(make_frame(timestamp))

        self.assertEqual(info["state"], "sleeping")
        self.assertGreaterEqual(info["eyes_closed_seconds"], 3.0)

    def test_model_exception_never_falls_back_to_alert(self):
        monitor = ThermalDriverMonitor(
            config=TEST_CONFIG,
            model=FakeThermalModel(error=RuntimeError("test inference failure")),
        )
        _pixels, info = monitor.analyze(make_frame(1.0))
        self.assertEqual(info["state"], "vision_unavailable")
        self.assertEqual(info["vision_status"], "model_error")
        self.assertFalse(info["eyes_reliable"])

    def test_thermal_head_pose_can_trigger_distraction(self):
        prediction = dict(FakeThermalModel().prediction)
        prediction["yaw_degrees"] = 30.0
        monitor = ThermalDriverMonitor(
            config=TEST_CONFIG,
            model=FakeThermalModel(prediction),
        )
        for timestamp in (1.0, 1.3, 1.6, 1.9):
            _pixels, info = monitor.analyze(make_frame(timestamp))
        self.assertEqual(info["state"], "distracted")


if __name__ == "__main__":
    unittest.main()
