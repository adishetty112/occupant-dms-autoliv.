import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from driver.daydreaming import (
    DaydreamingEscalator,
    DaydreamingMonitor,
    FaceStabilityGate,
    PoseStabilityGate,
    estimate_eye_gaze,
)


def centered_landmarks():
    points = [SimpleNamespace(x=0.5, y=0.5) for _ in range(478)]
    points[1] = SimpleNamespace(x=0.50, y=0.50)
    points[234] = SimpleNamespace(x=0.25, y=0.50)
    points[454] = SimpleNamespace(x=0.75, y=0.50)
    points[33] = SimpleNamespace(x=0.30, y=0.40)
    points[133] = SimpleNamespace(x=0.40, y=0.40)
    points[159] = SimpleNamespace(x=0.35, y=0.38)
    points[145] = SimpleNamespace(x=0.35, y=0.42)
    points[468] = SimpleNamespace(x=0.35, y=0.40)
    points[263] = SimpleNamespace(x=0.60, y=0.40)
    points[362] = SimpleNamespace(x=0.70, y=0.40)
    points[386] = SimpleNamespace(x=0.65, y=0.38)
    points[374] = SimpleNamespace(x=0.65, y=0.42)
    points[473] = SimpleNamespace(x=0.65, y=0.40)
    return points


class EyeGazeTests(unittest.TestCase):
    def test_centered_iris_in_both_eyes_is_straight(self):
        gaze = estimate_eye_gaze(centered_landmarks())
        self.assertIsNotNone(gaze)
        self.assertTrue(gaze["centered"])
        self.assertAlmostEqual(gaze["horizontal"], 0.5)
        self.assertAlmostEqual(gaze["vertical"], 0.5)

    def test_off_center_iris_is_not_straight(self):
        landmarks = centered_landmarks()
        landmarks[468] = SimpleNamespace(x=0.39, y=0.40)
        landmarks[473] = SimpleNamespace(x=0.69, y=0.40)
        gaze = estimate_eye_gaze(landmarks)
        self.assertIsNotNone(gaze)
        self.assertFalse(gaze["centered"])

    def test_missing_refined_iris_points_are_unavailable(self):
        self.assertIsNone(estimate_eye_gaze(centered_landmarks()[:468]))

    def test_closed_eye_geometry_is_not_reported_as_gaze(self):
        landmarks = centered_landmarks()
        landmarks[145] = SimpleNamespace(x=0.35, y=0.381)
        landmarks[374] = SimpleNamespace(x=0.65, y=0.381)
        self.assertIsNone(estimate_eye_gaze(landmarks))


class PoseStabilityTests(unittest.TestCase):
    def test_pose_must_be_stable_for_full_window(self):
        gate = PoseStabilityGate(window_seconds=0.5)
        self.assertFalse(gate.update(0.0, 0.0, calibrated=True, now=0.0))
        self.assertFalse(gate.update(1.0, 0.5, calibrated=True, now=0.25))
        self.assertTrue(gate.update(0.5, 0.2, calibrated=True, now=0.5))

    def test_pose_motion_resets_stability_window(self):
        gate = PoseStabilityGate(window_seconds=0.5, max_yaw_span_degrees=3.0)
        gate.update(0.0, 0.0, calibrated=True, now=0.0)
        gate.update(1.0, 0.5, calibrated=True, now=0.25)
        self.assertFalse(gate.update(8.0, 0.0, calibrated=True, now=0.5))
        self.assertFalse(gate.update(8.0, 0.0, calibrated=True, now=1.0))


class FaceStabilityTests(unittest.TestCase):
    def test_face_centre_and_scale_must_remain_stable(self):
        gate = FaceStabilityGate(window_seconds=0.5)
        landmarks = centered_landmarks()
        self.assertFalse(gate.update(landmarks, face_valid=True, now=0.0))
        self.assertFalse(gate.update(landmarks, face_valid=True, now=0.25))
        self.assertTrue(gate.update(landmarks, face_valid=True, now=0.5))

        moved = centered_landmarks()
        moved[1] = SimpleNamespace(x=0.55, y=0.50)
        self.assertFalse(gate.update(moved, face_valid=True, now=0.6))


class DaydreamingDiagnosticsTests(unittest.TestCase):
    def test_reports_head_calibration_as_block_reason(self):
        monitor = DaydreamingMonitor()
        result = monitor.update(
            centered_landmarks(),
            face_valid=True,
            head_pose_calibrated=False,
            yaw=None,
            pitch=None,
            eye_state="open",
            now=0.0,
        )
        self.assertEqual(result["daydreaming_block_reason"], "HEAD_POSE_CALIBRATING")
        self.assertFalse(result["pose_stable"])

    def test_exposes_individual_iris_positions_when_gaze_is_valid(self):
        monitor = DaydreamingMonitor({"daydream_pose_stability_seconds": 0.5})
        landmarks = centered_landmarks()
        result = None
        for timestamp in (0.0, 0.25, 0.5):
            result = monitor.update(
                landmarks,
                face_valid=True,
                head_pose_calibrated=True,
                yaw=0.0,
                pitch=0.0,
                eye_state="open",
                now=timestamp,
            )
        self.assertEqual(result["daydreaming_block_reason"], "READY")
        self.assertAlmostEqual(result["eye_gaze_left_horizontal"], 0.5)
        self.assertAlmostEqual(result["eye_gaze_right_horizontal"], 0.5)

    def test_reports_off_centre_gaze_as_block_reason(self):
        monitor = DaydreamingMonitor({"daydream_pose_stability_seconds": 0.5})
        centred = centered_landmarks()
        for timestamp in (0.0, 0.25, 0.5):
            monitor.update(
                centred,
                face_valid=True,
                head_pose_calibrated=True,
                yaw=0.0,
                pitch=0.0,
                eye_state="open",
                now=timestamp,
            )
        off_centre = centered_landmarks()
        off_centre[468] = SimpleNamespace(x=0.39, y=0.40)
        off_centre[473] = SimpleNamespace(x=0.69, y=0.40)
        result = monitor.update(
            off_centre,
            face_valid=True,
            head_pose_calibrated=True,
            yaw=0.0,
            pitch=0.0,
            eye_state="open",
            now=0.6,
        )
        self.assertEqual(result["daydreaming_block_reason"], "GAZE_OFF_CENTER")

class DaydreamingEscalationTests(unittest.TestCase):
    def test_first_event_occurs_only_after_more_than_ten_seconds(self):
        gate = DaydreamingEscalator(required_seconds=10.0, rearm_seconds=2.0)
        self.assertIsNone(gate.update(True, now=0.0))
        self.assertIsNone(gate.update(True, now=10.0))
        event = gate.update(True, now=10.01)
        self.assertEqual(event["occurrence"], 1)
        self.assertEqual(event["action"], "three_beeps")
        self.assertEqual(event["severity"], "INFO")

    def test_second_event_is_louder_beep_and_third_is_critical(self):
        gate = DaydreamingEscalator(required_seconds=10.0, rearm_seconds=2.0)
        gate.update(True, now=0.0)
        self.assertEqual(gate.update(True, now=10.01)["occurrence"], 1)
        gate.update(False, now=10.1)
        gate.update(False, now=12.11)
        gate.update(True, now=13.0)
        second = gate.update(True, now=23.01)
        self.assertEqual(second["occurrence"], 2)
        self.assertEqual(second["action"], "louder_beep")
        self.assertEqual(second["severity"], "INFO")
        gate.update(False, now=23.1)
        gate.update(False, now=25.11)
        gate.update(True, now=26.0)
        third = gate.update(True, now=36.01)
        self.assertEqual(third["occurrence"], 3)
        self.assertEqual(third["action"], "critical")
        self.assertEqual(third["severity"], "CRITICAL")

    def test_one_continuous_episode_emits_only_one_event(self):
        gate = DaydreamingEscalator(required_seconds=10.0)
        gate.update(True, now=0.0)
        self.assertIsNotNone(gate.update(True, now=10.1))
        self.assertIsNone(gate.update(True, now=15.0))
        self.assertEqual(gate.occurrence_count, 1)

    def test_off_centre_iris_resets_even_when_eye_state_is_uncertain(self):
        monitor = DaydreamingMonitor({"daydream_pose_stability_seconds": 0.5})
        centred = centered_landmarks()
        monitor.update(centred, face_valid=True, head_pose_calibrated=True,
                       yaw=0.0, pitch=0.0, eye_state="open", now=0.0)
        monitor.update(centred, face_valid=True, head_pose_calibrated=True,
                       yaw=0.0, pitch=0.0, eye_state="open", now=0.25)
        monitor.update(centred, face_valid=True, head_pose_calibrated=True,
                       yaw=0.0, pitch=0.0, eye_state="open", now=0.5)
        off_centre = centered_landmarks()
        off_centre[468] = SimpleNamespace(x=0.39, y=0.40)
        off_centre[473] = SimpleNamespace(x=0.69, y=0.40)
        result = monitor.update(
            off_centre, face_valid=True, head_pose_calibrated=True,
            yaw=0.0, pitch=0.0, eye_state="uncertain", now=0.6,
        )
        self.assertFalse(result["eyes_straight"])
        self.assertFalse(result["daydreaming_active"])

    def test_session_reset_clears_occurrence_count(self):
        gate = DaydreamingEscalator(required_seconds=1.0)
        gate.update(True, now=0.0)
        gate.update(True, now=1.1)
        gate.reset_session()
        self.assertEqual(gate.occurrence_count, 0)
        self.assertFalse(gate.latched)

    def test_monitor_requires_centered_gaze_and_stable_head(self):
        monitor = DaydreamingMonitor({
            "daydream_pose_stability_seconds": 0.5,
            "daydreaming_seconds": 1.0,
        })
        landmarks = centered_landmarks()
        first = monitor.update(
            landmarks, face_valid=True, head_pose_calibrated=True,
            yaw=0.0, pitch=0.0, eye_state="open", now=0.0,
        )
        self.assertFalse(first["daydreaming_active"])
        middle = monitor.update(
            landmarks, face_valid=True, head_pose_calibrated=True,
            yaw=0.0, pitch=0.0, eye_state="open", now=0.25,
        )
        self.assertFalse(middle["daydreaming_active"])
        stable = monitor.update(
            landmarks, face_valid=True, head_pose_calibrated=True,
            yaw=0.0, pitch=0.0, eye_state="open", now=0.5,
        )
        self.assertTrue(stable["daydreaming_active"])

        off_center = centered_landmarks()
        off_center[468] = SimpleNamespace(x=0.39, y=0.40)
        off_center[473] = SimpleNamespace(x=0.69, y=0.40)
        result = monitor.update(
            off_center, face_valid=True, head_pose_calibrated=True,
            yaw=0.0, pitch=0.0, eye_state="open", now=0.6,
        )
        self.assertFalse(result["daydreaming_active"])


if __name__ == "__main__":
    unittest.main()
