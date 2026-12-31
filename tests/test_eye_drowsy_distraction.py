import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from driver.temporal_conditions import (
    HeadTurnDebouncer,
    SustainedConditionTimer,
    SpeedGatedSidewaysDistraction,
    classify_drowsiness_eye_state,
)


class DrowsinessEyeClassificationTests(unittest.TestCase):
    def test_intermediate_closed_eye_scores_are_counted_for_drowsiness(self):
        state = classify_drowsiness_eye_state(
            0.34, 0.39, None, None,
            closed_probability=0.45,
            open_probability=0.60,
        )
        self.assertEqual(state, "closed")

    def test_one_confidently_open_eye_rejects_bilateral_closure(self):
        state = classify_drowsiness_eye_state(
            0.30, 0.72, 0.18, 0.19,
            closed_probability=0.45,
            open_probability=0.60,
        )
        self.assertEqual(state, "open")

    def test_ear_fallback_detects_bilateral_closure(self):
        state = classify_drowsiness_eye_state(
            None, None, 0.19, 0.20,
            ear_closed=0.25,
            ear_open=0.30,
        )
        self.assertEqual(state, "closed")

    def test_uncertain_model_scores_use_ear_fallback(self):
        state = classify_drowsiness_eye_state(
            0.50, 0.49, 0.18, 0.19,
            closed_probability=0.45,
            open_probability=0.60,
            ear_closed=0.25,
            ear_open=0.30,
        )
        self.assertEqual(state, "closed")


    def test_drowsiness_confirmation_timer_uses_short_response_delay(self):
        timer = SustainedConditionTimer(required_seconds=0.5)
        timer.update(True, now=0.0)
        self.assertFalse(timer.triggered(now=0.49))
        self.assertTrue(timer.triggered(now=0.5))

    def test_open_eye_recovery_timer_can_clear_stale_drowsiness(self):
        recovery = SustainedConditionTimer(required_seconds=0.4)
        recovery.update(True, now=1.0)
        self.assertFalse(recovery.triggered(now=1.39))
        self.assertTrue(recovery.triggered(now=1.41))


class SpeedGatedSidewaysDistractionTests(unittest.TestCase):
    def make_rule(self):
        return SpeedGatedSidewaysDistraction(
            speed_threshold_kmh=40.0,
            required_seconds=10.0,
            yaw_enter_degrees=25.0,
            yaw_exit_degrees=15.0,
            maximum_observation_gap_seconds=0.75,
        )

    def test_below_40_kmh_does_not_start_timer(self):
        result = self.make_rule().update(39.9, 35.0, now=0.0)
        self.assertFalse(result["active"])
        self.assertEqual(result["status"], "below_speed_threshold")

    def test_exactly_40_kmh_is_not_evaluated(self):
        result = self.make_rule().update(40.0, 35.0, now=0.0)
        self.assertFalse(result["active"])
        self.assertEqual(result["status"], "threshold_boundary_unspecified")

    def test_above_40_requires_strictly_more_than_10_seconds(self):
        rule = self.make_rule()
        rule.update(40.1, 30.0, now=0.0)
        at_ten = None
        for frame_index in range(1, 21):
            at_ten = rule.update(40.1, 30.0, now=frame_index * 0.5)
        after_ten = rule.update(40.1, 30.0, now=10.01)
        self.assertFalse(at_ten["active"])
        self.assertTrue(after_ten["active"])
        self.assertEqual(after_ten["status"], "alert")

    def test_pitch_or_looking_down_alone_is_not_sideways_yaw(self):
        result = self.make_rule().update(60.0, 10.0, now=0.0)
        self.assertFalse(result["active"])
        self.assertEqual(result["status"], "monitoring")

    def test_returning_forward_resets_timer(self):
        rule = self.make_rule()
        rule.update(60.0, 30.0, now=0.0)
        rule.update(60.0, 30.0, now=8.0)
        cleared = rule.update(60.0, 10.0, now=8.1)
        self.assertFalse(cleared["active"])
        self.assertEqual(cleared["status"], "sideways_cleared")
        restarted = rule.update(60.0, 30.0, now=8.2)
        self.assertEqual(restarted["elapsed_seconds"], 0.0)

    def test_missing_speed_resets_timer(self):
        rule = self.make_rule()
        rule.update(60.0, 30.0, now=0.0)
        result = rule.update(None, 30.0, now=5.0)
        self.assertFalse(result["active"])
        self.assertEqual(result["status"], "speed_unavailable")
        restarted = rule.update(60.0, 30.0, now=5.1)
        self.assertEqual(restarted["elapsed_seconds"], 0.0)

    def test_long_frame_gap_restarts_timing(self):
        rule = self.make_rule()
        rule.update(60.0, 30.0, now=0.0)
        result = rule.update(60.0, 30.0, now=2.0)
        self.assertEqual(result["elapsed_seconds"], 0.0)
        self.assertFalse(result["active"])


class HeadDistractionDebouncerTests(unittest.TestCase):
    def make_filter(self):
        return HeadTurnDebouncer(
            enter_degrees=25.0,
            exit_degrees=15.0,
            persist_seconds=0.5,
            clear_seconds=0.25,
            history_size=3,
            pitch_enter_degrees=20.0,
            pitch_exit_degrees=12.0,
        )

    def test_sustained_sideways_head_turn_triggers_distraction(self):
        gate = self.make_filter()
        gate.update(28.0, now=0.0, pitch_degrees=0.0)
        result = gate.update(28.0, now=0.5, pitch_degrees=0.0)
        self.assertTrue(result["active"])

    def test_sustained_looking_down_or_up_triggers_distraction(self):
        gate = self.make_filter()
        gate.update(0.0, now=0.0, pitch_degrees=23.0)
        result = gate.update(0.0, now=0.5, pitch_degrees=23.0)
        self.assertTrue(result["active"])

    def test_head_pose_must_return_to_neutral_to_clear_distraction(self):
        gate = self.make_filter()
        for timestamp in (0.0, 0.5):
            result = gate.update(0.0, now=timestamp, pitch_degrees=24.0)
        self.assertTrue(result["active"])

        for timestamp in (0.6, 0.7, 0.8, 1.0):
            result = gate.update(0.0, now=timestamp, pitch_degrees=0.0)
        self.assertFalse(result["active"])


if __name__ == "__main__":
    unittest.main()
