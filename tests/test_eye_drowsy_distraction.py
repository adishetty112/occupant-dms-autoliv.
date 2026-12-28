import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from driver.temporal_conditions import (
    HeadTurnDebouncer,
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


class HeadDistractionDebouncerTests(unittest.TestCase):
    def make_filter(self):
        return HeadTurnDebouncer(
            enter_degrees=25.0,
            exit_degrees=15.0,
            persist_seconds=1.0,
            clear_seconds=0.5,
            history_size=3,
            pitch_enter_degrees=20.0,
            pitch_exit_degrees=12.0,
        )

    def test_sustained_sideways_head_turn_triggers_distraction(self):
        gate = self.make_filter()
        gate.update(28.0, now=0.0, pitch_degrees=0.0)
        gate.update(28.0, now=0.5, pitch_degrees=0.0)
        result = gate.update(28.0, now=1.0, pitch_degrees=0.0)
        self.assertTrue(result["active"])

    def test_sustained_looking_down_or_up_triggers_distraction(self):
        gate = self.make_filter()
        gate.update(0.0, now=0.0, pitch_degrees=23.0)
        gate.update(0.0, now=0.5, pitch_degrees=23.0)
        result = gate.update(0.0, now=1.0, pitch_degrees=23.0)
        self.assertTrue(result["active"])

    def test_head_pose_must_return_to_neutral_to_clear_distraction(self):
        gate = self.make_filter()
        for timestamp in (0.0, 0.5, 1.0):
            result = gate.update(0.0, now=timestamp, pitch_degrees=24.0)
        self.assertTrue(result["active"])

        for timestamp in (1.1, 1.2, 1.3, 1.8):
            result = gate.update(0.0, now=timestamp, pitch_degrees=0.0)
        self.assertFalse(result["active"])


if __name__ == "__main__":
    unittest.main()
