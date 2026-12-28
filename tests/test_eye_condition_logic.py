import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from driver.temporal_conditions import (
    EyeStateDebouncer,
    RollingClosedEyeRatio,
    SustainedConditionTimer,
    SustainedEyeClosureTimer,
)


class EyeStateDebouncerTests(unittest.TestCase):
    def test_single_closed_observation_does_not_change_state(self):
        gate = EyeStateDebouncer(closed_confirm_frames=2, open_confirm_frames=2)
        self.assertEqual(gate.update("closed", now=0.00), "uncertain")
        self.assertEqual(gate.update("open", now=0.03), "uncertain")

    def test_two_closed_observations_confirm_closure(self):
        gate = EyeStateDebouncer(closed_confirm_frames=2, open_confirm_frames=2)
        self.assertEqual(gate.update("closed", now=0.00), "uncertain")
        self.assertEqual(gate.update("closed", now=0.04), "closed")

    def test_reopening_requires_two_valid_observations(self):
        gate = EyeStateDebouncer(closed_confirm_frames=2, open_confirm_frames=2)
        gate.update("closed", now=0.00)
        gate.update("closed", now=0.04)
        self.assertEqual(gate.update("open", now=0.08), "closed")
        self.assertEqual(gate.update("open", now=0.12), "open")


class SustainedEyeClosureTimerTests(unittest.TestCase):
    def test_three_second_closure_triggers_sleeping(self):
        timer = SustainedEyeClosureTimer(required_seconds=3.0)
        for frame in range(91):
            timer.update(True, now=10.0 + frame / 30.0)
        self.assertFalse(timer.triggered(now=12.99))
        self.assertTrue(timer.triggered(now=13.0))

    def test_short_blink_does_not_trigger_and_resets(self):
        timer = SustainedEyeClosureTimer(required_seconds=3.0)
        timer.update(True, now=0.0)
        timer.update(True, now=0.10)
        timer.update(False, now=0.20)
        self.assertFalse(timer.triggered(now=5.0))
        self.assertEqual(timer.update(True, now=5.0), 0.0)

    def test_long_gap_between_observations_restarts_timer(self):
        timer = SustainedEyeClosureTimer(
            required_seconds=3.0,
            maximum_observation_gap_seconds=0.75,
        )
        timer.update(True, now=0.0)
        timer.update(True, now=1.0)  # long gap restarts at 1.0
        for frame in range(1, 7):
            timer.update(True, now=1.0 + frame * 0.5)
        self.assertFalse(timer.triggered(now=3.99))
        self.assertTrue(timer.triggered(now=4.0))

    def test_reopening_clears_sleep_timer(self):
        timer = SustainedEyeClosureTimer(required_seconds=3.0)
        timer.update(True, now=0.0)
        timer.update(True, now=2.0)
        timer.update(False, now=2.1)
        self.assertFalse(timer.triggered(now=4.0))


class RollingClosedEyeRatioTests(unittest.TestCase):
    def test_ratio_is_time_weighted_over_full_window(self):
        ratio = RollingClosedEyeRatio(
            window_seconds=30.0,
            minimum_coverage_seconds=25.0,
            maximum_sample_gap_seconds=1.1,
        )
        for second in range(31):
            state = "closed" if second < 10 else "open"
            ratio.update(state, now=float(second))
        self.assertAlmostEqual(ratio.value(now=30.0), 10.0 / 30.0, places=3)

    def test_ratio_waits_for_valid_coverage(self):
        ratio = RollingClosedEyeRatio(
            window_seconds=30.0,
            minimum_coverage_seconds=25.0,
            maximum_sample_gap_seconds=1.1,
        )
        for second in range(20):
            ratio.update("closed", now=float(second))
        self.assertIsNone(ratio.value(now=19.0))

    def test_uncertain_intervals_are_not_counted_as_open_or_closed(self):
        ratio = RollingClosedEyeRatio(
            window_seconds=10.0,
            minimum_coverage_seconds=5.0,
            maximum_sample_gap_seconds=1.1,
        )
        for second in range(11):
            state = "closed" if second < 5 else "uncertain"
            ratio.update(state, now=float(second))
        self.assertAlmostEqual(ratio.value(now=10.0), 1.0, places=3)


class SustainedConditionTimerTests(unittest.TestCase):
    def test_drowsiness_ratio_must_remain_high_for_confirmation_period(self):
        timer = SustainedConditionTimer(required_seconds=2.0)
        timer.update(True, now=0.0)
        timer.update(True, now=1.0)
        self.assertFalse(timer.triggered(now=1.99))
        self.assertTrue(timer.triggered(now=2.0))

    def test_drowsiness_timer_resets_when_ratio_recovers(self):
        timer = SustainedConditionTimer(required_seconds=2.0)
        timer.update(True, now=0.0)
        timer.update(True, now=1.0)
        timer.update(False, now=1.5)
        self.assertFalse(timer.triggered(now=5.0))


if __name__ == "__main__":
    unittest.main()
