import tomllib
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class DrowsinessConfigTests(unittest.TestCase):
    def test_sleep_and_drowsiness_timing_values_are_explicit(self):
        with (ROOT / "config" / "drowsiness.toml").open("rb") as config_file:
            config = tomllib.load(config_file)["drowsiness"]

        self.assertEqual(config["sleep_closed_seconds"], 3.0)
        self.assertEqual(config["sleep_max_observation_gap_seconds"], 0.75)
        self.assertEqual(config["perclos_window_seconds"], 10.0)
        self.assertEqual(config["perclos_min_coverage_seconds"], 6.0)
        self.assertEqual(config["perclos_threshold"], 0.25)
        self.assertEqual(config["drowsy_confirm_seconds"], 0.5)
        self.assertEqual(config["drowsy_recovery_seconds"], 0.4)
        self.assertEqual(config["head_turn_persist_seconds"], 0.5)
        self.assertEqual(config["head_turn_clear_seconds"], 0.25)
        self.assertEqual(config["head_turn_history_size"], 3)


if __name__ == "__main__":
    unittest.main()
