import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from driver.face_attribute import TemporalSunglassesGate


class TemporalSunglassesGateTests(unittest.TestCase):
    def test_clear_eyes_stabilize_as_visible(self):
        gate = TemporalSunglassesGate()
        first = gate.update(0.05)
        second = gate.update(0.04)

        self.assertEqual(first["status"], "checking")
        self.assertEqual(second["status"], "visible")
        self.assertFalse(second["sunglasses"])

    def test_sunglasses_require_consecutive_high_scores(self):
        gate = TemporalSunglassesGate()
        first = gate.update(0.95)
        second = gate.update(0.94)

        self.assertEqual(first["status"], "checking")
        self.assertEqual(second["status"], "sunglasses")
        self.assertTrue(second["sunglasses"])

    def test_removing_sunglasses_requires_stable_clear_scores(self):
        gate = TemporalSunglassesGate()
        gate.update(0.95)
        gate.update(0.95)
        self.assertTrue(gate.detected)

        result = None
        for _ in range(4):
            result = gate.update(0.03)

        self.assertFalse(result["sunglasses"])
        self.assertEqual(result["status"], "visible")

    def test_ambiguous_probability_does_not_force_clear(self):
        gate = TemporalSunglassesGate()
        gate.update(0.95)
        gate.update(0.95)

        result = gate.update(0.48)
        self.assertTrue(result["sunglasses"])
        self.assertEqual(result["status"], "sunglasses")


if __name__ == "__main__":
    unittest.main()
