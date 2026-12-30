import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from communication.safety_sender import SafetySender


class SafetySenderVisionFaultTests(unittest.TestCase):
    def test_sunglasses_are_transmitted_as_critical_vision_fault(self):
        payload = SafetySender.payload({
            "state": "vision_unavailable",
            "vision_status": "occluded",
            "sunglasses_probability": 0.93,
        })
        self.assertEqual(payload["level"], 2)
        self.assertEqual(payload["reason"], "vision_occluded")
        self.assertFalse(payload["vision_available"])
        self.assertEqual(payload["sunglasses_probability"], 0.93)

    def test_missing_model_is_not_reported_as_alert_level_zero(self):
        payload = SafetySender.payload({
            "state": "vision_unavailable",
            "vision_status": "model_missing",
        })
        self.assertEqual(payload["level"], 2)
        self.assertEqual(payload["reason"], "vision_model_missing")

    def test_checking_is_not_reported_as_clear(self):
        payload = SafetySender.payload({
            "state": "face_detected",
            "vision_status": "checking",
        })
        self.assertEqual(payload["level"], 1)
        self.assertFalse(payload["vision_available"])

    def test_clear_eyes_preserve_alert_level_zero(self):
        payload = SafetySender.payload({
            "state": "alert",
            "vision_status": "available",
        })
        self.assertEqual(payload["level"], 0)
        self.assertEqual(payload["reason"], "alert")
        self.assertTrue(payload["vision_available"])


if __name__ == "__main__":
    unittest.main()
