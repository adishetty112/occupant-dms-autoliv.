import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alerts.alert_engine import AlertEngine


class AlertEngineConditionTests(unittest.TestCase):
    def test_driver_drowsiness_states_create_alerts(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = AlertEngine(Path(tmp) / "alerts.json")
            for state in ("drowsy", "sleeping", "distracted"):
                result = engine.process_driver_state({"state": state})
                self.assertEqual(len(result), 1)
                self.assertEqual(result[0]["type"], state)

    def test_speed_distraction_has_distinct_alert_severity(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = AlertEngine(Path(tmp) / "alerts.json")
            result = engine.process_driver_state({"state": "speed_distraction"})
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0]["type"], "speed_distraction")
            self.assertEqual(result[0]["level"], "ALERT")

    def test_speed_distraction_alert_clears_when_condition_ends(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = AlertEngine(Path(tmp) / "alerts.json")
            engine.process_driver_state({"state": "speed_distraction"})
            engine.process_driver_state({"state": "alert"})
            active = [item["type"] for item in engine.get_active_alerts()]
            self.assertNotIn("speed_distraction", active)

    def test_drowsy_alert_clears_immediately_when_state_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = AlertEngine(Path(tmp) / "alerts.json")
            engine.process_driver_state({"state": "drowsy"})
            self.assertIn("drowsy", [item["type"] for item in engine.get_active_alerts()])
            engine.process_driver_state({"state": "alert"})
            self.assertNotIn("drowsy", [item["type"] for item in engine.get_active_alerts()])

    def test_distraction_alert_clears_when_state_changes_to_drowsy(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = AlertEngine(Path(tmp) / "alerts.json")
            engine.process_driver_state({"state": "distracted"})
            engine.process_driver_state({"state": "drowsy"})
            active = [item["type"] for item in engine.get_active_alerts()]
            self.assertNotIn("distracted", active)
            self.assertIn("drowsy", active)

    def test_sleeping_critical_alert_is_first_in_active_alerts(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = AlertEngine(Path(tmp) / "alerts.json")
            engine.process_driver_state({"state": "drowsy"})
            engine.process_driver_state({"state": "sleeping"})
            active = engine.get_active_alerts()
            self.assertEqual([item["type"] for item in active], ["sleeping"])
            self.assertEqual(active[0]["level"], "CRITICAL")

    def test_daydreaming_first_and_second_events_are_info(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = AlertEngine(Path(tmp) / "alerts.json")
            first = engine.process_daydreaming_event({"occurrence": 1})
            second = engine.process_daydreaming_event({"occurrence": 2})
            self.assertEqual(first[0]["type"], "daydreaming_first")
            self.assertEqual(first[0]["level"], "INFO")
            self.assertEqual(second[0]["type"], "daydreaming_second")
            self.assertEqual(second[0]["level"], "INFO")

    def test_third_daydreaming_event_is_critical(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = AlertEngine(Path(tmp) / "alerts.json")
            result = engine.process_daydreaming_event({"occurrence": 3})
            self.assertEqual(result[0]["type"], "daydreaming_critical")
            self.assertEqual(result[0]["level"], "CRITICAL")
            active = engine.get_active_alerts()
            self.assertEqual(active[0]["level"], "CRITICAL")

    def test_invalid_daydreaming_event_is_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = AlertEngine(Path(tmp) / "alerts.json")
            self.assertEqual(engine.process_daydreaming_event(None), [])
            self.assertEqual(engine.process_daydreaming_event({"occurrence": "bad"}), [])

    def test_bpm_proxy_does_not_claim_physiological_stress(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = AlertEngine(Path(tmp) / "alerts.json")
            result = engine.process_vitals({
                "bpm": 115,
                "breathing_rate": 16,
                "stress": "high",
                "signal_quality": "good",
            })
            self.assertEqual([item["type"] for item in result], ["high_hr"])
            self.assertNotIn("high_stress", [item["type"] for item in result])


if __name__ == "__main__":
    unittest.main()
