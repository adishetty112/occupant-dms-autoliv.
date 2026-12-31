import time
import json
from datetime import datetime
from enum import Enum
from pathlib import Path

DEFAULT_LOG_PATH = Path(__file__).resolve().parents[2] / "demo" / "alert_log.json"

# ─── Alert Levels ────────────────────────────────────────
class AlertLevel(Enum):
    NONE     = 0
    INFO     = 1   # just log it
    WARNING  = 2   # visual warning on dashboard
    ALERT    = 3   # distinct alert level
    CRITICAL = 4   # audio + visual + log

# ─── Alert Types ─────────────────────────────────────────
ALERT_RULES = {
    # Driver states
    "drowsy": {
        "level":   AlertLevel.WARNING,
        "message": "Driver appears drowsy",
        "action":  "visual_warning"
    },
    "sleeping": {
        "level":   AlertLevel.CRITICAL,
        "message": "Driver is sleeping!",
        "action":  "audio_visual_emergency"
    },
    "distracted": {
        "level":   AlertLevel.WARNING,
        "message": "Driver is distracted",
        "action":  "visual_warning"
    },
    "daydreaming_first": {
        "level":   AlertLevel.INFO,
        "message": "Daydreaming first occurrence: three beeps.",
        "action":  "audio_notification"
    },
    "daydreaming_second": {
        "level":   AlertLevel.INFO,
        "message": "Daydreaming second occurrence: louder beep.",
        "action":  "audio_notification"
    },
    "daydreaming_critical": {
        "level":   AlertLevel.CRITICAL,
        "message": "CRITICAL: Daydreaming detected for the third time.",
        "action":  "audio_visual_emergency"
    },
    "speed_distraction": {
        "level":   AlertLevel.ALERT,
        "message": "Sideways distraction above 40 km/h for more than 10 seconds",
        "action":  "visual_alert"
    },
    "phone_use": {
        "level":   AlertLevel.CRITICAL,
        "message": "Driver using phone!",
        "action":  "audio_visual_emergency"
    },

    # Occupant states
    "infant_alone": {
        "level":   AlertLevel.CRITICAL,
        "message": "Infant left alone in vehicle!",
        "action":  "audio_visual_emergency"
    },
    "seatbelt_off": {
        "level":   AlertLevel.WARNING,
        "message": "Occupant seatbelt not fastened",
        "action":  "visual_warning"
    },

    # Vital signs
    "high_hr": {
        "level":   AlertLevel.WARNING,
        "message": "Driver heart rate elevated",
        "action":  "visual_warning"
    },
    "low_hr": {
        "level":   AlertLevel.CRITICAL,
        "message": "Driver heart rate critically low!",
        "action":  "audio_visual_emergency"
    },
    "high_stress": {
        "level":   AlertLevel.WARNING,
        "message": "Driver stress level high",
        "action":  "visual_warning"
    },
    "abnormal_breathing": {
        "level":   AlertLevel.WARNING,
        "message": "Abnormal breathing rate detected",
        "action":  "visual_warning"
    },
}

# ─── Alert Engine ────────────────────────────────────────
class AlertEngine:
    def __init__(self, log_path=None):
        self.log_path      = Path(log_path) if log_path is not None else DEFAULT_LOG_PATH
        self.alert_history = []
        self.last_alerts   = {}   # cooldown tracker
        self.current_driver_state = "alert"
        self.COOLDOWN_SEC  = 5    # don't repeat same alert within 5s

        print("[AlertEngine] Initialized")

    def _is_on_cooldown(self, alert_type):
        """Prevent spamming same alert repeatedly."""
        if alert_type not in self.last_alerts:
            return False
        elapsed = time.time() - self.last_alerts[alert_type]
        return elapsed < self.COOLDOWN_SEC

    def _log_alert(self, alert_type, level, message):
        """Save alert to history and JSON log."""
        entry = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "type":      alert_type,
            "level":     level.name,
            "message":   message
        }
        self.alert_history.append(entry)
        self.last_alerts[alert_type] = time.time()

        # Write to JSON log
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("w", encoding="utf-8") as f:
                json.dump(self.alert_history, f, indent=2)
        except Exception as e:
            print(f"[AlertEngine] Log error: {e}")

        print(f"[ALERT] [{level.name}] {message}")
        return entry

    def process_driver_state(self, driver_info):
        """
        Process output from DriverMonitor.
        driver_info = {state, ear, perclos, yaw, pitch, alert}
        """
        state  = driver_info.get("state", "alert")
        self.current_driver_state = state
        alerts = []

        if state in ALERT_RULES and not self._is_on_cooldown(state):
            rule  = ALERT_RULES[state]
            entry = self._log_alert(state, rule["level"], rule["message"])
            alerts.append(entry)

        return alerts

    def process_daydreaming_event(self, event):
        """Log one daydreaming occurrence generated by DriverMonitor."""
        if not event:
            return []
        try:
            occurrence = int(event.get("occurrence", 0))
        except (TypeError, ValueError):
            return []
        if occurrence < 1:
            return []
        if occurrence == 1:
            alert_type = "daydreaming_first"
        elif occurrence == 2:
            alert_type = "daydreaming_second"
        else:
            alert_type = "daydreaming_critical"
        if self._is_on_cooldown(alert_type):
            return []
        rule = ALERT_RULES[alert_type]
        return [self._log_alert(alert_type, rule["level"], rule["message"])]

    def process_vitals(self, vitals_info):
        """
        Process output from RPPGMonitor.
        vitals_info = {bpm, breathing_rate, stress, signal_quality}
        """
        bpm      = vitals_info.get("bpm", 0)
        breath   = vitals_info.get("breathing_rate", 0)
        quality  = vitals_info.get("signal_quality", "weak")
        alerts   = []

        # Only process if signal is good
        if quality != "good":
            return alerts

        # Heart rate checks
        if bpm > 100 and not self._is_on_cooldown("high_hr"):
            rule  = ALERT_RULES["high_hr"]
            entry = self._log_alert("high_hr", rule["level"], rule["message"])
            alerts.append(entry)

        elif bpm < 50 and bpm > 0 and not self._is_on_cooldown("low_hr"):
            rule  = ALERT_RULES["low_hr"]
            entry = self._log_alert("low_hr", rule["level"], rule["message"])
            alerts.append(entry)

        # Breathing rate check (normal: 12-20 breaths/min)
        if breath > 0 and (breath < 8 or breath > 25):
            if not self._is_on_cooldown("abnormal_breathing"):
                rule  = ALERT_RULES["abnormal_breathing"]
                entry = self._log_alert(
                    "abnormal_breathing", rule["level"], rule["message"]
                )
                alerts.append(entry)

        # Do not trigger a physiological stress alert from BPM alone.
        # The current rPPG "stress" field is only a heart-rate band proxy;
        # validated stress estimation would require additional features such as
        # HRV and a separately validated signal-quality pipeline.

        return alerts

    def process_occupants(self, occupant_info):
        """
        Process output from OccupantDetector.
        occupant_info = {total_occupied, detections}
        """
        alerts     = []
        detections = occupant_info.get("detections", [])

        # Check for infant alone (no adult present)
        labels     = [d["label"] for d in detections]
        has_infant = "infant" in labels
        has_adult  = "adult"  in labels

        if has_infant and not has_adult:
            if not self._is_on_cooldown("infant_alone"):
                rule  = ALERT_RULES["infant_alone"]
                entry = self._log_alert(
                    "infant_alone", rule["level"], rule["message"]
                )
                alerts.append(entry)

        return alerts

    def get_history(self):
        """Return full alert history."""
        return self.alert_history

    def get_active_alerts(self):
        """Return recent alerts, prioritizing critical sleeping warnings."""
        now = time.time()
        active = []
        for alert_type, timestamp in self.last_alerts.items():
            # Drowsy/distraction warnings represent current states, not events
            # that should remain on screen for the full 10-second event TTL.
            if (
                alert_type in ("drowsy", "distracted", "speed_distraction")
                and self.current_driver_state != alert_type
            ):
                continue
            if now - timestamp < 10:
                rule = ALERT_RULES.get(alert_type, {})
                level = rule.get("level", AlertLevel.INFO)
                active.append({
                    "type": alert_type,
                    "message": rule.get("message", ""),
                    "level": level.name,
                    "_priority": level.value,
                    "_timestamp": timestamp,
                })

        # The demo HUD displays the first alert only. Always show a sleeping
        # CRITICAL warning ahead of older drowsy or unrelated warnings.
        active.sort(
            key=lambda item: (
                1 if item["type"] == "sleeping" else 0,
                item["_priority"],
                item["_timestamp"],
            ),
            reverse=True,
        )
        for item in active:
            item.pop("_priority", None)
            item.pop("_timestamp", None)
        return active


# ─── Quick Test ──────────────────────────────────────────
if __name__ == "__main__":
    engine = AlertEngine()

    # Simulate driver sleeping
    print("\n--- Testing Driver States ---")
    engine.process_driver_state({"state": "sleeping"})
    engine.process_driver_state({"state": "phone_use"})
    engine.process_driver_state({"state": "distracted"})

    # Simulate vitals
    print("\n--- Testing Vitals ---")
    engine.process_vitals({
        "bpm": 110,
        "breathing_rate": 28,
        "stress": "high",
        "signal_quality": "good"
    })

    # Simulate occupants
    print("\n--- Testing Occupants ---")
    engine.process_occupants({
        "total_occupied": 1,
        "detections": [{"label": "infant"}]
    })

    print("\n--- Alert History ---")
    for alert in engine.get_history():
        print(alert)