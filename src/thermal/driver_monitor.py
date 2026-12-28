"""Thermal-camera driver monitor that emits the common DMS state schema.

Perception is provided by a thermal-specific ONNX model. Temporal state logic
is shared with the RGB monitor through driver.temporal_conditions. The RGB
DriverMonitor implementation is not imported or modified here.
"""
from __future__ import annotations

import time
import tomllib
from pathlib import Path
from typing import Any

import numpy as np

from driver.temporal_conditions import (
    EyeStateDebouncer,
    HeadTurnDebouncer,
    RollingClosedEyeRatio,
    SustainedConditionTimer,
    SustainedEyeClosureTimer,
    classify_drowsiness_eye_state,
)
from .frame import ThermalFrame
from .onnx_driver_model import ThermalOnnxDriverModel


def load_thermal_config() -> dict[str, Any]:
    """Load the thermal model settings plus the shared timing thresholds."""
    root = Path(__file__).resolve().parents[2]
    merged: dict[str, Any] = {
        "model_path": "models/thermal_driver_v1.onnx",
        "input_width": 224,
        "input_height": 224,
        "input_min": 0.0,
        "input_max": 255.0,
        "face_threshold": 0.50,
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
        "camera_index": 0,
        "camera_units": "grayscale",
    }

    thermal_path = root / "config" / "thermal.toml"
    if thermal_path.is_file():
        with thermal_path.open("rb") as handle:
            thermal = tomllib.load(handle)
        merged.update(thermal.get("model", {}))
        merged.update(thermal.get("preprocessing", {}))
        merged.update(thermal.get("thresholds", {}))
        merged.update(thermal.get("camera", {}))

    drowsiness_path = root / "config" / "drowsiness.toml"
    if drowsiness_path.is_file():
        with drowsiness_path.open("rb") as handle:
            drowsiness = tomllib.load(handle).get("drowsiness", {})
        for key in (
            "sleep_closed_seconds",
            "sleep_max_observation_gap_seconds",
            "perclos_window_seconds",
            "perclos_min_coverage_seconds",
            "perclos_max_sample_gap_seconds",
            "perclos_threshold",
            "drowsy_confirm_seconds",
            "drowsy_recovery_seconds",
            "head_turn_enter_degrees",
            "head_turn_exit_degrees",
            "head_turn_persist_seconds",
            "head_turn_clear_seconds",
            "head_turn_history_size",
            "head_pitch_enter_degrees",
            "head_pitch_exit_degrees",
        ):
            if key in drowsiness:
                merged[key] = drowsiness[key]
    return merged


class ThermalDriverMonitor:
    """Thermal inference backend with the same state keys as DriverMonitor."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        model: Any | None = None,
    ) -> None:
        self.config = dict(config or load_thermal_config())
        self.model = model
        self.model_error: str | None = None

        if self.model is None:
            root = Path(__file__).resolve().parents[2]
            model_path = Path(self.config.get("model_path", "models/thermal_driver_v1.onnx"))
            if not model_path.is_absolute():
                model_path = root / model_path
            try:
                self.model = ThermalOnnxDriverModel(
                    model_path,
                    input_width=int(self.config.get("input_width", 224)),
                    input_height=int(self.config.get("input_height", 224)),
                    value_min=self.config.get("input_min", 0.0),
                    value_max=self.config.get("input_max", 255.0),
                )
            except FileNotFoundError as exc:
                self.model_error = str(exc)
            except Exception as exc:
                self.model_error = str(exc)

        self._reset_temporal_state()

    def _reset_temporal_state(self) -> None:
        self.eye_filter = EyeStateDebouncer(
            closed_confirm_frames=1,
            open_confirm_frames=1,
            uncertain_hold_seconds=0.15,
        )
        self.drowsy_eye_filter = EyeStateDebouncer(
            closed_confirm_frames=1,
            open_confirm_frames=1,
            uncertain_hold_seconds=0.15,
        )
        self.sleep_timer = SustainedEyeClosureTimer(
            required_seconds=float(self.config.get("sleep_closed_seconds", 3.0)),
            maximum_observation_gap_seconds=float(
                self.config.get("sleep_max_observation_gap_seconds", 0.75)
            ),
        )
        self.closed_eye_ratio = RollingClosedEyeRatio(
            window_seconds=float(self.config.get("perclos_window_seconds", 10.0)),
            minimum_coverage_seconds=float(
                self.config.get("perclos_min_coverage_seconds", 6.0)
            ),
            maximum_sample_gap_seconds=float(
                self.config.get("perclos_max_sample_gap_seconds", 1.0)
            ),
        )
        self.drowsy_timer = SustainedConditionTimer(
            required_seconds=float(self.config.get("drowsy_confirm_seconds", 0.5))
        )
        self.drowsy_recovery_timer = SustainedConditionTimer(
            required_seconds=float(self.config.get("drowsy_recovery_seconds", 0.4))
        )
        self.head_turn_filter = HeadTurnDebouncer(
            enter_degrees=float(self.config.get("head_turn_enter_degrees", 25.0)),
            exit_degrees=float(self.config.get("head_turn_exit_degrees", 15.0)),
            persist_seconds=float(self.config.get("head_turn_persist_seconds", 0.5)),
            clear_seconds=float(self.config.get("head_turn_clear_seconds", 0.25)),
            history_size=int(self.config.get("head_turn_history_size", 3)),
            pitch_enter_degrees=float(
                self.config.get("head_pitch_enter_degrees", 20.0)
            ),
            pitch_exit_degrees=float(
                self.config.get("head_pitch_exit_degrees", 12.0)
            ),
        )

    def _unavailable(self, frame: ThermalFrame, status: str) -> tuple[np.ndarray, dict]:
        self._reset_temporal_state()
        state = {
            "state": "vision_unavailable",
            "modality": "thermal",
            "ear": None,
            "perclos": None,
            "closed_eye_ratio": None,
            "yaw": None,
            "pitch": None,
            "alert": None,
            "vision_status": status,
            "eyes_reliable": False,
            "eye_visibility": "unavailable",
            "eye_state": "uncertain",
            "phone_detected": None,
            "model_error": self.model_error,
        }
        return frame.pixels, state

    def _no_face(self, frame: ThermalFrame) -> tuple[np.ndarray, dict]:
        self._reset_temporal_state()
        state = {
            "state": "no_face",
            "modality": "thermal",
            "ear": None,
            "perclos": None,
            "closed_eye_ratio": None,
            "yaw": None,
            "pitch": None,
            "alert": None,
            "vision_status": "available",
            "eyes_reliable": False,
            "eye_visibility": "not_applicable",
            "eye_state": "uncertain",
            "phone_detected": None,
            "model_error": None,
        }
        return frame.pixels, state

    def analyze(
        self,
        frame: ThermalFrame,
        draw: bool = False,
    ) -> tuple[np.ndarray, dict]:
        """Analyze one thermal frame and return (original pixels, DMS state).

        The frame is never converted to RGB. `draw` is accepted for call-site
        compatibility; visualization is kept in the thermal demo.
        """
        del draw
        if not isinstance(frame, ThermalFrame):
            raise TypeError("ThermalDriverMonitor.analyze expects a ThermalFrame")

        if self.model is None:
            status = "model_missing" if "not found" in (self.model_error or "").lower() else "model_error"
            return self._unavailable(frame, status)

        try:
            prediction = self.model.predict(frame)
            face_probability = float(prediction["face_probability"])
            left_open = float(prediction["left_eye_open_probability"])
            right_open = float(prediction["right_eye_open_probability"])
            yaw = float(prediction["yaw_degrees"])
            pitch = float(prediction["pitch_degrees"])
            values = (face_probability, left_open, right_open, yaw, pitch)
            if not all(np.isfinite(value) for value in values):
                raise ValueError("Thermal prediction contains non-finite values")
            if not all(0.0 <= value <= 1.0 for value in (face_probability, left_open, right_open)):
                raise ValueError("Thermal probability outputs must be in [0, 1]")
            if abs(yaw) > 90.0 or abs(pitch) > 90.0:
                raise ValueError("Thermal yaw/pitch outputs must be within [-90, 90]")
        except Exception as exc:
            self.model_error = str(exc)
            return self._unavailable(frame, "model_error")

        if face_probability < float(self.config.get("face_threshold", 0.50)):
            return self._no_face(frame)

        now = frame.timestamp_ns / 1_000_000_000.0
        closed_probability = float(
            self.config.get("eye_closed_probability", 0.45)
        )
        open_probability = float(self.config.get("eye_open_probability", 0.60))
        raw_eye_state = classify_drowsiness_eye_state(
            left_open,
            right_open,
            None,
            None,
            closed_probability=closed_probability,
            open_probability=open_probability,
        )
        eye_state = self.eye_filter.update(raw_eye_state, now=now)
        drowsy_eye_state = self.drowsy_eye_filter.update(raw_eye_state, now=now)
        self.closed_eye_ratio.update(drowsy_eye_state, now=now)
        perclos = self.closed_eye_ratio.value(now=now)

        closed_duration = self.sleep_timer.update(eye_state == "closed", now=now)
        sleeping = self.sleep_timer.triggered(now=now)

        drowsy_condition = (
            perclos is not None
            and perclos >= float(self.config.get("perclos_threshold", 0.25))
        )
        drowsy_duration = self.drowsy_timer.update(drowsy_condition, now=now)
        open_duration = self.drowsy_recovery_timer.update(
            drowsy_eye_state == "open",
            now=now,
        )
        if self.drowsy_recovery_timer.triggered(now=now):
            self.drowsy_timer.reset()
        drowsy = self.drowsy_timer.triggered(now=now)

        head = self.head_turn_filter.update(
            yaw,
            now=now,
            pitch_degrees=pitch,
        )
        distracted = bool(head["active"])

        alert_message = None
        if sleeping:
            state = "sleeping"
            alert_message = "CRITICAL: Driver eyes closed continuously for 3 seconds!"
        elif drowsy:
            state = "drowsy"
            alert_message = "WARNING: Sustained thermal eye-closure ratio indicates drowsiness."
        elif distracted:
            state = "distracted"
            alert_message = "WARNING: Sustained thermal head-pose deviation detected."
        else:
            state = "alert"

        state_info = {
            "state": state,
            "modality": "thermal",
            "ear": None,
            "perclos": round(perclos, 3) if perclos is not None else None,
            "closed_eye_ratio": round(perclos, 3) if perclos is not None else None,
            "yaw": round(float(head["yaw"]), 2) if head["yaw"] is not None else None,
            "pitch": round(float(head["pitch"]), 2) if head["pitch"] is not None else None,
            "alert": alert_message,
            "vision_status": "available",
            "eyes_reliable": True,
            "eye_visibility": "thermal_model",
            "eye_state": eye_state,
            "raw_eye_state": raw_eye_state,
            "drowsy_eye_state": drowsy_eye_state,
            "left_eye_open_probability": left_open,
            "right_eye_open_probability": right_open,
            "face_probability": face_probability,
            "head_pose_calibrated": True,
            "head_turn_active": distracted,
            "head_turn_candidate_seconds": round(
                float(head["candidate_seconds"]), 2
            ),
            "eyes_closed_seconds": round(closed_duration, 2),
            "sleeping_threshold_seconds": self.sleep_timer.required_seconds,
            "sleeping_progress": min(
                1.0, closed_duration / self.sleep_timer.required_seconds
            ),
            "drowsy_condition_seconds": round(drowsy_duration, 2),
            "drowsy_threshold": float(self.config.get("perclos_threshold", 0.25)),
            "drowsy_window_seconds": float(
                self.config.get("perclos_window_seconds", 10.0)
            ),
            "drowsy_recovery_seconds": round(open_duration, 2),
            "phone_detected": None,
            "model_error": None,
        }
        return frame.pixels, state_info
