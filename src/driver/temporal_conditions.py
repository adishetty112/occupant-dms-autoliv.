"""Time-based filters for eye closure, drowsiness and head-turn signals."""
from __future__ import annotations

import time
from math import isfinite
from collections import deque
from statistics import median


def classify_drowsiness_eye_state(
    left_open_probability,
    right_open_probability,
    left_ear,
    right_ear,
    closed_probability=0.45,
    open_probability=0.60,
    ear_closed=0.25,
    ear_open=0.30,
):
    """Classify drowsiness eye closure independently of the sleep classifier.

    Intermediate model scores are handled by a wider drowsiness-only band;
    EAR is used when the learned scores are ambiguous or unavailable.
    """
    probabilities = (left_open_probability, right_open_probability)
    if all(value is not None and isfinite(float(value)) for value in probabilities):
        left_score, right_score = map(float, probabilities)
        if left_score <= closed_probability and right_score <= closed_probability:
            return "closed"
        if max(left_score, right_score) >= open_probability:
            return "open"

    ears = (left_ear, right_ear)
    if all(value is not None and isfinite(float(value)) for value in ears):
        left_value, right_value = map(float, ears)
        if left_value <= ear_closed and right_value <= ear_closed:
            return "closed"
        if left_value >= ear_open and right_value >= ear_open:
            return "open"
    return "uncertain"


class EyeStateDebouncer:
    """Suppress single-frame open/closed eye classification noise."""

    def __init__(
        self,
        closed_confirm_frames: int = 2,
        open_confirm_frames: int = 2,
        uncertain_hold_seconds: float = 0.12,
    ):
        self.closed_confirm_frames = max(1, int(closed_confirm_frames))
        self.open_confirm_frames = max(1, int(open_confirm_frames))
        self.uncertain_hold_seconds = max(0.0, float(uncertain_hold_seconds))
        self.state = "uncertain"
        self.candidate = None
        self.candidate_count = 0
        self.last_certain_at = None

    def reset(self):
        self.state = "uncertain"
        self.candidate = None
        self.candidate_count = 0
        self.last_certain_at = None

    def update(self, raw_state: str, now: float | None = None) -> str:
        current = time.monotonic() if now is None else float(now)

        if raw_state not in ("open", "closed"):
            if (
                self.last_certain_at is None
                or current - self.last_certain_at > self.uncertain_hold_seconds
            ):
                self.state = "uncertain"
                self.candidate = None
                self.candidate_count = 0
            return self.state

        self.last_certain_at = current
        if raw_state == self.state:
            self.candidate = None
            self.candidate_count = 0
            return self.state

        if raw_state == self.candidate:
            self.candidate_count += 1
        else:
            self.candidate = raw_state
            self.candidate_count = 1

        required = (
            self.closed_confirm_frames if raw_state == "closed"
            else self.open_confirm_frames
        )
        if self.candidate_count >= required:
            self.state = raw_state
            self.candidate = None
            self.candidate_count = 0
        return self.state


class SustainedEyeClosureTimer:
    """Trigger after continuous closure supported by regularly arriving frames."""

    def __init__(
        self,
        required_seconds: float = 3.0,
        maximum_observation_gap_seconds: float = 0.75,
    ):
        if required_seconds <= 0 or maximum_observation_gap_seconds <= 0:
            raise ValueError("Timer durations must be positive")
        self.required_seconds = float(required_seconds)
        self.maximum_observation_gap_seconds = float(maximum_observation_gap_seconds)
        self.started_at = None
        self.last_observed_at = None

    def reset(self):
        self.started_at = None
        self.last_observed_at = None

    def update(self, eyes_closed: bool, now: float | None = None) -> float:
        current = time.monotonic() if now is None else float(now)
        if not eyes_closed:
            self.reset()
            return 0.0

        # A long processing/camera gap means closure was not continuously
        # observed. Restart timing rather than assuming the eyes stayed shut.
        if (
            self.started_at is None
            or self.last_observed_at is None
            or current - self.last_observed_at > self.maximum_observation_gap_seconds
        ):
            self.started_at = current

        self.last_observed_at = current
        return max(0.0, current - self.started_at)

    def triggered(self, now: float | None = None) -> bool:
        current = time.monotonic() if now is None else float(now)
        return (
            self.started_at is not None
            and self.last_observed_at is not None
            and current - self.started_at >= self.required_seconds
            and current - self.last_observed_at <= self.maximum_observation_gap_seconds
        )


class RollingClosedEyeRatio:
    """Time-weighted closed-eye ratio, excluding uncertain and missing intervals."""

    def __init__(
        self,
        window_seconds: float = 30.0,
        minimum_coverage_seconds: float = 25.0,
        maximum_sample_gap_seconds: float = 1.0,
    ):
        if window_seconds <= 0 or minimum_coverage_seconds <= 0:
            raise ValueError("Window and minimum coverage must be positive")
        if minimum_coverage_seconds > window_seconds:
            raise ValueError("Minimum coverage cannot exceed the window")
        self.window_seconds = float(window_seconds)
        self.minimum_coverage_seconds = float(minimum_coverage_seconds)
        self.maximum_sample_gap_seconds = float(maximum_sample_gap_seconds)
        self.samples = deque()

    def reset(self):
        self.samples.clear()

    def update(self, eye_state: str, now: float | None = None):
        current = time.monotonic() if now is None else float(now)
        normalized = eye_state if eye_state in ("open", "closed") else "uncertain"
        if self.samples and current <= self.samples[-1][0]:
            # Ignore duplicate/out-of-order timestamps rather than corrupting
            # elapsed-time weighting.
            return
        self.samples.append((current, normalized))
        cutoff = current - self.window_seconds
        # Keep one sample before the cutoff so its state can describe the
        # portion of an interval that overlaps the rolling window.
        while len(self.samples) > 2 and self.samples[1][0] <= cutoff:
            self.samples.popleft()

    def value(self, now: float | None = None) -> float | None:
        current = time.monotonic() if now is None else float(now)
        if len(self.samples) < 2:
            return None

        cutoff = current - self.window_seconds
        covered_seconds = 0.0
        closed_seconds = 0.0
        items = list(self.samples)

        for index, (sample_time, state) in enumerate(items):
            next_time = items[index + 1][0] if index + 1 < len(items) else current
            gap = next_time - sample_time
            if gap <= 0 or gap > self.maximum_sample_gap_seconds:
                continue

            interval_start = max(sample_time, cutoff)
            interval_end = min(next_time, current)
            duration = max(0.0, interval_end - interval_start)
            if duration <= 0 or state == "uncertain":
                continue

            covered_seconds += duration
            if state == "closed":
                closed_seconds += duration

        if covered_seconds < self.minimum_coverage_seconds:
            return None
        return min(1.0, max(0.0, closed_seconds / covered_seconds))


class SustainedConditionTimer:
    """Require a condition to stay true for a duration before raising it."""

    def __init__(self, required_seconds: float = 2.0):
        if required_seconds <= 0:
            raise ValueError("required_seconds must be positive")
        self.required_seconds = float(required_seconds)
        self.started_at = None

    def reset(self):
        self.started_at = None

    def update(self, condition: bool, now: float | None = None) -> float:
        current = time.monotonic() if now is None else float(now)
        if not condition:
            self.reset()
            return 0.0
        if self.started_at is None:
            self.started_at = current
        return max(0.0, current - self.started_at)

    def triggered(self, now: float | None = None) -> bool:
        current = time.monotonic() if now is None else float(now)
        return (
            self.started_at is not None
            and current - self.started_at >= self.required_seconds
        )


class HeadTurnDebouncer:
    """Detect sustained head-away motion on both yaw and pitch axes."""

    def __init__(
        self,
        enter_degrees: float = 25.0,
        exit_degrees: float = 15.0,
        persist_seconds: float = 0.5,
        clear_seconds: float = 0.25,
        history_size: int = 3,
        missing_timeout_seconds: float = 0.5,
        pitch_enter_degrees: float = 20.0,
        pitch_exit_degrees: float = 12.0,
    ):
        if not 0 <= exit_degrees < enter_degrees:
            raise ValueError("Require 0 <= exit_degrees < enter_degrees")
        if not 0 <= pitch_exit_degrees < pitch_enter_degrees:
            raise ValueError("Require 0 <= pitch_exit_degrees < pitch_enter_degrees")
        if persist_seconds <= 0 or clear_seconds < 0 or missing_timeout_seconds <= 0:
            raise ValueError("Invalid head-turn timing configuration")
        self.enter_degrees = float(enter_degrees)
        self.exit_degrees = float(exit_degrees)
        self.pitch_enter_degrees = float(pitch_enter_degrees)
        self.pitch_exit_degrees = float(pitch_exit_degrees)
        self.persist_seconds = float(persist_seconds)
        self.clear_seconds = float(clear_seconds)
        self.missing_timeout_seconds = float(missing_timeout_seconds)
        self.history = deque(maxlen=max(3, int(history_size)))
        self.pitch_history = deque(maxlen=max(3, int(history_size)))
        self.candidate_since = None
        self.clear_since = None
        self.last_valid_at = None
        self.active = False
        self.smoothed_yaw = None
        self.smoothed_pitch = None

    def reset(self):
        self.history.clear()
        self.pitch_history.clear()
        self.candidate_since = None
        self.clear_since = None
        self.last_valid_at = None
        self.active = False
        self.smoothed_yaw = None
        self.smoothed_pitch = None

    def update(
        self,
        yaw_degrees: float | None,
        now: float | None = None,
        pitch_degrees: float | None = None,
    ) -> dict:
        current = time.monotonic() if now is None else float(now)

        if yaw_degrees is None and pitch_degrees is None:
            if self.last_valid_at is not None and (
                current - self.last_valid_at > self.missing_timeout_seconds
            ):
                self.reset()
            return {
                "active": self.active,
                "yaw": self.smoothed_yaw,
                "pitch": self.smoothed_pitch,
                "candidate_seconds": 0.0,
            }

        self.last_valid_at = current
        if yaw_degrees is not None:
            self.history.append(float(yaw_degrees))
            self.smoothed_yaw = float(median(self.history))
        if pitch_degrees is not None:
            self.pitch_history.append(float(pitch_degrees))
            self.smoothed_pitch = float(median(self.pitch_history))

        yaw_outside_enter = (
            self.smoothed_yaw is not None
            and abs(self.smoothed_yaw) >= self.enter_degrees
        )
        pitch_outside_enter = (
            self.smoothed_pitch is not None
            and abs(self.smoothed_pitch) >= self.pitch_enter_degrees
        )
        yaw_within_exit = (
            self.smoothed_yaw is None
            or abs(self.smoothed_yaw) <= self.exit_degrees
        )
        pitch_within_exit = (
            self.smoothed_pitch is None
            or abs(self.smoothed_pitch) <= self.pitch_exit_degrees
        )

        if not self.active:
            if yaw_outside_enter or pitch_outside_enter:
                if self.candidate_since is None:
                    self.candidate_since = current
                elif current - self.candidate_since >= self.persist_seconds:
                    self.active = True
                    self.clear_since = None
            else:
                self.candidate_since = None
        else:
            if yaw_within_exit and pitch_within_exit:
                if self.clear_since is None:
                    self.clear_since = current
                elif current - self.clear_since >= self.clear_seconds:
                    self.active = False
                    self.candidate_since = None
                    self.clear_since = None
            else:
                self.clear_since = None

        candidate_seconds = (
            max(0.0, current - self.candidate_since)
            if self.candidate_since is not None else 0.0
        )
        return {
            "active": self.active,
            "yaw": self.smoothed_yaw,
            "pitch": self.smoothed_pitch,
            "candidate_seconds": candidate_seconds,
        }



class SpeedGatedSidewaysDistraction:
    """Raise distraction only above the speed threshold after sustained sideways yaw."""

    def __init__(
        self,
        speed_threshold_kmh: float = 40.0,
        required_seconds: float = 10.0,
        yaw_enter_degrees: float = 25.0,
        yaw_exit_degrees: float = 15.0,
        maximum_observation_gap_seconds: float = 0.75,
    ) -> None:
        if speed_threshold_kmh < 0:
            raise ValueError("speed_threshold_kmh must be non-negative")
        if required_seconds <= 0:
            raise ValueError("required_seconds must be positive")
        if not 0 <= yaw_exit_degrees < yaw_enter_degrees:
            raise ValueError("Require 0 <= yaw_exit_degrees < yaw_enter_degrees")
        if maximum_observation_gap_seconds <= 0:
            raise ValueError("maximum_observation_gap_seconds must be positive")
        self.speed_threshold_kmh = float(speed_threshold_kmh)
        self.required_seconds = float(required_seconds)
        self.yaw_enter_degrees = float(yaw_enter_degrees)
        self.yaw_exit_degrees = float(yaw_exit_degrees)
        self.maximum_observation_gap_seconds = float(maximum_observation_gap_seconds)
        self.reset()

    def reset(self) -> None:
        self.started_at = None
        self.last_observed_at = None
        self.sideways = False

    def update(
        self,
        speed_kmh: float | None,
        yaw_degrees: float | None,
        now: float | None = None,
    ) -> dict:
        current = time.monotonic() if now is None else float(now)

        try:
            speed = float(speed_kmh)
        except (TypeError, ValueError):
            speed = float("nan")
        if (
            speed_kmh is None
            or isinstance(speed_kmh, bool)
            or not isfinite(speed)
            or speed < 0.0
        ):
            self.reset()
            return {"active": False, "elapsed_seconds": 0.0, "status": "speed_unavailable"}
        if speed < self.speed_threshold_kmh:
            self.reset()
            return {"active": False, "elapsed_seconds": 0.0, "status": "below_speed_threshold"}
        if speed == self.speed_threshold_kmh:
            self.reset()
            return {
                "active": False,
                "elapsed_seconds": 0.0,
                "status": "threshold_boundary_unspecified",
            }

        try:
            yaw = float(yaw_degrees)
        except (TypeError, ValueError):
            yaw = float("nan")
        if (
            yaw_degrees is None
            or isinstance(yaw_degrees, bool)
            or not isfinite(yaw)
        ):
            self.reset()
            return {"active": False, "elapsed_seconds": 0.0, "status": "head_pose_unavailable"}

        if (
            self.last_observed_at is not None
            and current - self.last_observed_at > self.maximum_observation_gap_seconds
        ):
            self.reset()
        self.last_observed_at = current

        sideways_yaw = abs(yaw)
        if self.sideways:
            if sideways_yaw <= self.yaw_exit_degrees:
                self.reset()
                return {"active": False, "elapsed_seconds": 0.0, "status": "sideways_cleared"}
        elif sideways_yaw >= self.yaw_enter_degrees:
            self.sideways = True
            self.started_at = current
        else:
            return {"active": False, "elapsed_seconds": 0.0, "status": "monitoring"}

        elapsed = max(0.0, current - float(self.started_at))
        triggered = elapsed > self.required_seconds
        return {
            "active": triggered,
            "elapsed_seconds": elapsed,
            "status": "alert" if triggered else "sideways_tracking",
        }
