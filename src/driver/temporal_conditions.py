"""Time-based debouncing for eye closure and head-turn conditions."""
from __future__ import annotations

import time
from collections import deque
from statistics import median


class SustainedEyeClosureTimer:
    """Trigger only after eyes remain classified closed for a required duration."""

    def __init__(self, required_seconds: float = 3.0, gap_tolerance_seconds: float = 0.12):
        if required_seconds <= 0 or gap_tolerance_seconds < 0:
            raise ValueError("Invalid eye-closure timer configuration")
        self.required_seconds = float(required_seconds)
        self.gap_tolerance_seconds = float(gap_tolerance_seconds)
        self.started_at = None
        self.last_closed_at = None

    def reset(self):
        self.started_at = None
        self.last_closed_at = None

    def update(self, eyes_closed: bool, now: float | None = None) -> float:
        current = time.monotonic() if now is None else float(now)
        if eyes_closed:
            if self.started_at is None:
                self.started_at = current
            self.last_closed_at = current
            return max(0.0, current - self.started_at)

        if self.started_at is None:
            return 0.0

        last_closed = self.last_closed_at if self.last_closed_at is not None else current
        if current - last_closed > self.gap_tolerance_seconds:
            self.reset()
            return 0.0

        return max(0.0, current - self.started_at)

    def triggered(self, now: float | None = None) -> bool:
        current = time.monotonic() if now is None else float(now)
        return (
            self.started_at is not None
            and self.last_closed_at is not None
            and current - self.started_at >= self.required_seconds
            and current - self.last_closed_at <= self.gap_tolerance_seconds
        )


class HeadTurnDebouncer:
    """Median-smooth yaw and require a sustained large turn before alerting."""

    def __init__(
        self,
        enter_degrees: float = 32.0,
        exit_degrees: float = 20.0,
        persist_seconds: float = 1.5,
        clear_seconds: float = 0.6,
        history_size: int = 7,
        missing_timeout_seconds: float = 0.5,
    ):
        if not 0 <= exit_degrees < enter_degrees:
            raise ValueError("Require 0 <= exit_degrees < enter_degrees")
        if persist_seconds <= 0 or clear_seconds < 0 or missing_timeout_seconds <= 0:
            raise ValueError("Invalid head-turn timing configuration")
        self.enter_degrees = float(enter_degrees)
        self.exit_degrees = float(exit_degrees)
        self.persist_seconds = float(persist_seconds)
        self.clear_seconds = float(clear_seconds)
        self.missing_timeout_seconds = float(missing_timeout_seconds)
        self.history = deque(maxlen=max(3, int(history_size)))
        self.candidate_since = None
        self.clear_since = None
        self.last_valid_at = None
        self.active = False
        self.smoothed_yaw = None

    def reset(self):
        self.history.clear()
        self.candidate_since = None
        self.clear_since = None
        self.last_valid_at = None
        self.active = False
        self.smoothed_yaw = None

    def update(self, yaw_degrees: float | None, now: float | None = None) -> dict:
        current = time.monotonic() if now is None else float(now)

        if yaw_degrees is None:
            if self.last_valid_at is not None and (
                current - self.last_valid_at > self.missing_timeout_seconds
            ):
                self.reset()
            return {
                "active": self.active,
                "yaw": self.smoothed_yaw,
                "candidate_seconds": 0.0,
            }

        self.last_valid_at = current
        self.history.append(float(yaw_degrees))
        self.smoothed_yaw = float(median(self.history))
        magnitude = abs(self.smoothed_yaw)

        if not self.active:
            if magnitude >= self.enter_degrees:
                if self.candidate_since is None:
                    self.candidate_since = current
                elif current - self.candidate_since >= self.persist_seconds:
                    self.active = True
                    self.clear_since = None
            else:
                self.candidate_since = None
        else:
            if magnitude <= self.exit_degrees:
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
            "candidate_seconds": candidate_seconds,
        }
