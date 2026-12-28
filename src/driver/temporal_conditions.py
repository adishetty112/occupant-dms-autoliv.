"""Time-based debouncing for driver-condition signals.

These gates suppress one-frame landmark/model noise. They are temporal filters,
not a substitute for calibration on labelled driver recordings.
"""
from __future__ import annotations

import time


class SustainedEyeClosureTimer:
    """Track continuous eye closure and tolerate only tiny observation gaps."""

    def __init__(self, required_seconds: float = 3.0, gap_tolerance_seconds: float = 0.10):
        if required_seconds <= 0:
            raise ValueError("required_seconds must be positive")
        if gap_tolerance_seconds < 0:
            raise ValueError("gap_tolerance_seconds cannot be negative")
        self.required_seconds = float(required_seconds)
        self.gap_tolerance_seconds = float(gap_tolerance_seconds)
        self.started_at: float | None = None
        self.last_closed_at: float | None = None

    def reset(self) -> None:
        self.started_at = None
        self.last_closed_at = None

    def update(self, eyes_closed: bool, now: float | None = None) -> float:
        """Return current closed duration; reset after a confirmed eye opening."""
        current = time.monotonic() if now is None else float(now)
        if eyes_closed:
            if self.started_at is None:
                self.started_at = current
            self.last_closed_at = current
            return max(0.0, current - self.started_at)

        if self.started_at is None:
            return 0.0

        last_closed = self.last_closed_at if self.last_closed_at is not None else current
        if current - last_closed <= self.gap_tolerance_seconds:
            return max(0.0, current - self.started_at)

        self.reset()
        return 0.0

    def is_sleeping(self, now: float | None = None) -> bool:
        current = time.monotonic() if now is None else float(now)
        return (
            self.started_at is not None
            and self.last_closed_at is not None
            and current - self.started_at >= self.required_seconds
            and current - self.last_closed_at <= self.gap_tolerance_seconds
        )


class HeadTurnDebouncer:
    """Require a sustained large head turn and hysteresis before clearing it."""

    def __init__(
        self,
        enter_degrees: float = 30.0,
        exit_degrees: float = 18.0,
        persist_seconds: float = 1.2,
        clear_seconds: float = 0.5,
        missing_timeout_seconds: float = 0.4,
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
        self.candidate_since: float | None = None
        self.clear_since: float | None = None
        self.last_valid_at: float | None = None
        self.active = False

    def reset(self) -> None:
        self.candidate_since = None
        self.clear_since = None
        self.last_valid_at = None
        self.active = False

    def update(self, yaw_degrees: float | None, now: float | None = None) -> bool:
        current = time.monotonic() if now is None else float(now)

        if yaw_degrees is None:
            if (
                self.last_valid_at is not None
                and current - self.last_valid_at > self.missing_timeout_seconds
            ):
                self.reset()
            return self.active

        self.last_valid_at = current
        magnitude = abs(float(yaw_degrees))

        if not self.active:
            if magnitude >= self.enter_degrees:
                if self.candidate_since is None:
                    self.candidate_since = current
                elif current - self.candidate_since >= self.persist_seconds:
                    self.active = True
                    self.clear_since = None
            else:
                # Do not accumulate time from brief/medium head turns or jitter.
                self.candidate_since = None
            return self.active

        # Once active, require the head to return inside the lower exit band
        # continuously before clearing the warning.
        if magnitude <= self.exit_degrees:
            if self.clear_since is None:
                self.clear_since = current
            elif current - self.clear_since >= self.clear_seconds:
                self.active = False
                self.candidate_since = None
                self.clear_since = None
        else:
            self.clear_since = None

        return self.active
