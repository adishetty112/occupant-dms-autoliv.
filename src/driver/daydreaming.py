"""Daydreaming condition detection and occurrence escalation.

The PDF-defined condition is a stable face, straight head pose, and straight
eye gaze for MORE than the configured duration. Gaze/pose tolerances are
configurable engineering thresholds and require camera-specific validation.
"""
from __future__ import annotations

import time
from collections import deque
from math import isfinite
from typing import Any


def _xy(landmarks: Any, index: int) -> tuple[float, float]:
    point = landmarks[index]
    return float(point.x), float(point.y)


def estimate_eye_gaze(
    landmarks: Any,
    *,
    center_x: float = 0.5,
    center_y: float = 0.5,
    horizontal_tolerance: float = 0.18,
    vertical_tolerance: float = 0.25,
) -> dict[str, float | bool] | None:
    """Estimate normalized iris position in both eyes from refined Face Mesh."""
    if landmarks is None or len(landmarks) < 478:
        return None
    specifications = (
        (468, 33, 133, 159, 145),
        (473, 263, 362, 386, 374),
    )
    positions = []
    try:
        for iris_index, corner_a, corner_b, upper_index, lower_index in specifications:
            iris_x, iris_y = _xy(landmarks, iris_index)
            corner_ax, _ = _xy(landmarks, corner_a)
            corner_bx, _ = _xy(landmarks, corner_b)
            _, upper_y = _xy(landmarks, upper_index)
            _, lower_y = _xy(landmarks, lower_index)
            values = (iris_x, iris_y, corner_ax, corner_bx, upper_y, lower_y)
            if not all(isfinite(value) for value in values):
                return None
            eye_width = abs(corner_bx - corner_ax)
            eye_height = abs(lower_y - upper_y)
            if eye_width < 1e-4 or eye_height < 0.006:
                return None
            horizontal = (iris_x - min(corner_ax, corner_bx)) / eye_width
            vertical = (iris_y - min(upper_y, lower_y)) / eye_height
            positions.append((horizontal, vertical))
    except (IndexError, AttributeError, TypeError, ValueError):
        return None

    left_x, left_y = positions[0]
    right_x, right_y = positions[1]
    centered = all(
        abs(x - center_x) <= horizontal_tolerance
        and abs(y - center_y) <= vertical_tolerance
        for x, y in positions
    )
    return {
        "left_horizontal": left_x,
        "right_horizontal": right_x,
        "left_vertical": left_y,
        "right_vertical": right_y,
        "horizontal": (left_x + right_x) / 2.0,
        "vertical": (left_y + right_y) / 2.0,
        "centered": centered,
    }


class PoseStabilityGate:
    """Require calibrated head pose to remain steady inside a neutral range."""

    def __init__(
        self,
        *,
        window_seconds: float = 0.5,
        max_yaw_span_degrees: float = 5.0,
        max_pitch_span_degrees: float = 5.0,
        neutral_yaw_degrees: float = 12.0,
        neutral_pitch_degrees: float = 10.0,
    ) -> None:
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        if min(max_yaw_span_degrees, max_pitch_span_degrees) <= 0:
            raise ValueError("pose span limits must be positive")
        if min(neutral_yaw_degrees, neutral_pitch_degrees) <= 0:
            raise ValueError("neutral pose limits must be positive")
        self.window_seconds = float(window_seconds)
        self.max_yaw_span_degrees = float(max_yaw_span_degrees)
        self.max_pitch_span_degrees = float(max_pitch_span_degrees)
        self.neutral_yaw_degrees = float(neutral_yaw_degrees)
        self.neutral_pitch_degrees = float(neutral_pitch_degrees)
        self.samples: deque[tuple[float, float, float]] = deque()

    def reset(self) -> None:
        self.samples.clear()

    def update(
        self,
        yaw_degrees: float | None,
        pitch_degrees: float | None,
        *,
        calibrated: bool,
        now: float | None = None,
    ) -> bool:
        current = time.monotonic() if now is None else float(now)
        if not calibrated or yaw_degrees is None or pitch_degrees is None:
            self.reset()
            return False
        try:
            yaw = float(yaw_degrees)
            pitch = float(pitch_degrees)
        except (TypeError, ValueError):
            self.reset()
            return False
        if not isfinite(yaw) or not isfinite(pitch):
            self.reset()
            return False
        if abs(yaw) > self.neutral_yaw_degrees or abs(pitch) > self.neutral_pitch_degrees:
            self.reset()
            return False
        if self.samples and current <= self.samples[-1][0]:
            return False

        self.samples.append((current, yaw, pitch))
        cutoff = current - self.window_seconds
        while len(self.samples) > 1 and self.samples[1][0] <= cutoff:
            self.samples.popleft()
        if len(self.samples) < 3 or current - self.samples[0][0] < self.window_seconds:
            return False

        yaw_values = [sample[1] for sample in self.samples]
        pitch_values = [sample[2] for sample in self.samples]
        return (
            max(yaw_values) - min(yaw_values) <= self.max_yaw_span_degrees
            and max(pitch_values) - min(pitch_values) <= self.max_pitch_span_degrees
        )


class FaceStabilityGate:
    """Require the face centre and apparent width to remain stable in-frame."""

    def __init__(
        self,
        *,
        window_seconds: float = 0.5,
        max_center_span: float = 0.025,
        max_scale_variation: float = 0.08,
    ) -> None:
        if window_seconds <= 0 or max_center_span <= 0 or max_scale_variation <= 0:
            raise ValueError("face stability thresholds must be positive")
        self.window_seconds = float(window_seconds)
        self.max_center_span = float(max_center_span)
        self.max_scale_variation = float(max_scale_variation)
        self.samples: deque[tuple[float, float, float, float]] = deque()

    def reset(self) -> None:
        self.samples.clear()

    def update(self, landmarks: Any, *, face_valid: bool, now: float | None = None) -> bool:
        current = time.monotonic() if now is None else float(now)
        if not face_valid or landmarks is None or len(landmarks) < 455:
            self.reset()
            return False
        try:
            center_x, center_y = _xy(landmarks, 1)
            left_x, _ = _xy(landmarks, 234)
            right_x, _ = _xy(landmarks, 454)
        except (IndexError, AttributeError, TypeError, ValueError):
            self.reset()
            return False
        face_width = abs(right_x - left_x)
        if (
            not all(isfinite(value) for value in (center_x, center_y, face_width))
            or face_width < 0.02
        ):
            self.reset()
            return False
        if self.samples and current <= self.samples[-1][0]:
            return False

        self.samples.append((current, center_x, center_y, face_width))
        cutoff = current - self.window_seconds
        while len(self.samples) > 1 and self.samples[1][0] <= cutoff:
            self.samples.popleft()
        if len(self.samples) < 3 or current - self.samples[0][0] < self.window_seconds:
            return False

        xs = [sample[1] for sample in self.samples]
        ys = [sample[2] for sample in self.samples]
        widths = [sample[3] for sample in self.samples]
        mean_width = sum(widths) / len(widths)
        scale_variation = (max(widths) - min(widths)) / max(mean_width, 1e-6)
        return (
            max(xs) - min(xs) <= self.max_center_span
            and max(ys) - min(ys) <= self.max_center_span
            and scale_variation <= self.max_scale_variation
        )


class DaydreamingEscalator:
    """Emit one event per sustained episode and escalate across a driver session."""

    def __init__(self, *, required_seconds: float = 10.0, rearm_seconds: float = 2.0) -> None:
        if required_seconds <= 0 or rearm_seconds <= 0:
            raise ValueError("daydreaming durations must be positive")
        self.required_seconds = float(required_seconds)
        self.rearm_seconds = float(rearm_seconds)
        self.started_at: float | None = None
        self.recovery_started_at: float | None = None
        self.latched = False
        self.occurrence_count = 0

    def reset_session(self) -> None:
        self.started_at = None
        self.recovery_started_at = None
        self.latched = False
        self.occurrence_count = 0

    def update(self, condition: bool, now: float | None = None) -> dict[str, Any] | None:
        current = time.monotonic() if now is None else float(now)
        if condition:
            self.recovery_started_at = None
            if self.started_at is None:
                self.started_at = current
            elapsed = max(0.0, current - self.started_at)
            # PDF says MORE than 10 seconds, not exactly 10 seconds.
            if not self.latched and elapsed > self.required_seconds:
                self.occurrence_count += 1
                self.latched = True
                occurrence = self.occurrence_count
                if occurrence == 1:
                    action, severity = "three_beeps", "INFO"
                elif occurrence == 2:
                    action, severity = "louder_beep", "INFO"
                else:
                    action, severity = "critical", "CRITICAL"
                return {
                    "occurrence": occurrence,
                    "action": action,
                    "severity": severity,
                    "duration_seconds": round(elapsed, 3),
                }
            return None

        self.started_at = None
        if self.latched:
            if self.recovery_started_at is None:
                self.recovery_started_at = current
            elif current - self.recovery_started_at >= self.rearm_seconds:
                self.latched = False
                self.recovery_started_at = None
        else:
            self.recovery_started_at = None
        return None


class DaydreamingMonitor:
    """Combine stable head/face, centered iris gaze, and timed escalation."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        settings = dict(config or {})
        self.gaze_center_x = float(settings.get("daydream_gaze_center_x", 0.5))
        self.gaze_center_y = float(settings.get("daydream_gaze_center_y", 0.5))
        self.gaze_horizontal_tolerance = float(
            settings.get("daydream_gaze_horizontal_tolerance", 0.18)
        )
        self.gaze_vertical_tolerance = float(
            settings.get("daydream_gaze_vertical_tolerance", 0.25)
        )
        self.gaze_grace_seconds = float(settings.get("daydream_gaze_grace_seconds", 0.35))
        if self.gaze_grace_seconds < 0:
            raise ValueError("daydream_gaze_grace_seconds cannot be negative")
        pose_window = float(settings.get("daydream_pose_stability_seconds", 0.5))
        self.pose_gate = PoseStabilityGate(
            window_seconds=pose_window,
            max_yaw_span_degrees=float(settings.get("daydream_max_yaw_span_degrees", 5.0)),
            max_pitch_span_degrees=float(settings.get("daydream_max_pitch_span_degrees", 5.0)),
            neutral_yaw_degrees=float(settings.get("daydream_neutral_yaw_degrees", 12.0)),
            neutral_pitch_degrees=float(settings.get("daydream_neutral_pitch_degrees", 10.0)),
        )
        self.face_gate = FaceStabilityGate(
            window_seconds=float(settings.get("daydream_face_stability_seconds", pose_window)),
            max_center_span=float(settings.get("daydream_face_center_span", 0.025)),
            max_scale_variation=float(settings.get("daydream_face_scale_variation", 0.08)),
        )
        self.escalator = DaydreamingEscalator(
            required_seconds=float(settings.get("daydreaming_seconds", 10.0)),
            rearm_seconds=float(settings.get("daydreaming_rearm_seconds", 2.0)),
        )
        self.last_centered_gaze_at: float | None = None

    def reset_session(self) -> None:
        self.pose_gate.reset()
        self.face_gate.reset()
        self.escalator.reset_session()
        self.last_centered_gaze_at = None

    def update(
        self,
        landmarks: Any,
        *,
        face_valid: bool,
        head_pose_calibrated: bool,
        yaw: float | None,
        pitch: float | None,
        eye_state: str,
        now: float | None = None,
    ) -> dict[str, Any]:
        current = time.monotonic() if now is None else float(now)
        gaze = estimate_eye_gaze(
            landmarks,
            center_x=self.gaze_center_x,
            center_y=self.gaze_center_y,
            horizontal_tolerance=self.gaze_horizontal_tolerance,
            vertical_tolerance=self.gaze_vertical_tolerance,
        ) if face_valid else None

        head_straight = (
            bool(face_valid and head_pose_calibrated)
            and yaw is not None and pitch is not None
            and isfinite(float(yaw)) and isfinite(float(pitch))
            and abs(float(yaw)) <= self.pose_gate.neutral_yaw_degrees
            and abs(float(pitch)) <= self.pose_gate.neutral_pitch_degrees
        )
        pose_stable = self.pose_gate.update(
            yaw, pitch,
            calibrated=bool(face_valid and head_pose_calibrated and head_straight),
            now=current,
        )
        face_motion_stable = self.face_gate.update(
            landmarks, face_valid=face_valid, now=current
        )
        face_stable = bool(pose_stable and face_motion_stable)

        if gaze is not None and not gaze["centered"]:
            # A measurable off-centre iris overrides any short uncertain-eye grace.
            self.last_centered_gaze_at = None
        elif eye_state == "open" and gaze is not None and gaze["centered"]:
            self.last_centered_gaze_at = current
        elif not face_valid or not head_pose_calibrated:
            self.last_centered_gaze_at = None

        # Preserve gaze briefly through normal blinks/uncertain single frames.
        eyes_straight = (
            self.last_centered_gaze_at is not None
            and current - self.last_centered_gaze_at <= self.gaze_grace_seconds
        )
        condition = bool(face_valid and face_stable and head_straight and eyes_straight)
        event = self.escalator.update(condition, now=current)

        # Explain which gate currently prevents the condition from accumulating.
        # This is diagnostic only; it does not change the detector's behaviour.
        if not face_valid:
            block_reason = "FACE_NOT_VALID"
        elif not head_pose_calibrated:
            block_reason = "HEAD_POSE_CALIBRATING"
        elif not head_straight:
            block_reason = "HEAD_OUTSIDE_NEUTRAL"
        elif not pose_stable:
            block_reason = "HEAD_NOT_STABLE"
        elif not face_motion_stable:
            block_reason = "FACE_NOT_STABLE"
        elif gaze is None:
            block_reason = "IRIS_LANDMARKS_UNAVAILABLE"
        elif not gaze["centered"]:
            block_reason = "GAZE_OFF_CENTER"
        elif not eyes_straight:
            block_reason = "EYES_NOT_CONFIRMED_OPEN_OR_SAMPLE_STALE"
        else:
            block_reason = "READY"
        elapsed = (
            max(0.0, current - self.escalator.started_at)
            if condition and self.escalator.started_at is not None else 0.0
        )
        return {
            "daydreaming_active": condition,
            "daydreaming_seconds": round(elapsed, 3),
            "daydreaming_threshold_seconds": self.escalator.required_seconds,
            "daydreaming_occurrence_count": self.escalator.occurrence_count,
            "daydreaming_event": event,
            "face_stable": bool(face_stable),
            "face_motion_stable": bool(face_motion_stable),
            "head_straight": bool(head_straight),
            "pose_stable": bool(pose_stable),
            "eyes_straight": bool(eyes_straight),
            "daydreaming_block_reason": block_reason,
            "eye_gaze_centered": bool(gaze and gaze["centered"]),
            "eye_gaze_horizontal": round(float(gaze["horizontal"]), 3) if gaze is not None else None,
            "eye_gaze_vertical": round(float(gaze["vertical"]), 3) if gaze is not None else None,
            "eye_gaze_left_horizontal": round(float(gaze["left_horizontal"]), 3) if gaze is not None else None,
            "eye_gaze_right_horizontal": round(float(gaze["right_horizontal"]), 3) if gaze is not None else None,
            "eye_gaze_left_vertical": round(float(gaze["left_vertical"]), 3) if gaze is not None else None,
            "eye_gaze_right_vertical": round(float(gaze["right_vertical"]), 3) if gaze is not None else None,
        }
