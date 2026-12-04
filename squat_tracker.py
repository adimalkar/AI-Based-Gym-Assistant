from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

Point2D = Sequence[float]


def _validate_point(point: Point2D, name: str) -> tuple[float, float]:
    """Validate and extract finite (x, y) coordinates from a landmark point."""
    try:
        x = float(point[0])
        y = float(point[1])
    except (TypeError, IndexError, ValueError) as exc:
        raise ValueError(f"{name} must contain at least two numeric coordinates.") from exc

    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError(f"{name} coordinates must be finite numbers, got ({x}, {y}).")

    return (x, y)


class SquatTracker:
    """
    Tracks and analyzes squat form using pose estimation landmarks.

    Monitors the hip-knee-ankle angle to determine squat depth, evaluates torso
    inclination for back posture, supports bilateral symmetry checks and
    occlusion fallback, rejects partial reps, and counts valid repetitions.
    """

    def __init__(
        self,
        down_angle_threshold: float = 90.0,
        up_angle_threshold: float = 160.0,
        lean_angle_threshold: float = 45.0,
        asymmetry_threshold: float = 15.0,
        min_hold_frames: int = 1,
        smoothing_alpha: float | None = None,
    ) -> None:
        if not (0.0 < down_angle_threshold < up_angle_threshold < 180.0):
            raise ValueError(
                "Thresholds must satisfy 0 < down_angle_threshold < up_angle_threshold < 180."
            )
        if not (0.0 < lean_angle_threshold < 180.0):
            raise ValueError("lean_angle_threshold must be strictly between 0 and 180.")
        if asymmetry_threshold <= 0.0:
            raise ValueError("asymmetry_threshold must be positive.")
        if min_hold_frames < 1:
            raise ValueError("min_hold_frames must be at least 1.")
        if smoothing_alpha is not None and not (0.0 < smoothing_alpha <= 1.0):
            raise ValueError("smoothing_alpha must be in (0, 1] when provided.")

        self.down_angle_threshold = float(down_angle_threshold)
        self.up_angle_threshold = float(up_angle_threshold)
        self.shallow_threshold = min(self.up_angle_threshold - 10.0, self.up_angle_threshold * 0.94)
        self.lean_angle_threshold = float(lean_angle_threshold)
        self.asymmetry_threshold = float(asymmetry_threshold)
        self.min_hold_frames = int(min_hold_frames)
        self.smoothing_alpha = float(smoothing_alpha) if smoothing_alpha is not None else None

        self.rep_count = 0
        self.partial_rep_count = 0
        self.is_down = False
        self.feedback = "Stand ready."
        self.posture_warning: str | None = None
        self.rep_history: list[dict[str, Any]] = []

        self._smoothed_angle: float | None = None
        self._down_streak = 0
        self._up_streak = 0
        self._attempt_descended = False
        self._attempt_min_angle: float | None = None
        self._attempt_max_lean: float | None = None
        self._attempt_max_asymmetry: float | None = None
        self._attempt_had_warning = False

    def reset(self) -> None:
        """Reset repetition counters, history, and phase-tracking state."""
        self.rep_count = 0
        self.partial_rep_count = 0
        self.is_down = False
        self.feedback = "Stand ready."
        self.posture_warning = None
        self.rep_history.clear()
        self._smoothed_angle = None
        self._down_streak = 0
        self._up_streak = 0
        self._reset_attempt_metrics()

    def _reset_attempt_metrics(self) -> None:
        self._attempt_descended = False
        self._attempt_min_angle = None
        self._attempt_max_lean = None
        self._attempt_max_asymmetry = None
        self._attempt_had_warning = False

    def calculate_angle(self, a: Point2D, b: Point2D, c: Point2D) -> float:
        """
        Calculate the interior angle (in degrees, [0, 180]) between three points
        (a, b, c) where b is the vertex.
        """
        ax, ay = _validate_point(a, "a")
        bx, by = _validate_point(b, "b")
        cx, cy = _validate_point(c, "c")

        bax, bay = ax - bx, ay - by
        bcx, bcy = cx - bx, cy - by

        if math.hypot(bax, bay) < 1e-9 or math.hypot(bcx, bcy) < 1e-9:
            raise ValueError("Cannot calculate angle with zero-length (coincident) landmark vectors.")

        dot = bax * bcx + bay * bcy
        cross = bax * bcy - bay * bcx
        return math.degrees(math.atan2(abs(cross), dot))

    def calculate_torso_lean(self, shoulder: Point2D, hip: Point2D) -> float:
        """
        Calculate torso inclination angle from upright vertical in degrees ([0, 180]).

        In image coordinates, y increases downwards, so upright vertical corresponds
        to shoulder directly above hip (hip.y > shoulder.y). Horizontal camera flips
        leave the angle invariant.
        """
        sx, sy = _validate_point(shoulder, "shoulder")
        hx, hy = _validate_point(hip, "hip")

        dx = sx - hx
        dy = hy - sy  # positive when shoulder is above hip

        if math.hypot(dx, dy) < 1e-9:
            raise ValueError("Cannot calculate torso lean when shoulder and hip landmarks coincide.")

        return math.degrees(math.atan2(abs(dx), dy))

    def _evaluate_side(
        self,
        hip: Point2D | None,
        knee: Point2D | None,
        ankle: Point2D | None,
        shoulder: Point2D | None,
        visibility: float | None,
        min_visibility: float,
        side_name: str,
    ) -> tuple[float, float | None] | None:
        """Validate and compute (knee_angle, torso_lean) for one body side, or None if absent/occluded."""
        landmarks = (hip, knee, ankle)
        if all(lm is None for lm in landmarks):
            return None
        if any(lm is None for lm in landmarks):
            raise ValueError(f"{side_name} side requires hip, knee, and ankle landmarks together.")

        if visibility is not None:
            vis = float(visibility)
            if not math.isfinite(vis):
                raise ValueError(f"{side_name}_visibility must be finite, got {visibility}.")
            if vis < min_visibility:
                return None

        assert hip is not None and knee is not None and ankle is not None
        angle = self.calculate_angle(hip, knee, ankle)
        lean = self.calculate_torso_lean(shoulder, hip) if shoulder is not None else None
        return (angle, lean)

    def _record_attempt_metrics(
        self,
        angle: float,
        lean_angle: float | None,
        asymmetry_deg: float | None,
    ) -> None:
        if self._attempt_min_angle is None or angle < self._attempt_min_angle:
            self._attempt_min_angle = angle
        if lean_angle is not None and (
            self._attempt_max_lean is None or lean_angle > self._attempt_max_lean
        ):
            self._attempt_max_lean = lean_angle
        if asymmetry_deg is not None and (
            self._attempt_max_asymmetry is None or asymmetry_deg > self._attempt_max_asymmetry
        ):
            self._attempt_max_asymmetry = asymmetry_deg
        if self.posture_warning is not None:
            self._attempt_had_warning = True

    def _update_state(
        self,
        raw_angle: float,
        lean_angle: float | None,
        asymmetry_deg: float | None = None,
    ) -> dict[str, Any]:
        if self.smoothing_alpha is None or self._smoothed_angle is None:
            effective_angle = raw_angle
        else:
            effective_angle = (
                self.smoothing_alpha * raw_angle
                + (1.0 - self.smoothing_alpha) * self._smoothed_angle
            )
        self._smoothed_angle = effective_angle

        warnings: list[str] = []
        rounded_lean = round(lean_angle, 2) if lean_angle is not None else None
        if rounded_lean is not None and rounded_lean > self.lean_angle_threshold:
            warnings.append("Keep chest up! Excessive forward torso lean detected.")

        rounded_asymmetry = round(asymmetry_deg, 2) if asymmetry_deg is not None else None
        if rounded_asymmetry is not None and rounded_asymmetry > self.asymmetry_threshold:
            warnings.append("Uneven knee flexion detected — keep weight balanced.")

        self.posture_warning = " ".join(warnings) if warnings else None

        if self.is_down or effective_angle < self.shallow_threshold or effective_angle <= self.down_angle_threshold:
            if effective_angle < self.shallow_threshold or effective_angle <= self.down_angle_threshold:
                self._attempt_descended = True
            self._record_attempt_metrics(effective_angle, lean_angle, asymmetry_deg)

        if not self.is_down:
            self._up_streak = 0
            if effective_angle <= self.down_angle_threshold:
                self._down_streak += 1
                if self._down_streak >= self.min_hold_frames:
                    self.is_down = True
                    self._down_streak = 0
                    self.feedback = "Good depth! Push up."
                else:
                    self.feedback = "Hold depth..."
            else:
                self._down_streak = 0
                if effective_angle >= self.up_angle_threshold:
                    if self._attempt_descended:
                        self.partial_rep_count += 1
                        self.feedback = "Shallow rep — go lower next time."
                        self._reset_attempt_metrics()
                    else:
                        self.feedback = "Ready"
                elif effective_angle < self.shallow_threshold:
                    self.feedback = "Go lower."
                else:
                    self.feedback = "Ready"
        else:
            self._down_streak = 0
            if effective_angle >= self.up_angle_threshold:
                self._up_streak += 1
                if self._up_streak >= self.min_hold_frames:
                    self.is_down = False
                    self._up_streak = 0
                    self.rep_count += 1
                    self.feedback = "Good rep!"
                    self.rep_history.append(
                        {
                            "rep": self.rep_count,
                            "min_angle_deg": (
                                round(self._attempt_min_angle, 2)
                                if self._attempt_min_angle is not None
                                else None
                            ),
                            "max_torso_lean_deg": (
                                round(self._attempt_max_lean, 2)
                                if self._attempt_max_lean is not None
                                else None
                            ),
                            "max_asymmetry_deg": (
                                round(self._attempt_max_asymmetry, 2)
                                if self._attempt_max_asymmetry is not None
                                else None
                            ),
                            "had_posture_warning": self._attempt_had_warning,
                        }
                    )
                    self._reset_attempt_metrics()
                else:
                    self.feedback = "Lock out at the top..."
            else:
                self._up_streak = 0
                if effective_angle > 100.0:
                    self.feedback = "Keep pushing!"
                else:
                    self.feedback = "Good depth! Push up."

        full_feedback = (
            self.feedback
            if not self.posture_warning
            else f"{self.feedback} ({self.posture_warning})"
        )
        return {
            "angle": round(effective_angle, 2),
            "raw_angle": round(raw_angle, 2),
            "torso_lean_deg": rounded_lean,
            "asymmetry_deg": rounded_asymmetry,
            "posture_warning": self.posture_warning,
            "warnings": warnings,
            "reps": self.rep_count,
            "partial_reps": self.partial_rep_count,
            "min_depth_angle": (
                round(self._attempt_min_angle, 2)
                if self._attempt_min_angle is not None
                else None
            ),
            "feedback": full_feedback,
            "phase": "DOWN" if self.is_down else "UP",
            "tracking_valid": True,
        }

    def process_frame(
        self,
        hip: Point2D,
        knee: Point2D,
        ankle: Point2D,
        shoulder: Point2D | None = None,
    ) -> dict[str, Any]:
        """
        Process current frame landmarks to track squat depth, torso posture, and update rep counter.

        Args:
            hip: (x, y) coordinates of the hip landmark.
            knee: (x, y) coordinates of the knee landmark.
            ankle: (x, y) coordinates of the ankle landmark.
            shoulder: Optional (x, y) coordinates of the shoulder landmark.

        Returns:
            dict: Current tracking state containing angle, feedback, rep count, and posture cues.
        """
        knee_angle = self.calculate_angle(hip, knee, ankle)
        lean_angle = self.calculate_torso_lean(shoulder, hip) if shoulder is not None else None
        return self._update_state(raw_angle=knee_angle, lean_angle=lean_angle)

    def process_bilateral_frame(
        self,
        left_hip: Point2D | None = None,
        left_knee: Point2D | None = None,
        left_ankle: Point2D | None = None,
        right_hip: Point2D | None = None,
        right_knee: Point2D | None = None,
        right_ankle: Point2D | None = None,
        left_shoulder: Point2D | None = None,
        right_shoulder: Point2D | None = None,
        left_visibility: float | None = None,
        right_visibility: float | None = None,
        min_visibility: float = 0.5,
    ) -> dict[str, Any]:
        """
        Process left and right side landmarks with occlusion fallback and asymmetry detection.

        When both sides are visible, averages knee angles and checks bilateral symmetry.
        When one side is occluded or omitted, falls back cleanly to the visible side.
        When all provided sides fall below ``min_visibility``, preserves current rep state
        and reports ``tracking_valid=False``.
        """
        if not (0.0 <= min_visibility <= 1.0):
            raise ValueError("min_visibility must be between 0.0 and 1.0.")

        left_provided = any(lm is not None for lm in (left_hip, left_knee, left_ankle))
        right_provided = any(lm is not None for lm in (right_hip, right_knee, right_ankle))
        if not left_provided and not right_provided:
            raise ValueError("At least one side's leg landmarks (left or right) must be provided.")

        left_res = self._evaluate_side(
            left_hip, left_knee, left_ankle, left_shoulder, left_visibility, min_visibility, "left"
        )
        right_res = self._evaluate_side(
            right_hip,
            right_knee,
            right_ankle,
            right_shoulder,
            right_visibility,
            min_visibility,
            "right",
        )

        valid_sides = [res for res in (left_res, right_res) if res is not None]
        if not valid_sides:
            self._down_streak = 0
            self._up_streak = 0
            self.posture_warning = None
            return {
                "angle": round(self._smoothed_angle, 2) if self._smoothed_angle is not None else None,
                "raw_angle": None,
                "torso_lean_deg": None,
                "asymmetry_deg": None,
                "posture_warning": None,
                "warnings": [],
                "reps": self.rep_count,
                "partial_reps": self.partial_rep_count,
                "min_depth_angle": (
                    round(self._attempt_min_angle, 2)
                    if self._attempt_min_angle is not None
                    else None
                ),
                "feedback": "Landmarks occluded — hold position.",
                "phase": "DOWN" if self.is_down else "UP",
                "tracking_valid": False,
            }

        raw_angle = sum(res[0] for res in valid_sides) / len(valid_sides)
        leans = [res[1] for res in valid_sides if res[1] is not None]
        lean_angle = sum(leans) / len(leans) if leans else None
        asymmetry_deg = (
            abs(left_res[0] - right_res[0])
            if left_res is not None and right_res is not None
            else None
        )
        return self._update_state(
            raw_angle=raw_angle,
            lean_angle=lean_angle,
            asymmetry_deg=asymmetry_deg,
        )
