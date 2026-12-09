from __future__ import annotations

from typing import Any

from pose_geometry import (
    Point2D,
    calculate_angle as _calculate_angle,
    evaluate_joint_triplet,
    smooth_ema,
    validate_tracker_params,
)
from pose_video import run_arm_exercise_loop


class BenchPressTracker:
    """
    Tracks and analyzes bench press form using pose estimation landmarks.

    Monitors the shoulder-elbow-wrist angle through full lockout, chest-level
    depth, and concentric lockout completion (preventing premature counting at
    the bottom of the lift), checks bilateral bar symmetry, handles occlusion
    fallback, rejects shallow reps, and counts completed repetitions.
    """

    def __init__(
        self,
        down_angle_threshold: float = 60.0,
        up_angle_threshold: float = 145.0,
        asymmetry_threshold: float = 15.0,
        min_hold_frames: int = 1,
        smoothing_alpha: float | None = None,
    ) -> None:
        validate_tracker_params(
            low_threshold=down_angle_threshold,
            high_threshold=up_angle_threshold,
            asymmetry_threshold=asymmetry_threshold,
            min_hold_frames=min_hold_frames,
            smoothing_alpha=smoothing_alpha,
        )

        self.down_angle_threshold = float(down_angle_threshold)
        self.up_angle_threshold = float(up_angle_threshold)
        self.shallow_threshold = max(
            self.down_angle_threshold,
            min(self.up_angle_threshold - 15.0, self.up_angle_threshold * 0.85),
        )
        self.asymmetry_threshold = float(asymmetry_threshold)
        self.min_hold_frames = int(min_hold_frames)
        self.smoothing_alpha = float(smoothing_alpha) if smoothing_alpha is not None else None

        self.rep_count = 0
        self.partial_rep_count = 0
        self.stage: str | None = None
        self.is_down = False
        self.feedback = "Lock out arms to start."
        self.posture_warning: str | None = None
        self.rep_history: list[dict[str, Any]] = []

        self._smoothed_angle: float | None = None
        self._down_streak = 0
        self._up_streak = 0
        self._attempt_descended = False
        self._attempt_min_angle: float | None = None
        self._attempt_max_asymmetry: float | None = None
        self._attempt_had_warning = False

    def reset(self) -> None:
        """Reset repetition counters, history, and phase-tracking state."""
        self.rep_count = 0
        self.partial_rep_count = 0
        self.stage = None
        self.is_down = False
        self.feedback = "Lock out arms to start."
        self.posture_warning = None
        self.rep_history.clear()
        self._smoothed_angle = None
        self._down_streak = 0
        self._up_streak = 0
        self._reset_attempt_metrics()

    def _reset_attempt_metrics(self) -> None:
        self._attempt_descended = False
        self._attempt_min_angle = None
        self._attempt_max_asymmetry = None
        self._attempt_had_warning = False

    def calculate_angle(self, a: Point2D, b: Point2D, c: Point2D) -> float:
        """
        Calculate the interior angle (in degrees, [0, 180]) between three points
        (a, b, c) where b is the vertex.
        """
        return _calculate_angle(a, b, c)

    def _record_attempt_metrics(
        self,
        angle: float,
        asymmetry_deg: float | None,
    ) -> None:
        if self._attempt_min_angle is None or angle < self._attempt_min_angle:
            self._attempt_min_angle = angle
        if asymmetry_deg is not None and (
            self._attempt_max_asymmetry is None or asymmetry_deg > self._attempt_max_asymmetry
        ):
            self._attempt_max_asymmetry = asymmetry_deg
        if self.posture_warning is not None:
            self._attempt_had_warning = True

    def _update_state(
        self,
        raw_angle: float,
        asymmetry_deg: float | None = None,
    ) -> dict[str, Any]:
        effective_angle = smooth_ema(raw_angle, self._smoothed_angle, self.smoothing_alpha)
        self._smoothed_angle = effective_angle

        warnings: list[str] = []
        rounded_asymmetry = round(asymmetry_deg, 2) if asymmetry_deg is not None else None
        if rounded_asymmetry is not None and rounded_asymmetry > self.asymmetry_threshold:
            warnings.append("Uneven press detected — keep bar level.")

        self.posture_warning = " ".join(warnings) if warnings else None

        if self.stage is None:
            self._down_streak = 0
            if effective_angle >= self.up_angle_threshold:
                self._up_streak += 1
                if self._up_streak >= self.min_hold_frames:
                    self.stage = "UP"
                    self._up_streak = 0
                    self.feedback = "Ready to lower."
                else:
                    self.feedback = "Hold lockout..."
            else:
                self._up_streak = 0
                self.feedback = "Lock out arms to start."
        elif self.stage == "UP":
            self._up_streak = 0
            if effective_angle < self.shallow_threshold or effective_angle <= self.down_angle_threshold:
                self._attempt_descended = True
                self._record_attempt_metrics(effective_angle, asymmetry_deg)

            if effective_angle <= self.down_angle_threshold:
                self._down_streak += 1
                if self._down_streak >= self.min_hold_frames:
                    self.stage = "DOWN"
                    self.is_down = True
                    self._down_streak = 0
                    self.feedback = "Good depth! Press up."
                else:
                    self.feedback = "Hold bottom..."
            else:
                self._down_streak = 0
                if effective_angle >= self.up_angle_threshold:
                    if self._attempt_descended:
                        self.partial_rep_count += 1
                        self.feedback = "Shallow rep — lower bar closer to chest."
                        self._reset_attempt_metrics()
                    else:
                        self.feedback = "Ready to lower."
                elif effective_angle < self.shallow_threshold:
                    self.feedback = "Lower further."
                else:
                    self.feedback = "Ready to lower."
        else:  # self.stage == "DOWN"
            self._down_streak = 0
            self._record_attempt_metrics(effective_angle, asymmetry_deg)

            if effective_angle >= self.up_angle_threshold:
                self._up_streak += 1
                if self._up_streak >= self.min_hold_frames:
                    self.stage = "UP"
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
                push_cue_threshold = min(
                    self.down_angle_threshold + 15.0,
                    (self.down_angle_threshold + self.up_angle_threshold) / 2.0,
                )
                if effective_angle > push_cue_threshold:
                    self.feedback = "Keep pressing!"
                else:
                    self.feedback = "Good depth! Press up."

        full_feedback = (
            self.feedback
            if not self.posture_warning
            else f"{self.feedback} ({self.posture_warning})"
        )
        return {
            "angle": round(effective_angle, 2),
            "raw_angle": round(raw_angle, 2),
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
            "phase": self.stage or "INIT",
            "tracking_valid": True,
        }

    def process_frame(
        self,
        shoulder: Point2D,
        elbow: Point2D,
        wrist: Point2D,
    ) -> dict[str, Any]:
        """Process single-arm landmarks for one frame and update bench press state."""
        elbow_angle = self.calculate_angle(shoulder, elbow, wrist)
        return self._update_state(raw_angle=elbow_angle)

    def process_bilateral_frame(
        self,
        left_shoulder: Point2D | None = None,
        left_elbow: Point2D | None = None,
        left_wrist: Point2D | None = None,
        right_shoulder: Point2D | None = None,
        right_elbow: Point2D | None = None,
        right_wrist: Point2D | None = None,
        left_visibility: float | None = None,
        right_visibility: float | None = None,
        min_visibility: float = 0.5,
    ) -> dict[str, Any]:
        """
        Process left and right arm landmarks with occlusion fallback and asymmetry detection.

        When both arms are visible, averages elbow angles and flags uneven pressing.
        When one arm is occluded or omitted, falls back cleanly to the visible arm.
        When both sides fall below ``min_visibility``, preserves state and returns
        ``tracking_valid=False``.
        """
        if not (0.0 <= min_visibility <= 1.0):
            raise ValueError("min_visibility must be between 0.0 and 1.0.")

        left_provided = any(lm is not None for lm in (left_shoulder, left_elbow, left_wrist))
        right_provided = any(lm is not None for lm in (right_shoulder, right_elbow, right_wrist))
        if not left_provided and not right_provided:
            raise ValueError("At least one side's arm landmarks (left or right) must be provided.")

        left_angle = evaluate_joint_triplet(
            left_shoulder,
            left_elbow,
            left_wrist,
            visibility=left_visibility,
            min_visibility=min_visibility,
            side_name="left",
            landmark_names="shoulder, elbow, and wrist",
        )
        right_angle = evaluate_joint_triplet(
            right_shoulder,
            right_elbow,
            right_wrist,
            visibility=right_visibility,
            min_visibility=min_visibility,
            side_name="right",
            landmark_names="shoulder, elbow, and wrist",
        )

        valid_angles = [ang for ang in (left_angle, right_angle) if ang is not None]
        if not valid_angles:
            self._down_streak = 0
            self._up_streak = 0
            self.posture_warning = None
            return {
                "angle": round(self._smoothed_angle, 2) if self._smoothed_angle is not None else None,
                "raw_angle": None,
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
                "phase": self.stage or "INIT",
                "tracking_valid": False,
            }

        raw_angle = sum(valid_angles) / len(valid_angles)
        asymmetry_deg = (
            abs(left_angle - right_angle)
            if left_angle is not None and right_angle is not None
            else None
        )
        return self._update_state(raw_angle=raw_angle, asymmetry_deg=asymmetry_deg)


BenchClass = BenchPressTracker


def run_bench_press(
    camera_index: int = 0,
    tracker: BenchPressTracker | None = None,
    max_frames: int | None = None,
    cv2_module: Any = None,
    mp_module: Any = None,
) -> int:
    """Run the interactive webcam bench-press counter."""
    active_tracker = tracker if tracker is not None else BenchPressTracker()
    return run_arm_exercise_loop(
        active_tracker,
        window_title="Bench Press Counter",
        camera_index=camera_index,
        include_hips=False,
        max_frames=max_frames,
        cv2_module=cv2_module,
        mp_module=mp_module,
    )


if __name__ == "__main__":
    run_bench_press()
