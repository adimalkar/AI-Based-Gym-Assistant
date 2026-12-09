from __future__ import annotations

from typing import Any

from pose_geometry import (
    Point2D,
    calculate_angle as _calculate_angle,
    calculate_torso_lean as _calculate_torso_lean,
    evaluate_joint_triplet,
    smooth_ema,
    validate_tracker_params,
)
from pose_video import run_arm_exercise_loop


class CurlTracker:
    """
    Tracks and analyzes bicep curl form using pose estimation landmarks.

    Monitors the shoulder-elbow-wrist angle to detect full elbow extension and peak
    flexion, optionally evaluates torso inclination to flag back swing, supports
    bilateral symmetry checks and occlusion fallback, rejects partial curls, and
    counts valid repetitions.
    """

    def __init__(
        self,
        curl_angle_threshold: float = 35.0,
        extend_angle_threshold: float = 140.0,
        lean_angle_threshold: float = 25.0,
        asymmetry_threshold: float = 15.0,
        min_hold_frames: int = 1,
        smoothing_alpha: float | None = None,
    ) -> None:
        validate_tracker_params(
            low_threshold=curl_angle_threshold,
            high_threshold=extend_angle_threshold,
            asymmetry_threshold=asymmetry_threshold,
            min_hold_frames=min_hold_frames,
            smoothing_alpha=smoothing_alpha,
            low_name="curl_angle_threshold",
            high_name="extend_angle_threshold",
        )
        if not (0.0 < lean_angle_threshold < 180.0):
            raise ValueError("lean_angle_threshold must be strictly between 0 and 180.")

        self.curl_angle_threshold = float(curl_angle_threshold)
        self.extend_angle_threshold = float(extend_angle_threshold)
        self.shallow_threshold = max(
            self.curl_angle_threshold,
            min(self.extend_angle_threshold - 15.0, self.extend_angle_threshold * 0.85),
        )
        self.lean_angle_threshold = float(lean_angle_threshold)
        self.asymmetry_threshold = float(asymmetry_threshold)
        self.min_hold_frames = int(min_hold_frames)
        self.smoothing_alpha = float(smoothing_alpha) if smoothing_alpha is not None else None

        self.rep_count = 0
        self.partial_rep_count = 0
        self.stage: str | None = None
        self.feedback = "Extend arm to start."
        self.posture_warning: str | None = None
        self.rep_history: list[dict[str, Any]] = []

        self._smoothed_angle: float | None = None
        self._curl_streak = 0
        self._extend_streak = 0
        self._attempt_curled = False
        self._attempt_min_angle: float | None = None
        self._attempt_max_lean: float | None = None
        self._attempt_max_asymmetry: float | None = None
        self._attempt_had_warning = False

    def reset(self) -> None:
        """Reset repetition counters, history, and phase-tracking state."""
        self.rep_count = 0
        self.partial_rep_count = 0
        self.stage = None
        self.feedback = "Extend arm to start."
        self.posture_warning = None
        self.rep_history.clear()
        self._smoothed_angle = None
        self._curl_streak = 0
        self._extend_streak = 0
        self._reset_attempt_metrics()

    def _reset_attempt_metrics(self) -> None:
        self._attempt_curled = False
        self._attempt_min_angle = None
        self._attempt_max_lean = None
        self._attempt_max_asymmetry = None
        self._attempt_had_warning = False

    def calculate_angle(self, a: Point2D, b: Point2D, c: Point2D) -> float:
        """
        Calculate the interior angle (in degrees, [0, 180]) between three points
        (a, b, c) where b is the vertex.
        """
        return _calculate_angle(a, b, c)

    def calculate_torso_lean(self, shoulder: Point2D, hip: Point2D) -> float:
        """Calculate torso inclination from upright vertical in degrees ([0, 180])."""
        return _calculate_torso_lean(shoulder, hip)

    def _evaluate_side(
        self,
        shoulder: Point2D | None,
        elbow: Point2D | None,
        wrist: Point2D | None,
        hip: Point2D | None,
        visibility: float | None,
        min_visibility: float,
        side_name: str,
    ) -> tuple[float, float | None] | None:
        """Validate and compute (elbow_angle, torso_lean) for one arm, or None if absent/occluded."""
        angle = evaluate_joint_triplet(
            shoulder,
            elbow,
            wrist,
            visibility=visibility,
            min_visibility=min_visibility,
            side_name=side_name,
            landmark_names="shoulder, elbow, and wrist",
        )
        if angle is None:
            return None

        assert shoulder is not None
        lean = self.calculate_torso_lean(shoulder, hip) if hip is not None else None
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
        lean_angle: float | None = None,
        asymmetry_deg: float | None = None,
    ) -> dict[str, Any]:
        effective_angle = smooth_ema(raw_angle, self._smoothed_angle, self.smoothing_alpha)
        self._smoothed_angle = effective_angle

        warnings: list[str] = []
        rounded_lean = round(lean_angle, 2) if lean_angle is not None else None
        if rounded_lean is not None and rounded_lean > self.lean_angle_threshold:
            warnings.append("Minimize body swing! Keep torso upright.")

        rounded_asymmetry = round(asymmetry_deg, 2) if asymmetry_deg is not None else None
        if rounded_asymmetry is not None and rounded_asymmetry > self.asymmetry_threshold:
            warnings.append("Uneven arm curl detected — keep both arms synchronized.")

        self.posture_warning = " ".join(warnings) if warnings else None

        if self.stage is None:
            self._curl_streak = 0
            if effective_angle >= self.extend_angle_threshold:
                self._extend_streak += 1
                if self._extend_streak >= self.min_hold_frames:
                    self.stage = "DOWN"
                    self._extend_streak = 0
                    self.feedback = "Ready to curl."
                else:
                    self.feedback = "Hold extension..."
            else:
                self._extend_streak = 0
                self.feedback = "Extend arm to start."
        elif self.stage == "DOWN":
            self._extend_streak = 0
            if effective_angle < self.shallow_threshold or effective_angle <= self.curl_angle_threshold:
                self._attempt_curled = True
                self._record_attempt_metrics(effective_angle, lean_angle, asymmetry_deg)

            if effective_angle <= self.curl_angle_threshold:
                self._curl_streak += 1
                if self._curl_streak >= self.min_hold_frames:
                    self.stage = "UP"
                    self._curl_streak = 0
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
                    self.feedback = "Hold peak curl..."
            else:
                self._curl_streak = 0
                if effective_angle >= self.extend_angle_threshold:
                    if self._attempt_curled:
                        self.partial_rep_count += 1
                        self.feedback = "Incomplete curl — flex higher next time."
                        self._reset_attempt_metrics()
                    else:
                        self.feedback = "Ready to curl."
                elif effective_angle < self.shallow_threshold:
                    self.feedback = "Curl higher."
                else:
                    self.feedback = "Ready to curl."
        else:  # self.stage == "UP"
            self._curl_streak = 0
            if effective_angle >= self.extend_angle_threshold:
                self._extend_streak += 1
                if self._extend_streak >= self.min_hold_frames:
                    self.stage = "DOWN"
                    self._extend_streak = 0
                    self.feedback = "Ready for next rep."
                else:
                    self.feedback = "Hold extension..."
            else:
                self._extend_streak = 0
                self.feedback = "Lower arm fully."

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
            "min_curl_angle": (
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
        hip: Point2D | None = None,
    ) -> dict[str, Any]:
        """Process single-arm landmarks for one frame and update curl state."""
        elbow_angle = self.calculate_angle(shoulder, elbow, wrist)
        lean_angle = self.calculate_torso_lean(shoulder, hip) if hip is not None else None
        return self._update_state(raw_angle=elbow_angle, lean_angle=lean_angle)

    def process_bilateral_frame(
        self,
        left_shoulder: Point2D | None = None,
        left_elbow: Point2D | None = None,
        left_wrist: Point2D | None = None,
        right_shoulder: Point2D | None = None,
        right_elbow: Point2D | None = None,
        right_wrist: Point2D | None = None,
        left_hip: Point2D | None = None,
        right_hip: Point2D | None = None,
        left_visibility: float | None = None,
        right_visibility: float | None = None,
        min_visibility: float = 0.5,
    ) -> dict[str, Any]:
        """
        Process left and right arm landmarks with occlusion fallback and asymmetry detection.

        When both arms are visible, averages elbow angles and checks bilateral symmetry.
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

        left_res = self._evaluate_side(
            left_shoulder, left_elbow, left_wrist, left_hip, left_visibility, min_visibility, "left"
        )
        right_res = self._evaluate_side(
            right_shoulder,
            right_elbow,
            right_wrist,
            right_hip,
            right_visibility,
            min_visibility,
            "right",
        )

        valid_sides = [res for res in (left_res, right_res) if res is not None]
        if not valid_sides:
            self._curl_streak = 0
            self._extend_streak = 0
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
                "min_curl_angle": (
                    round(self._attempt_min_angle, 2)
                    if self._attempt_min_angle is not None
                    else None
                ),
                "feedback": "Landmarks occluded — hold position.",
                "phase": self.stage or "INIT",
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


CurlClass = CurlTracker


def run_curl_counter(
    camera_index: int = 0,
    tracker: CurlTracker | None = None,
    max_frames: int | None = None,
    cv2_module: Any = None,
    mp_module: Any = None,
) -> int:
    """Run the interactive webcam bicep-curl counter."""
    active_tracker = tracker if tracker is not None else CurlTracker()
    return run_arm_exercise_loop(
        active_tracker,
        window_title="Curl Counter",
        camera_index=camera_index,
        include_hips=True,
        max_frames=max_frames,
        cv2_module=cv2_module,
        mp_module=mp_module,
    )


if __name__ == "__main__":
    run_curl_counter()
