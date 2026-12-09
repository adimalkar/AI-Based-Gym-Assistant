from __future__ import annotations

import math

import numpy as np
import pytest

from squat_tracker import SquatTracker


def _landmarks_for_knee_angle(
    angle_deg: float,
    lean_deg: float = 0.0,
    mirror_x: bool = False,
) -> tuple[
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
]:
    """
    Generate synthetic (shoulder, hip, knee, ankle) image coordinates (y downward)
    with exact knee angle ``angle_deg`` and torso inclination ``lean_deg``.
    """
    knee = (0.5, 0.7)
    ankle = (0.5, 0.95)  # shin points straight down: vector (0, +0.25)

    # Vector from knee to ankle is (0, +1). Rotate by angle_deg toward hip.
    rad = math.radians(angle_deg)
    thigh_len = 0.25
    hip_dx = -thigh_len * math.sin(rad)
    hip_dy = thigh_len * math.cos(rad)
    hip = (knee[0] + hip_dx, knee[1] + hip_dy)

    torso_len = 0.30
    lean_rad = math.radians(lean_deg)
    shoulder_dx = -torso_len * math.sin(lean_rad)
    shoulder_dy = -torso_len * math.cos(lean_rad)
    shoulder = (hip[0] + shoulder_dx, hip[1] + shoulder_dy)

    if mirror_x:
        shoulder = (1.0 - shoulder[0], shoulder[1])
        hip = (1.0 - hip[0], hip[1])
        knee = (1.0 - knee[0], knee[1])
        ankle = (1.0 - ankle[0], ankle[1])

    return shoulder, hip, knee, ankle


class TestSquatTrackerInitAndReset:
    def test_default_state(self) -> None:
        tracker = SquatTracker()
        assert tracker.rep_count == 0
        assert tracker.partial_rep_count == 0
        assert tracker.is_down is False
        assert tracker.posture_warning is None
        assert tracker.rep_history == []

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"down_angle_threshold": 0.0},
            {"down_angle_threshold": 160.0, "up_angle_threshold": 160.0},
            {"down_angle_threshold": 170.0, "up_angle_threshold": 160.0},
            {"up_angle_threshold": 180.0},
            {"lean_angle_threshold": 0.0},
            {"lean_angle_threshold": 180.0},
            {"asymmetry_threshold": 0.0},
            {"asymmetry_threshold": float("nan")},
            {"asymmetry_threshold": float("inf")},
            {"min_hold_frames": 0},
            {"min_hold_frames": True},
            {"smoothing_alpha": 0.0},
            {"smoothing_alpha": 1.2},
        ],
    )
    def test_invalid_configuration_raises(self, kwargs: dict[str, float | int]) -> None:
        with pytest.raises(ValueError):
            SquatTracker(**kwargs)  # type: ignore[arg-type]

    def test_reset_clears_state(self) -> None:
        tracker = SquatTracker(min_hold_frames=2, smoothing_alpha=0.8)
        for angle in (175, 85, 85, 85, 175, 175, 175):
            _, hip, knee, ankle = _landmarks_for_knee_angle(angle)
            tracker.process_frame(hip, knee, ankle)
        assert tracker.rep_count == 1
        assert len(tracker.rep_history) == 1

        tracker.reset()
        assert tracker.rep_count == 0
        assert tracker.partial_rep_count == 0
        assert tracker.is_down is False
        assert tracker.posture_warning is None
        assert tracker.rep_history == []
        assert tracker.feedback == "Stand ready."


class TestGeometryCalculations:
    def test_calculate_angle_exact_values(self) -> None:
        tracker = SquatTracker()
        assert tracker.calculate_angle((0, 0), (0, 1), (0, 2)) == pytest.approx(180.0)
        assert tracker.calculate_angle((0, 0), (0, 1), (1, 1)) == pytest.approx(90.0)
        assert tracker.calculate_angle((0, 0), (0, 1), (0, 0)) == pytest.approx(0.0)
        assert tracker.calculate_angle((1, 0), (0, 1), (0, 2)) == pytest.approx(135.0)

    def test_calculate_angle_accepts_numpy_and_3d_points(self) -> None:
        tracker = SquatTracker()
        a = np.array([0.0, 0.0, 0.2])
        b = [0.0, 1.0, 0.5]
        c = (1.0, 1.0, 0.9)
        assert tracker.calculate_angle(a, b, c) == pytest.approx(90.0)

    def test_calculate_angle_camera_flip_invariance(self) -> None:
        tracker = SquatTracker()
        _, hip_l, knee_l, ankle_l = _landmarks_for_knee_angle(78.5, mirror_x=False)
        _, hip_r, knee_r, ankle_r = _landmarks_for_knee_angle(78.5, mirror_x=True)
        assert tracker.calculate_angle(hip_l, knee_l, ankle_l) == pytest.approx(78.5)
        assert tracker.calculate_angle(hip_r, knee_r, ankle_r) == pytest.approx(78.5)

    @pytest.mark.parametrize(
        "points",
        [
            ((0.0, 0.0), (0.0, 0.0), (0.0, 1.0)),
            ((0.0, 1.0), (0.0, 0.0), (0.0, 0.0)),
            ((0.5, 0.5), (0.5, 0.5), (0.5, 0.5)),
            ((float("nan"), 0.0), (0.0, 1.0), (1.0, 1.0)),
            ((0.0, 0.0), (0.0, float("inf")), (1.0, 1.0)),
            ((0.0,), (0.0, 1.0), (1.0, 1.0)),
            ("12", (0.0, 1.0), (1.0, 1.0)),
            ((True, 0.0), (0.0, 1.0), (1.0, 1.0)),
        ],
    )
    def test_calculate_angle_rejects_degenerate_or_invalid_points(
        self, points: tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]
    ) -> None:
        tracker = SquatTracker()
        with pytest.raises(ValueError):
            tracker.calculate_angle(*points)

    def test_calculate_torso_lean_angles_and_flip_symmetry(self) -> None:
        tracker = SquatTracker()
        assert tracker.calculate_torso_lean((0.5, 0.2), (0.5, 0.6)) == pytest.approx(0.0)
        assert tracker.calculate_torso_lean((0.3, 0.4), (0.5, 0.6)) == pytest.approx(45.0)
        assert tracker.calculate_torso_lean((0.7, 0.4), (0.5, 0.6)) == pytest.approx(45.0)
        assert tracker.calculate_torso_lean((0.8, 0.6), (0.5, 0.6)) == pytest.approx(90.0)
        # Shoulder slightly below hip should exceed 90 deg rather than clamping dy to 1e-5
        assert tracker.calculate_torso_lean((0.7, 0.8), (0.5, 0.6)) == pytest.approx(135.0)
        assert tracker.calculate_torso_lean((0.5, 0.9), (0.5, 0.6)) == pytest.approx(180.0)

    def test_calculate_torso_lean_rejects_coincident_or_nonfinite(self) -> None:
        tracker = SquatTracker()
        with pytest.raises(ValueError):
            tracker.calculate_torso_lean((0.5, 0.5), (0.5, 0.5))
        with pytest.raises(ValueError):
            tracker.calculate_torso_lean((float("nan"), 0.2), (0.5, 0.6))


class TestSingleSideRepCounting:
    def test_full_squat_rep_and_history(self) -> None:
        tracker = SquatTracker()
        sequence = [
            (175.0, 10.0, "UP", 0, "Ready"),
            (130.0, 20.0, "UP", 0, "Go lower."),
            (90.0, 30.0, "DOWN", 0, "Good depth! Push up."),
            # Holding at bottom should keep "Good depth! Push up." instead of resetting to "Ready"
            (82.0, 32.0, "DOWN", 0, "Good depth! Push up."),
            (120.0, 22.0, "DOWN", 0, "Keep pushing!"),
            (160.0, 12.0, "UP", 1, "Good rep!"),
        ]

        for angle, lean, expected_phase, expected_reps, expected_feedback in sequence:
            shoulder, hip, knee, ankle = _landmarks_for_knee_angle(angle, lean_deg=lean)
            res = tracker.process_frame(hip, knee, ankle, shoulder=shoulder)
            assert res["phase"] == expected_phase
            assert res["reps"] == expected_reps
            assert res["feedback"] == expected_feedback
            assert res["angle"] == pytest.approx(angle, abs=0.05)
            assert res["torso_lean_deg"] == pytest.approx(lean, abs=0.05)

        assert len(tracker.rep_history) == 1
        rep = tracker.rep_history[0]
        assert rep["rep"] == 1
        assert rep["min_angle_deg"] == pytest.approx(82.0, abs=0.05)
        assert rep["max_torso_lean_deg"] == pytest.approx(32.0, abs=0.05)
        assert rep["had_posture_warning"] is False

    def test_partial_rep_is_rejected_and_tracked(self) -> None:
        tracker = SquatTracker()
        for angle in (175.0, 135.0, 110.0, 140.0):
            _, hip, knee, ankle = _landmarks_for_knee_angle(angle)
            res = tracker.process_frame(hip, knee, ankle)
            assert res["reps"] == 0
            assert res["phase"] == "UP"

        _, hip, knee, ankle = _landmarks_for_knee_angle(170.0)
        res = tracker.process_frame(hip, knee, ankle)
        assert res["reps"] == 0
        assert res["partial_reps"] == 1
        assert "Shallow rep" in res["feedback"]

        # Subsequent full rep still counts cleanly
        for angle in (85.0, 170.0):
            _, hip, knee, ankle = _landmarks_for_knee_angle(angle)
            res = tracker.process_frame(hip, knee, ankle)
        assert res["reps"] == 1
        assert res["partial_reps"] == 1

    def test_min_hold_frames_rejects_single_frame_glitch(self) -> None:
        tracker = SquatTracker(min_hold_frames=2)
        for angle in (175.0, 80.0, 175.0):
            _, hip, knee, ankle = _landmarks_for_knee_angle(angle)
            res = tracker.process_frame(hip, knee, ankle)
        assert res["reps"] == 0
        assert res["phase"] == "UP"

        # Two consecutive frames down and two up completes the rep
        for angle in (85.0, 84.0, 165.0, 170.0):
            _, hip, knee, ankle = _landmarks_for_knee_angle(angle)
            res = tracker.process_frame(hip, knee, ankle)
        assert res["reps"] == 1
        assert res["phase"] == "UP"

    def test_ema_smoothing_filters_transient_spike(self) -> None:
        tracker = SquatTracker(smoothing_alpha=0.3)
        for angle in (175.0, 80.0, 175.0):
            _, hip, knee, ankle = _landmarks_for_knee_angle(angle)
            res = tracker.process_frame(hip, knee, ankle)
        assert res["reps"] == 0
        assert res["phase"] == "UP"
        assert res["raw_angle"] == pytest.approx(175.0, abs=0.05)

        # Sustained descent passes threshold even with smoothing (6 frames brings 155 -> 88.8 <= 90)
        for _ in range(6):
            _, hip, knee, ankle = _landmarks_for_knee_angle(80.0)
            res = tracker.process_frame(hip, knee, ankle)
        assert res["phase"] == "DOWN"

        for _ in range(7):
            _, hip, knee, ankle = _landmarks_for_knee_angle(175.0)
            res = tracker.process_frame(hip, knee, ankle)
        assert res["reps"] == 1

    def test_excessive_forward_lean_warning_and_recovery(self) -> None:
        tracker = SquatTracker()
        shoulder, hip, knee, ankle = _landmarks_for_knee_angle(85.0, lean_deg=55.0)
        res = tracker.process_frame(hip, knee, ankle, shoulder=shoulder)
        assert res["posture_warning"] is not None
        assert "torso lean" in res["posture_warning"]
        assert "Keep chest up!" in res["feedback"]

        shoulder, hip, knee, ankle = _landmarks_for_knee_angle(170.0, lean_deg=10.0)
        res = tracker.process_frame(hip, knee, ankle, shoulder=shoulder)
        assert res["posture_warning"] is None
        assert res["reps"] == 1
        assert tracker.rep_history[0]["had_posture_warning"] is True

    def test_custom_down_threshold_above_100_keeps_depth_cue_while_below_threshold(self) -> None:
        tracker = SquatTracker(down_angle_threshold=110.0, up_angle_threshold=160.0)
        for angle, expected_feedback in (
            (165.0, "Ready"),
            (105.0, "Good depth! Push up."),
            (108.0, "Good depth! Push up."),
            (125.0, "Keep pushing!"),
            (162.0, "Good rep!"),
        ):
            _, hip, knee, ankle = _landmarks_for_knee_angle(angle)
            res = tracker.process_frame(hip, knee, ankle)
            assert res["feedback"] == expected_feedback
        assert tracker.rep_count == 1


class TestBilateralTrackingAndOcclusion:
    def test_bilateral_symmetry_and_asymmetry_warning(self) -> None:
        tracker = SquatTracker(asymmetry_threshold=15.0)
        l_sh, l_hip, l_knee, l_ank = _landmarks_for_knee_angle(85.0, lean_deg=20.0)
        r_sh, r_hip, r_knee, r_ank = _landmarks_for_knee_angle(110.0, lean_deg=20.0, mirror_x=True)

        res = tracker.process_bilateral_frame(
            left_hip=l_hip,
            left_knee=l_knee,
            left_ankle=l_ank,
            right_hip=r_hip,
            right_knee=r_knee,
            right_ankle=r_ank,
            left_shoulder=l_sh,
            right_shoulder=r_sh,
        )
        assert res["angle"] == pytest.approx(97.5, abs=0.05)
        assert res["asymmetry_deg"] == pytest.approx(25.0, abs=0.05)
        assert res["posture_warning"] is not None
        assert "Uneven knee flexion" in res["posture_warning"]
        assert res["phase"] == "UP"

        # Symmetric depth enters DOWN cleanly
        l_sh, l_hip, l_knee, l_ank = _landmarks_for_knee_angle(85.0, lean_deg=20.0)
        r_sh, r_hip, r_knee, r_ank = _landmarks_for_knee_angle(87.0, lean_deg=20.0, mirror_x=True)
        res = tracker.process_bilateral_frame(
            left_hip=l_hip,
            left_knee=l_knee,
            left_ankle=l_ank,
            right_hip=r_hip,
            right_knee=r_knee,
            right_ankle=r_ank,
            left_shoulder=l_sh,
            right_shoulder=r_sh,
        )
        assert res["asymmetry_deg"] == pytest.approx(2.0, abs=0.05)
        assert res["posture_warning"] is None
        assert res["phase"] == "DOWN"

    def test_single_side_occlusion_fallback_preserves_rep_counting(self) -> None:
        tracker = SquatTracker()
        # Frame 1: both sides visible; frames 2-3: right side occluded with collapsed coords
        _, r_hip_ok, r_knee_ok, r_ank_ok = _landmarks_for_knee_angle(175.0, mirror_x=True)
        frames = (
            (175.0, 0.9, r_hip_ok, r_knee_ok, r_ank_ok),
            (85.0, 0.1, (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
            (170.0, 0.2, (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
        )
        for angle, r_vis, r_hip, r_knee, r_ank in frames:
            l_sh, l_hip, l_knee, l_ank = _landmarks_for_knee_angle(angle, lean_deg=15.0)
            res = tracker.process_bilateral_frame(
                left_hip=l_hip,
                left_knee=l_knee,
                left_ankle=l_ank,
                right_hip=r_hip,
                right_knee=r_knee,
                right_ankle=r_ank,
                left_shoulder=l_sh,
                left_visibility=0.95,
                right_visibility=r_vis,
                min_visibility=0.5,
            )
            assert res["tracking_valid"] is True

        assert res["reps"] == 1
        assert res["asymmetry_deg"] is None

    def test_full_occlusion_preserves_state_without_corrupting_reps(self) -> None:
        tracker = SquatTracker()
        _, l_hip, l_knee, l_ank = _landmarks_for_knee_angle(85.0)
        res = tracker.process_bilateral_frame(
            left_hip=l_hip,
            left_knee=l_knee,
            left_ankle=l_ank,
            left_visibility=0.95,
        )
        assert res["phase"] == "DOWN"

        # Occluded frame should keep phase == DOWN and rep_count == 0
        occ = tracker.process_bilateral_frame(
            left_hip=l_hip,
            left_knee=l_knee,
            left_ankle=l_ank,
            left_visibility=0.1,
            min_visibility=0.5,
        )
        assert occ["tracking_valid"] is False
        assert occ["phase"] == "DOWN"
        assert occ["reps"] == 0
        assert "occluded" in occ["feedback"].lower()

        # Re-appearing standing completes the rep
        _, l_hip, l_knee, l_ank = _landmarks_for_knee_angle(170.0)
        res = tracker.process_bilateral_frame(
            left_hip=l_hip,
            left_knee=l_knee,
            left_ankle=l_ank,
            left_visibility=0.95,
        )
        assert res["tracking_valid"] is True
        assert res["reps"] == 1

    def test_bilateral_validation_errors(self) -> None:
        tracker = SquatTracker()
        with pytest.raises(ValueError):
            tracker.process_bilateral_frame()
        with pytest.raises(ValueError):
            tracker.process_bilateral_frame(left_hip=(0.5, 0.5))
        with pytest.raises(ValueError):
            tracker.process_bilateral_frame(
                left_hip=(0.5, 0.5),
                left_knee=(0.5, 0.7),
                left_ankle=(0.5, 0.9),
                min_visibility=1.5,
            )
        with pytest.raises(ValueError):
            tracker.process_bilateral_frame(
                left_hip=(0.5, 0.5),
                left_knee=(0.5, 0.7),
                left_ankle=(0.5, 0.9),
                left_visibility=float("nan"),
            )
