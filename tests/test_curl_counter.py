from __future__ import annotations

import math

import pytest

from CurlCounter import CurlClass, CurlTracker


def _arm_landmarks_for_angle(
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
    Generate synthetic (shoulder, elbow, wrist, hip) coordinates with exact
    elbow angle ``angle_deg`` and torso inclination ``lean_deg``.
    """
    shoulder = (0.5, 0.35)
    elbow = (0.5, 0.60)  # vector elbow->shoulder is (0, -0.25)

    rad = math.radians(angle_deg)
    forearm_len = 0.25
    wrist = (
        elbow[0] + forearm_len * math.sin(rad),
        elbow[1] - forearm_len * math.cos(rad),
    )

    torso_len = 0.30
    lean_rad = math.radians(lean_deg)
    hip = (
        shoulder[0] - torso_len * math.sin(lean_rad),
        shoulder[1] + torso_len * math.cos(lean_rad),
    )

    if mirror_x:
        shoulder = (1.0 - shoulder[0], shoulder[1])
        elbow = (1.0 - elbow[0], elbow[1])
        wrist = (1.0 - wrist[0], wrist[1])
        hip = (1.0 - hip[0], hip[1])

    return shoulder, elbow, wrist, hip


class TestCurlTrackerInitAndReset:
    def test_alias_and_default_state(self) -> None:
        assert CurlClass is CurlTracker
        tracker = CurlTracker()
        assert tracker.rep_count == 0
        assert tracker.partial_rep_count == 0
        assert tracker.stage is None
        assert tracker.posture_warning is None
        assert tracker.rep_history == []

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"curl_angle_threshold": 0.0},
            {"curl_angle_threshold": 140.0, "extend_angle_threshold": 140.0},
            {"curl_angle_threshold": 150.0, "extend_angle_threshold": 140.0},
            {"extend_angle_threshold": 180.0},
            {"lean_angle_threshold": 0.0},
            {"lean_angle_threshold": 180.0},
            {"asymmetry_threshold": 0.0},
            {"asymmetry_threshold": float("nan")},
            {"min_hold_frames": 0},
            {"smoothing_alpha": 0.0},
            {"smoothing_alpha": 1.2},
        ],
    )
    def test_invalid_configuration_raises(self, kwargs: dict[str, float | int]) -> None:
        with pytest.raises(ValueError):
            CurlTracker(**kwargs)  # type: ignore[arg-type]

    def test_reset_clears_state(self) -> None:
        tracker = CurlTracker(min_hold_frames=2, smoothing_alpha=0.8)
        for angle in (160, 160, 30, 30, 30, 30):
            sh, el, wr, _ = _arm_landmarks_for_angle(angle)
            tracker.process_frame(sh, el, wr)
        assert tracker.rep_count == 1
        assert len(tracker.rep_history) == 1

        tracker.reset()
        assert tracker.rep_count == 0
        assert tracker.partial_rep_count == 0
        assert tracker.stage is None
        assert tracker.posture_warning is None
        assert tracker.rep_history == []
        assert tracker.feedback == "Extend arm to start."


class TestCurlRepStateMachine:
    def test_starting_mid_curl_does_not_count_until_extended(self) -> None:
        tracker = CurlTracker()
        for angle in (30.0, 28.0, 90.0):
            sh, el, wr, _ = _arm_landmarks_for_angle(angle)
            res = tracker.process_frame(sh, el, wr)
            assert res["reps"] == 0
            assert res["phase"] == "INIT"

        sh, el, wr, _ = _arm_landmarks_for_angle(155.0)
        res = tracker.process_frame(sh, el, wr)
        assert res["phase"] == "DOWN"
        assert res["reps"] == 0

    def test_full_curl_rep_and_incomplete_extension_guard(self) -> None:
        tracker = CurlTracker()
        sequence = [
            (160.0, 5.0, "DOWN", 0, "Ready to curl."),
            (95.0, 10.0, "DOWN", 0, "Curl higher."),
            (32.0, 12.0, "UP", 1, "Good rep!"),
            # Holding at peak or half-lowering without full extension must not double-count
            (30.0, 12.0, "UP", 1, "Lower arm fully."),
            (85.0, 10.0, "UP", 1, "Lower arm fully."),
            (30.0, 10.0, "UP", 1, "Lower arm fully."),
            # Full extension resets stage to DOWN for next rep
            (150.0, 5.0, "DOWN", 1, "Ready for next rep."),
            (34.0, 8.0, "UP", 2, "Good rep!"),
        ]

        for angle, lean, expected_phase, expected_reps, expected_feedback in sequence:
            sh, el, wr, hip = _arm_landmarks_for_angle(angle, lean_deg=lean)
            res = tracker.process_frame(sh, el, wr, hip=hip)
            assert res["phase"] == expected_phase
            assert res["reps"] == expected_reps
            assert res["feedback"] == expected_feedback

        assert len(tracker.rep_history) == 2
        assert tracker.rep_history[0]["min_angle_deg"] == pytest.approx(32.0, abs=0.05)
        assert tracker.rep_history[0]["max_torso_lean_deg"] == pytest.approx(12.0, abs=0.05)
        assert tracker.rep_history[0]["had_posture_warning"] is False

    def test_partial_curl_rejected_and_tracked(self) -> None:
        tracker = CurlTracker()
        for angle in (160.0, 100.0, 65.0, 105.0):
            sh, el, wr, _ = _arm_landmarks_for_angle(angle)
            res = tracker.process_frame(sh, el, wr)
            assert res["reps"] == 0

        sh, el, wr, _ = _arm_landmarks_for_angle(155.0)
        res = tracker.process_frame(sh, el, wr)
        assert res["reps"] == 0
        assert res["partial_reps"] == 1
        assert "Incomplete curl" in res["feedback"]

        # Subsequent full curl counts cleanly
        sh, el, wr, _ = _arm_landmarks_for_angle(30.0)
        res = tracker.process_frame(sh, el, wr)
        assert res["reps"] == 1
        assert res["partial_reps"] == 1

    def test_min_hold_frames_and_ema_filter_glitches(self) -> None:
        debounced = CurlTracker(min_hold_frames=2)
        for angle in (160.0, 160.0, 25.0, 160.0):
            sh, el, wr, _ = _arm_landmarks_for_angle(angle)
            res = debounced.process_frame(sh, el, wr)
        assert res["reps"] == 0
        assert res["phase"] == "DOWN"

        for angle in (30.0, 30.0):
            sh, el, wr, _ = _arm_landmarks_for_angle(angle)
            res = debounced.process_frame(sh, el, wr)
        assert res["reps"] == 1

        smoothed = CurlTracker(smoothing_alpha=0.3)
        for angle in (160.0, 20.0, 160.0):
            sh, el, wr, _ = _arm_landmarks_for_angle(angle)
            res = smoothed.process_frame(sh, el, wr)
        assert res["reps"] == 0

    def test_torso_swing_warning_and_degenerate_landmarks(self) -> None:
        tracker = CurlTracker(lean_angle_threshold=20.0)
        sh, el, wr, hip = _arm_landmarks_for_angle(160.0, lean_deg=5.0)
        tracker.process_frame(sh, el, wr, hip=hip)

        sh, el, wr, hip = _arm_landmarks_for_angle(30.0, lean_deg=32.0)
        res = tracker.process_frame(sh, el, wr, hip=hip)
        assert res["reps"] == 1
        assert res["posture_warning"] is not None
        assert "body swing" in res["posture_warning"].lower()
        assert tracker.rep_history[0]["had_posture_warning"] is True

        with pytest.raises(ValueError):
            tracker.process_frame((0.5, 0.5), (0.5, 0.5), (0.5, 0.8))
        with pytest.raises(ValueError):
            tracker.process_frame((float("nan"), 0.3), (0.5, 0.6), (0.5, 0.8))


class TestCurlBilateralAndOcclusion:
    def test_bilateral_asymmetry_warning_and_occlusion_fallback(self) -> None:
        tracker = CurlTracker(asymmetry_threshold=15.0)
        l_sh, l_el, l_wr, l_hip = _arm_landmarks_for_angle(160.0)
        r_sh, r_el, r_wr, r_hip = _arm_landmarks_for_angle(160.0, mirror_x=True)
        res = tracker.process_bilateral_frame(
            left_shoulder=l_sh,
            left_elbow=l_el,
            left_wrist=l_wr,
            right_shoulder=r_sh,
            right_elbow=r_el,
            right_wrist=r_wr,
            left_hip=l_hip,
            right_hip=r_hip,
        )
        assert res["phase"] == "DOWN"
        assert res["asymmetry_deg"] == pytest.approx(0.0)

        # Uneven curl triggers asymmetry warning and does not reach peak avg <= 35
        l_sh, l_el, l_wr, _ = _arm_landmarks_for_angle(30.0)
        r_sh, r_el, r_wr, _ = _arm_landmarks_for_angle(75.0, mirror_x=True)
        res = tracker.process_bilateral_frame(
            left_shoulder=l_sh,
            left_elbow=l_el,
            left_wrist=l_wr,
            right_shoulder=r_sh,
            right_elbow=r_el,
            right_wrist=r_wr,
        )
        assert res["asymmetry_deg"] == pytest.approx(45.0, abs=0.05)
        assert res["posture_warning"] is not None
        assert "Uneven arm curl" in res["posture_warning"]
        assert res["reps"] == 0

        # Full occlusion preserves stage=DOWN and rep_count=0
        occ = tracker.process_bilateral_frame(
            left_shoulder=l_sh,
            left_elbow=l_el,
            left_wrist=l_wr,
            left_visibility=0.1,
            min_visibility=0.5,
        )
        assert occ["tracking_valid"] is False
        assert occ["phase"] == "DOWN"
        assert occ["reps"] == 0

        # Right side occluded with collapsed coords -> falls back to visible left arm and finishes rep
        res = tracker.process_bilateral_frame(
            left_shoulder=l_sh,
            left_elbow=l_el,
            left_wrist=l_wr,
            right_shoulder=(0.0, 0.0),
            right_elbow=(0.0, 0.0),
            right_wrist=(0.0, 0.0),
            left_visibility=0.95,
            right_visibility=0.1,
        )
        assert res["tracking_valid"] is True
        assert res["asymmetry_deg"] is None
        assert res["reps"] == 1

    def test_bilateral_validation_errors(self) -> None:
        tracker = CurlTracker()
        with pytest.raises(ValueError):
            tracker.process_bilateral_frame()
        with pytest.raises(ValueError):
            tracker.process_bilateral_frame(left_shoulder=(0.5, 0.3))
        with pytest.raises(ValueError):
            tracker.process_bilateral_frame(
                left_shoulder=(0.5, 0.3),
                left_elbow=(0.5, 0.6),
                left_wrist=(0.5, 0.8),
                min_visibility=-0.1,
            )
