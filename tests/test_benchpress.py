from __future__ import annotations

import math

import pytest

from Benchpress import BenchClass, BenchPressTracker


def _bench_arm_landmarks(
    angle_deg: float,
    mirror_x: bool = False,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Generate synthetic (shoulder, elbow, wrist) coordinates with exact elbow angle."""
    shoulder = (0.4, 0.5)
    elbow = (0.5, 0.5)  # vector elbow->shoulder is (-0.1, 0)
    rad = math.radians(angle_deg)
    forearm_len = 0.2
    wrist = (
        elbow[0] - forearm_len * math.cos(rad),
        elbow[1] - forearm_len * math.sin(rad),
    )

    if mirror_x:
        shoulder = (1.0 - shoulder[0], shoulder[1])
        elbow = (1.0 - elbow[0], elbow[1])
        wrist = (1.0 - wrist[0], wrist[1])

    return shoulder, elbow, wrist


class TestBenchPressInitAndReset:
    def test_alias_and_default_state(self) -> None:
        assert BenchClass is BenchPressTracker
        tracker = BenchPressTracker()
        assert tracker.rep_count == 0
        assert tracker.partial_rep_count == 0
        assert tracker.stage is None
        assert tracker.is_down is False
        assert tracker.posture_warning is None
        assert tracker.rep_history == []

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"down_angle_threshold": 0.0},
            {"down_angle_threshold": 145.0, "up_angle_threshold": 145.0},
            {"down_angle_threshold": 150.0, "up_angle_threshold": 145.0},
            {"up_angle_threshold": 180.0},
            {"asymmetry_threshold": 0.0},
            {"asymmetry_threshold": float("inf")},
            {"min_hold_frames": 0},
            {"smoothing_alpha": 0.0},
            {"smoothing_alpha": 1.5},
        ],
    )
    def test_invalid_configuration_raises(self, kwargs: dict[str, float | int]) -> None:
        with pytest.raises(ValueError):
            BenchPressTracker(**kwargs)  # type: ignore[arg-type]

    def test_reset_clears_state(self) -> None:
        tracker = BenchPressTracker(min_hold_frames=2, smoothing_alpha=0.8)
        for angle in (160, 160, 50, 50, 50, 160, 160, 160):
            sh, el, wr = _bench_arm_landmarks(angle)
            tracker.process_frame(sh, el, wr)
        assert tracker.rep_count == 1
        assert len(tracker.rep_history) == 1

        tracker.reset()
        assert tracker.rep_count == 0
        assert tracker.partial_rep_count == 0
        assert tracker.stage is None
        assert tracker.is_down is False
        assert tracker.posture_warning is None
        assert tracker.rep_history == []
        assert tracker.feedback == "Lock out arms to start."


class TestBenchPressStateMachine:
    def test_bottom_only_without_lockout_never_counts_rep(self) -> None:
        tracker = BenchPressTracker()
        # Unrack from bent elbows and press to lockout must not count as a rep
        for angle in (80.0, 55.0, 155.0):
            sh, el, wr = _bench_arm_landmarks(angle)
            res = tracker.process_frame(sh, el, wr)
            assert res["reps"] == 0

        # Lowering to chest without pressing back up must NOT count a rep (fixes premature count bug)
        sh, el, wr = _bench_arm_landmarks(50.0)
        res = tracker.process_frame(sh, el, wr)
        assert res["phase"] == "DOWN"
        assert res["reps"] == 0

    def test_full_bench_press_rep_and_history(self) -> None:
        tracker = BenchPressTracker()
        sequence = [
            (160.0, "UP", 0, "Ready to lower."),
            (100.0, "UP", 0, "Lower further."),
            (55.0, "DOWN", 0, "Good depth! Press up."),
            (95.0, "DOWN", 0, "Keep pressing!"),
            (150.0, "UP", 1, "Good rep!"),
        ]

        for angle, expected_phase, expected_reps, expected_feedback in sequence:
            sh, el, wr = _bench_arm_landmarks(angle)
            res = tracker.process_frame(sh, el, wr)
            assert res["phase"] == expected_phase
            assert res["reps"] == expected_reps
            assert res["feedback"] == expected_feedback

        assert len(tracker.rep_history) == 1
        assert tracker.rep_history[0]["min_angle_deg"] == pytest.approx(55.0, abs=0.05)
        assert tracker.rep_history[0]["had_posture_warning"] is False

    def test_shallow_rep_rejected_and_tracked(self) -> None:
        tracker = BenchPressTracker()
        for angle in (160.0, 100.0, 80.0, 110.0):
            sh, el, wr = _bench_arm_landmarks(angle)
            res = tracker.process_frame(sh, el, wr)
            assert res["reps"] == 0

        sh, el, wr = _bench_arm_landmarks(155.0)
        res = tracker.process_frame(sh, el, wr)
        assert res["reps"] == 0
        assert res["partial_reps"] == 1
        assert "Shallow rep" in res["feedback"]

        for angle in (55.0, 155.0):
            sh, el, wr = _bench_arm_landmarks(angle)
            res = tracker.process_frame(sh, el, wr)
        assert res["reps"] == 1
        assert res["partial_reps"] == 1

    def test_min_hold_frames_and_ema_filter_glitches(self) -> None:
        debounced = BenchPressTracker(min_hold_frames=2)
        for angle in (160.0, 160.0, 50.0, 160.0):
            sh, el, wr = _bench_arm_landmarks(angle)
            res = debounced.process_frame(sh, el, wr)
        assert res["reps"] == 0
        assert res["phase"] == "UP"

        for angle in (50.0, 52.0, 155.0, 156.0):
            sh, el, wr = _bench_arm_landmarks(angle)
            res = debounced.process_frame(sh, el, wr)
        assert res["reps"] == 1

        smoothed = BenchPressTracker(smoothing_alpha=0.3)
        for angle in (160.0, 45.0, 160.0):
            sh, el, wr = _bench_arm_landmarks(angle)
            res = smoothed.process_frame(sh, el, wr)
        assert res["reps"] == 0

    def test_rejects_degenerate_and_nonfinite_landmarks(self) -> None:
        tracker = BenchPressTracker()
        with pytest.raises(ValueError):
            tracker.process_frame((0.5, 0.5), (0.5, 0.5), (0.7, 0.5))
        with pytest.raises(ValueError):
            tracker.process_frame((0.4, float("inf")), (0.5, 0.5), (0.7, 0.5))


class TestBenchPressBilateralAndOcclusion:
    def test_bilateral_uneven_press_warning_and_occlusion_fallback(self) -> None:
        tracker = BenchPressTracker(asymmetry_threshold=15.0)
        l_sh, l_el, l_wr = _bench_arm_landmarks(160.0)
        r_sh, r_el, r_wr = _bench_arm_landmarks(160.0, mirror_x=True)
        res = tracker.process_bilateral_frame(
            left_shoulder=l_sh,
            left_elbow=l_el,
            left_wrist=l_wr,
            right_shoulder=r_sh,
            right_elbow=r_el,
            right_wrist=r_wr,
        )
        assert res["phase"] == "UP"

        # Uneven bottom depth triggers bar-level warning while entering DOWN (avg 57.5 <= 60)
        l_sh, l_el, l_wr = _bench_arm_landmarks(45.0)
        r_sh, r_el, r_wr = _bench_arm_landmarks(70.0, mirror_x=True)
        res = tracker.process_bilateral_frame(
            left_shoulder=l_sh,
            left_elbow=l_el,
            left_wrist=l_wr,
            right_shoulder=r_sh,
            right_elbow=r_el,
            right_wrist=r_wr,
        )
        assert res["asymmetry_deg"] == pytest.approx(25.0, abs=0.05)
        assert res["posture_warning"] is not None
        assert "Uneven press" in res["posture_warning"]
        assert res["phase"] == "DOWN"

        # Full occlusion preserves DOWN state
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

        # Lockout with right arm occluded (collapsed coords) falls back cleanly and finishes rep
        l_sh, l_el, l_wr = _bench_arm_landmarks(155.0)
        res = tracker.process_bilateral_frame(
            left_shoulder=l_sh,
            left_elbow=l_el,
            left_wrist=l_wr,
            right_shoulder=(0.0, 0.0),
            right_elbow=(0.0, 0.0),
            right_wrist=(0.0, 0.0),
            left_visibility=0.9,
            right_visibility=0.1,
        )
        assert res["tracking_valid"] is True
        assert res["reps"] == 1
        assert tracker.rep_history[0]["had_posture_warning"] is True

    def test_bilateral_validation_errors(self) -> None:
        tracker = BenchPressTracker()
        with pytest.raises(ValueError):
            tracker.process_bilateral_frame()
        with pytest.raises(ValueError):
            tracker.process_bilateral_frame(right_elbow=(0.5, 0.5))
        with pytest.raises(ValueError):
            tracker.process_bilateral_frame(
                left_shoulder=(0.4, 0.5),
                left_elbow=(0.5, 0.5),
                left_wrist=(0.7, 0.5),
                right_visibility=float("nan"),
            )
