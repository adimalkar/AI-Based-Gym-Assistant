from __future__ import annotations

import math

import pytest

from pose_geometry import (
    calculate_angle,
    calculate_torso_lean,
    evaluate_joint_triplet,
    resolve_frame_point,
    smooth_ema,
    validate_point,
    validate_tracker_params,
    validate_visibility,
)


class TestPointAndParamValidation:
    @pytest.mark.parametrize(
        "bad_point",
        [
            "12",
            b"12",
            (True, 0.5),
            (0.5, False),
            (0.5,),
            ("abc", 0.5),
            (float("nan"), 0.5),
            (0.5, float("inf")),
            (0.5, float("-inf")),
            None,
        ],
    )
    def test_validate_point_rejects_invalid_inputs(self, bad_point: object) -> None:
        with pytest.raises(ValueError):
            validate_point(bad_point, "pt")  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"low_threshold": 0.0, "high_threshold": 140.0, "asymmetry_threshold": 15.0, "min_hold_frames": 1, "smoothing_alpha": None},
            {"low_threshold": 150.0, "high_threshold": 140.0, "asymmetry_threshold": 15.0, "min_hold_frames": 1, "smoothing_alpha": None},
            {"low_threshold": 35.0, "high_threshold": 180.0, "asymmetry_threshold": 15.0, "min_hold_frames": 1, "smoothing_alpha": None},
            {"low_threshold": 35.0, "high_threshold": 140.0, "asymmetry_threshold": float("nan"), "min_hold_frames": 1, "smoothing_alpha": None},
            {"low_threshold": 35.0, "high_threshold": 140.0, "asymmetry_threshold": float("inf"), "min_hold_frames": 1, "smoothing_alpha": None},
            {"low_threshold": 35.0, "high_threshold": 140.0, "asymmetry_threshold": -5.0, "min_hold_frames": 1, "smoothing_alpha": None},
            {"low_threshold": 35.0, "high_threshold": 140.0, "asymmetry_threshold": 15.0, "min_hold_frames": True, "smoothing_alpha": None},  # type: ignore[dict-item]
            {"low_threshold": 35.0, "high_threshold": 140.0, "asymmetry_threshold": 15.0, "min_hold_frames": 0, "smoothing_alpha": None},
            {"low_threshold": 35.0, "high_threshold": 140.0, "asymmetry_threshold": 15.0, "min_hold_frames": 1, "smoothing_alpha": float("nan")},
            {"low_threshold": 35.0, "high_threshold": 140.0, "asymmetry_threshold": 15.0, "min_hold_frames": 1, "smoothing_alpha": 1.1},
        ],
    )
    def test_validate_tracker_params_rejects_invalid_values(self, kwargs: dict[str, object]) -> None:
        with pytest.raises(ValueError):
            validate_tracker_params(**kwargs)  # type: ignore[arg-type]


class TestGeometryAndHelpers:
    def test_calculate_angle_and_torso_lean(self) -> None:
        assert calculate_angle((0, 0), (0, 1), (1, 1)) == pytest.approx(90.0)
        assert calculate_angle((0, 0), (0, 1), (0, 2)) == pytest.approx(180.0)
        assert calculate_angle((0, 0), (0, 1), (0, 0)) == pytest.approx(0.0)
        assert calculate_torso_lean((0.5, 0.2), (0.5, 0.7)) == pytest.approx(0.0)
        assert calculate_torso_lean((0.8, 0.7), (0.5, 0.7)) == pytest.approx(90.0)

    def test_calculate_angle_rejects_coincident_points(self) -> None:
        with pytest.raises(ValueError):
            calculate_angle((0.5, 0.5), (0.5, 0.5), (0.5, 0.8))

    def test_evaluate_joint_triplet_handles_absence_occlusion_and_partial(self) -> None:
        assert evaluate_joint_triplet(None, None, None, None, 0.5, "left") is None
        # Low visibility skips geometry even if coordinates are collapsed
        assert (
            evaluate_joint_triplet((0.0, 0.0), (0.0, 0.0), (0.0, 0.0), 0.2, 0.5, "left")
            is None
        )
        assert evaluate_joint_triplet((0, 0), (0, 1), (1, 1), 0.9, 0.5, "left") == pytest.approx(90.0)

        with pytest.raises(ValueError):
            evaluate_joint_triplet((0, 0), None, (1, 1), 0.9, 0.5, "left")

    def test_validate_visibility_rejects_invalid_values(self) -> None:
        assert validate_visibility(None, 0.5, "left") is True
        assert validate_visibility(0.5, 0.5, "left") is True
        assert validate_visibility(0.49, 0.5, "left") is False
        with pytest.raises(ValueError):
            validate_visibility(float("nan"), 0.5, "left")
        with pytest.raises(ValueError):
            validate_visibility(True, 0.5, "left")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            validate_visibility(0.8, 1.5, "left")

    def test_smooth_ema(self) -> None:
        assert smooth_ema(80.0, 160.0, None) == pytest.approx(80.0)
        assert smooth_ema(80.0, None, 0.3) == pytest.approx(80.0)
        assert smooth_ema(80.0, 160.0, 0.25) == pytest.approx(140.0)

    def test_resolve_frame_point_scales_and_clamps(self) -> None:
        assert resolve_frame_point((0.5, 0.25), 1280, 720) == (640, 180)
        assert resolve_frame_point((-0.2, 1.5), 1280, 720) == (0, 719)
        with pytest.raises(ValueError):
            resolve_frame_point((0.5, 0.5), 0, 720)
        with pytest.raises(ValueError):
            resolve_frame_point((math.nan, 0.5), 640, 480)
