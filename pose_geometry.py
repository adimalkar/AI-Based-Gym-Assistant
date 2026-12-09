from __future__ import annotations

import math
from collections.abc import Sequence

Point2D = Sequence[float]


def validate_point(point: Point2D, name: str) -> tuple[float, float]:
    """Validate and extract finite (x, y) coordinates from a landmark point."""
    if isinstance(point, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of two numeric coordinates, not {type(point).__name__}.")

    try:
        raw_x = point[0]
        raw_y = point[1]
    except (TypeError, IndexError, KeyError) as exc:
        raise ValueError(f"{name} must contain at least two numeric coordinates.") from exc

    if isinstance(raw_x, bool) or isinstance(raw_y, bool):
        raise ValueError(f"{name} coordinates must be numeric, not bool.")

    try:
        x = float(raw_x)
        y = float(raw_y)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain at least two numeric coordinates.") from exc

    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError(f"{name} coordinates must be finite numbers, got ({x}, {y}).")

    return (x, y)


def calculate_angle(a: Point2D, b: Point2D, c: Point2D) -> float:
    """
    Calculate the interior angle (in degrees, [0, 180]) between three points
    (a, b, c) where b is the vertex.
    """
    ax, ay = validate_point(a, "a")
    bx, by = validate_point(b, "b")
    cx, cy = validate_point(c, "c")

    bax, bay = ax - bx, ay - by
    bcx, bcy = cx - bx, cy - by

    if math.hypot(bax, bay) < 1e-9 or math.hypot(bcx, bcy) < 1e-9:
        raise ValueError("Cannot calculate angle with zero-length (coincident) landmark vectors.")

    dot = bax * bcx + bay * bcy
    cross = bax * bcy - bay * bcx
    return math.degrees(math.atan2(abs(cross), dot))


def calculate_torso_lean(shoulder: Point2D, hip: Point2D) -> float:
    """
    Calculate torso inclination angle from upright vertical in degrees ([0, 180]).

    In image coordinates, y increases downwards, so upright vertical corresponds
    to shoulder directly above hip (hip.y > shoulder.y). Horizontal camera flips
    leave the angle invariant.
    """
    sx, sy = validate_point(shoulder, "shoulder")
    hx, hy = validate_point(hip, "hip")

    dx = sx - hx
    dy = hy - sy  # positive when shoulder is above hip

    if math.hypot(dx, dy) < 1e-9:
        raise ValueError("Cannot calculate torso lean when shoulder and hip landmarks coincide.")

    return math.degrees(math.atan2(abs(dx), dy))


def validate_visibility(visibility: float | None, min_visibility: float, side_name: str) -> bool:
    """Validate visibility values and return whether a landmark group is visible."""
    if not (0.0 <= min_visibility <= 1.0):
        raise ValueError("min_visibility must be between 0.0 and 1.0.")

    if visibility is None:
        return True
    if isinstance(visibility, bool):
        raise ValueError(f"{side_name}_visibility must be numeric, not bool.")

    vis = float(visibility)
    if not math.isfinite(vis):
        raise ValueError(f"{side_name}_visibility must be finite, got {visibility}.")
    return vis >= min_visibility


def evaluate_joint_triplet(
    a: Point2D | None,
    b: Point2D | None,
    c: Point2D | None,
    visibility: float | None,
    min_visibility: float,
    side_name: str,
    landmark_names: str = "a, b, and c",
) -> float | None:
    """Validate and compute the joint angle for one body side, or None if absent/occluded."""
    is_visible = validate_visibility(visibility, min_visibility, side_name)

    landmarks = (a, b, c)
    if all(lm is None for lm in landmarks):
        return None
    if any(lm is None for lm in landmarks):
        raise ValueError(f"{side_name} side requires {landmark_names} landmarks together.")

    if not is_visible:
        return None

    assert a is not None and b is not None and c is not None
    return calculate_angle(a, b, c)


def validate_tracker_params(
    low_threshold: float,
    high_threshold: float,
    asymmetry_threshold: float,
    min_hold_frames: int,
    smoothing_alpha: float | None,
    low_name: str = "down_angle_threshold",
    high_name: str = "up_angle_threshold",
) -> None:
    """Validate shared threshold, debounce, and EMA smoothing parameters."""
    if not (0.0 < low_threshold < high_threshold < 180.0):
        raise ValueError(
            f"Thresholds must satisfy 0 < {low_name} < {high_name} < 180."
        )
    if not (math.isfinite(asymmetry_threshold) and asymmetry_threshold > 0.0):
        raise ValueError("asymmetry_threshold must be a finite positive number.")
    if isinstance(min_hold_frames, bool) or not isinstance(min_hold_frames, int) or min_hold_frames < 1:
        raise ValueError("min_hold_frames must be an integer >= 1.")
    if smoothing_alpha is not None and not (0.0 < smoothing_alpha <= 1.0):
        raise ValueError("smoothing_alpha must be in (0, 1] when provided.")


def smooth_ema(raw_value: float, previous_smoothed: float | None, alpha: float | None) -> float:
    """Apply exponential moving average smoothing when alpha is configured."""
    if alpha is None or previous_smoothed is None:
        return raw_value
    return alpha * raw_value + (1.0 - alpha) * previous_smoothed


def resolve_frame_point(landmark: Point2D, frame_width: int, frame_height: int) -> tuple[int, int]:
    """Project normalized [0, 1] landmark coordinates onto pixel coordinates of a frame."""
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("frame_width and frame_height must be positive integers.")
    nx, ny = validate_point(landmark, "landmark")
    px = max(0, min(frame_width - 1, int(round(nx * frame_width))))
    py = max(0, min(frame_height - 1, int(round(ny * frame_height))))
    return (px, py)
