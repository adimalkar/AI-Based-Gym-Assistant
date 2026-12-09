from __future__ import annotations

import importlib
from typing import Any

from pose_geometry import Point2D, resolve_frame_point


def _extract_landmark_xy(landmark: Any) -> tuple[float, float]:
    return (float(landmark.x), float(landmark.y))


def _extract_side_visibility(landmarks: Any, indices: tuple[int, ...]) -> float | None:
    visibilities: list[float] = []
    for idx in indices:
        vis = getattr(landmarks[idx], "visibility", None)
        if vis is not None:
            visibilities.append(float(vis))
    return min(visibilities) if visibilities else None


def _draw_hud(
    cv2_mod: Any,
    image: Any,
    reps: int,
    stage: str,
    angle: float | None,
    elbow_point: Point2D | None,
    warning: str | None,
) -> None:
    height, width = image.shape[:2]

    if angle is not None and elbow_point is not None:
        text_pos = resolve_frame_point(elbow_point, width, height)
        cv2_mod.putText(
            image,
            f"{angle:.1f}",
            text_pos,
            cv2_mod.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2,
            cv2_mod.LINE_AA,
        )

    cv2_mod.rectangle(image, (0, 0), (320, 73), (245, 117, 16), -1)
    cv2_mod.putText(
        image, "REPS", (15, 12), cv2_mod.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2_mod.LINE_AA
    )
    cv2_mod.putText(
        image,
        str(reps),
        (10, 60),
        cv2_mod.FONT_HERSHEY_SIMPLEX,
        2,
        (255, 255, 255),
        2,
        cv2_mod.LINE_AA,
    )
    cv2_mod.putText(
        image, "STAGE", (155, 12), cv2_mod.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2_mod.LINE_AA
    )
    cv2_mod.putText(
        image,
        stage,
        (110, 60),
        cv2_mod.FONT_HERSHEY_SIMPLEX,
        2,
        (255, 255, 255),
        2,
        cv2_mod.LINE_AA,
    )

    if warning:
        cv2_mod.putText(
            image,
            warning,
            (10, max(95, height - 20)),
            cv2_mod.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2,
            cv2_mod.LINE_AA,
        )


def run_arm_exercise_loop(
    tracker: Any,
    window_title: str = "Mediapipe Feed",
    camera_index: int = 0,
    min_detection_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
    include_hips: bool = False,
    min_visibility: float = 0.5,
    max_frames: int | None = None,
    cv2_module: Any = None,
    mp_module: Any = None,
) -> int:
    """
    Run a resource-safe webcam pose-tracking loop for arm exercise trackers.

    Imports ``cv2`` and ``mediapipe`` lazily so tracker modules remain importable
    and testable in headless environments without a camera or GUI dependencies.
    Returns the number of processed frames.
    """
    cv2_mod = cv2_module if cv2_module is not None else importlib.import_module("cv2")
    mp_mod = mp_module if mp_module is not None else importlib.import_module("mediapipe")

    mp_drawing = mp_mod.solutions.drawing_utils
    mp_pose = mp_mod.solutions.pose

    cap = cv2_mod.VideoCapture(camera_index)
    frames_processed = 0

    try:
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open camera index {camera_index}.")

        with mp_pose.Pose(
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        ) as pose:
            while cap.isOpened():
                if max_frames is not None and frames_processed >= max_frames:
                    break

                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                frames_processed += 1
                image = cv2_mod.cvtColor(frame, cv2_mod.COLOR_BGR2RGB)
                image.flags.writeable = False
                results = pose.process(image)
                image.flags.writeable = True
                image = cv2_mod.cvtColor(image, cv2_mod.COLOR_RGB2BGR)

                result: dict[str, Any] | None = None
                display_elbow: Point2D | None = None
                pose_landmarks = getattr(results, "pose_landmarks", None)

                if pose_landmarks is not None:
                    landmarks = pose_landmarks.landmark
                    pl = mp_pose.PoseLandmark

                    l_idx = (pl.LEFT_SHOULDER.value, pl.LEFT_ELBOW.value, pl.LEFT_WRIST.value)
                    r_idx = (pl.RIGHT_SHOULDER.value, pl.RIGHT_ELBOW.value, pl.RIGHT_WRIST.value)

                    l_sh = _extract_landmark_xy(landmarks[l_idx[0]])
                    l_el = _extract_landmark_xy(landmarks[l_idx[1]])
                    l_wr = _extract_landmark_xy(landmarks[l_idx[2]])
                    r_sh = _extract_landmark_xy(landmarks[r_idx[0]])
                    r_el = _extract_landmark_xy(landmarks[r_idx[1]])
                    r_wr = _extract_landmark_xy(landmarks[r_idx[2]])

                    l_vis = _extract_side_visibility(landmarks, l_idx)
                    r_vis = _extract_side_visibility(landmarks, r_idx)

                    kwargs: dict[str, Any] = {
                        "left_shoulder": l_sh,
                        "left_elbow": l_el,
                        "left_wrist": l_wr,
                        "right_shoulder": r_sh,
                        "right_elbow": r_el,
                        "right_wrist": r_wr,
                        "left_visibility": l_vis,
                        "right_visibility": r_vis,
                        "min_visibility": min_visibility,
                    }
                    if include_hips:
                        kwargs["left_hip"] = _extract_landmark_xy(landmarks[pl.LEFT_HIP.value])
                        kwargs["right_hip"] = _extract_landmark_xy(landmarks[pl.RIGHT_HIP.value])

                    try:
                        result = tracker.process_bilateral_frame(**kwargs)
                    except ValueError:
                        result = None

                    if l_vis is None or l_vis >= min_visibility:
                        display_elbow = l_el
                    elif r_vis is None or r_vis >= min_visibility:
                        display_elbow = r_el

                reps = result["reps"] if result is not None else tracker.rep_count
                raw_stage = result.get("phase") if result is not None else getattr(tracker, "stage", None)
                stage_text = str(raw_stage) if raw_stage else "READY"
                angle_val = result.get("angle") if result is not None else None
                warning = result.get("posture_warning") if result is not None else None

                _draw_hud(cv2_mod, image, reps, stage_text, angle_val, display_elbow, warning)

                mp_drawing.draw_landmarks(
                    image,
                    pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=2),
                    mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2),
                )
                cv2_mod.imshow(window_title, image)

                if cv2_mod.waitKey(10) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        cv2_mod.destroyAllWindows()

    return frames_processed
