from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from types import SimpleNamespace
from typing import Any

import pytest

from Benchpress import BenchPressTracker, run_bench_press
from CurlCounter import CurlTracker, run_curl_counter
from pose_video import run_arm_exercise_loop
from tests.test_benchpress import _bench_arm_landmarks
from tests.test_curl_counter import _arm_landmarks_for_angle


class _FakePoseLandmark(IntEnum):
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_HIP = 23
    RIGHT_HIP = 24


@dataclass
class _FakeLandmark:
    x: float
    y: float
    visibility: float = 0.95


class _FakeFrame:
    def __init__(self, width: int = 1280, height: int = 720) -> None:
        self.shape = (height, width, 3)
        self.flags = SimpleNamespace(writeable=True)


class _FakeCapture:
    def __init__(self, reads: list[tuple[bool, Any]], opened: bool = True) -> None:
        self._reads = list(reads)
        self._opened = opened
        self.released = False

    def isOpened(self) -> bool:
        return self._opened

    def read(self) -> tuple[bool, Any]:
        if not self._reads:
            return (False, None)
        return self._reads.pop(0)

    def release(self) -> None:
        self.released = True


class _FakeCv2:
    COLOR_BGR2RGB = 1
    COLOR_RGB2BGR = 2
    FONT_HERSHEY_SIMPLEX = 0
    LINE_AA = 16

    def __init__(self, capture: _FakeCapture, quit_after: int | None = None) -> None:
        self._capture = capture
        self._quit_after = quit_after
        self._wait_calls = 0
        self.destroyed = False
        self.put_text_calls: list[tuple[str, tuple[int, int]]] = []

    def VideoCapture(self, _index: int) -> _FakeCapture:
        return self._capture

    def cvtColor(self, frame: Any, _code: int) -> Any:
        if frame is None:
            raise AssertionError("cvtColor should never be called with None frame")
        return frame

    def putText(self, _img: Any, text: str, org: tuple[int, int], *_args: Any) -> None:
        assert isinstance(text, str)
        self.put_text_calls.append((text, org))

    def rectangle(self, *_args: Any) -> None:
        return None

    def imshow(self, *_args: Any) -> None:
        return None

    def waitKey(self, _delay: int) -> int:
        self._wait_calls += 1
        if self._quit_after is not None and self._wait_calls >= self._quit_after:
            return ord("q")
        return 0

    def destroyAllWindows(self) -> None:
        self.destroyed = True


class _FakePoseSession:
    def __init__(self, results: list[Any], raise_on_process: bool = False) -> None:
        self._results = list(results)
        self._raise_on_process = raise_on_process

    def __enter__(self) -> _FakePoseSession:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def process(self, _image: Any) -> Any:
        if self._raise_on_process:
            raise RuntimeError("pose failure")
        if not self._results:
            return SimpleNamespace(pose_landmarks=None)
        return self._results.pop(0)


def _make_fake_mp(results: list[Any], raise_on_process: bool = False) -> Any:
    return SimpleNamespace(
        solutions=SimpleNamespace(
            drawing_utils=SimpleNamespace(
                DrawingSpec=lambda **_kw: None,
                draw_landmarks=lambda *_args, **_kw: None,
            ),
            pose=SimpleNamespace(
                POSE_CONNECTIONS=[],
                PoseLandmark=_FakePoseLandmark,
                Pose=lambda **_kw: _FakePoseSession(results, raise_on_process=raise_on_process),
            ),
        )
    )


def _pose_result_from_curl_angle(
    angle_deg: float,
    right_wrist_vis: float = 0.95,
) -> Any:
    l_sh, l_el, l_wr, l_hip = _arm_landmarks_for_angle(angle_deg)
    r_sh, r_el, r_wr, r_hip = _arm_landmarks_for_angle(angle_deg, mirror_x=True)
    landmarks: list[_FakeLandmark] = [_FakeLandmark(0.5, 0.5) for _ in range(33)]
    landmarks[_FakePoseLandmark.LEFT_SHOULDER] = _FakeLandmark(*l_sh)
    landmarks[_FakePoseLandmark.LEFT_ELBOW] = _FakeLandmark(*l_el)
    landmarks[_FakePoseLandmark.LEFT_WRIST] = _FakeLandmark(*l_wr)
    landmarks[_FakePoseLandmark.LEFT_HIP] = _FakeLandmark(*l_hip)
    landmarks[_FakePoseLandmark.RIGHT_SHOULDER] = _FakeLandmark(*r_sh)
    landmarks[_FakePoseLandmark.RIGHT_ELBOW] = _FakeLandmark(*r_el)
    landmarks[_FakePoseLandmark.RIGHT_WRIST] = _FakeLandmark(*r_wr, visibility=right_wrist_vis)
    landmarks[_FakePoseLandmark.RIGHT_HIP] = _FakeLandmark(*r_hip)
    return SimpleNamespace(pose_landmarks=SimpleNamespace(landmark=landmarks))


def _pose_result_from_bench_angle(angle_deg: float) -> Any:
    l_sh, l_el, l_wr = _bench_arm_landmarks(angle_deg)
    r_sh, r_el, r_wr = _bench_arm_landmarks(angle_deg, mirror_x=True)
    landmarks: list[_FakeLandmark] = [_FakeLandmark(0.5, 0.5) for _ in range(33)]
    landmarks[_FakePoseLandmark.LEFT_SHOULDER] = _FakeLandmark(*l_sh)
    landmarks[_FakePoseLandmark.LEFT_ELBOW] = _FakeLandmark(*l_el)
    landmarks[_FakePoseLandmark.LEFT_WRIST] = _FakeLandmark(*l_wr)
    landmarks[_FakePoseLandmark.RIGHT_SHOULDER] = _FakeLandmark(*r_sh)
    landmarks[_FakePoseLandmark.RIGHT_ELBOW] = _FakeLandmark(*r_el)
    landmarks[_FakePoseLandmark.RIGHT_WRIST] = _FakeLandmark(*r_wr)
    return SimpleNamespace(pose_landmarks=SimpleNamespace(landmark=landmarks))


class TestPoseVideoRunner:
    def test_releases_camera_when_capture_not_opened(self) -> None:
        cap = _FakeCapture([], opened=False)
        cv2_mod = _FakeCv2(cap)
        mp_mod = _make_fake_mp([])

        with pytest.raises(RuntimeError, match="Unable to open camera"):
            run_arm_exercise_loop(CurlTracker(), cv2_module=cv2_mod, mp_module=mp_mod)

        assert cap.released is True
        assert cv2_mod.destroyed is True

    def test_releases_camera_on_exception_inside_loop(self) -> None:
        cap = _FakeCapture([(True, _FakeFrame())])
        cv2_mod = _FakeCv2(cap)
        mp_mod = _make_fake_mp([], raise_on_process=True)

        with pytest.raises(RuntimeError, match="pose failure"):
            run_arm_exercise_loop(CurlTracker(), cv2_module=cv2_mod, mp_module=mp_mod)

        assert cap.released is True
        assert cv2_mod.destroyed is True

    def test_empty_read_and_missing_landmarks_do_not_crash(self) -> None:
        cap = _FakeCapture([(True, _FakeFrame(1280, 720)), (False, None)])
        cv2_mod = _FakeCv2(cap)
        mp_mod = _make_fake_mp([SimpleNamespace(pose_landmarks=None)])
        tracker = CurlTracker()

        processed = run_curl_counter(tracker=tracker, cv2_module=cv2_mod, mp_module=mp_mod)
        assert processed == 1
        assert cap.released is True
        assert cv2_mod.destroyed is True
        assert any(text == "READY" for text, _ in cv2_mod.put_text_calls)

    def test_curl_and_bench_runners_count_reps_and_scale_to_frame_dimensions(self) -> None:
        curl_results = [
            _pose_result_from_curl_angle(160.0),
            # Right wrist occluded -> min joint visibility drops below 0.5, falls back to left arm
            _pose_result_from_curl_angle(30.0, right_wrist_vis=0.1),
            _pose_result_from_curl_angle(155.0),
        ]
        curl_cap = _FakeCapture([(True, _FakeFrame(1280, 720)) for _ in range(4)])
        curl_cv2 = _FakeCv2(curl_cap, quit_after=3)
        curl_tracker = CurlTracker()

        processed = run_curl_counter(
            tracker=curl_tracker,
            cv2_module=curl_cv2,
            mp_module=_make_fake_mp(curl_results),
        )
        assert processed == 3
        assert curl_tracker.rep_count == 1
        # Elbow x=0.5, y=0.60 on 1280x720 -> pixel (640, 432), not hardcoded 640x480
        angle_positions = [pos for text, pos in curl_cv2.put_text_calls if text.endswith(".0")]
        assert (640, 432) in angle_positions

        bench_results = [
            _pose_result_from_bench_angle(160.0),
            _pose_result_from_bench_angle(55.0),
            _pose_result_from_bench_angle(155.0),
        ]
        bench_cap = _FakeCapture([(True, _FakeFrame(800, 600)) for _ in range(3)])
        bench_cv2 = _FakeCv2(bench_cap)
        bench_tracker = BenchPressTracker()

        processed_bench = run_bench_press(
            tracker=bench_tracker,
            cv2_module=bench_cv2,
            mp_module=_make_fake_mp(bench_results),
        )
        assert processed_bench == 3
        assert bench_tracker.rep_count == 1
        assert bench_cap.released is True
        assert bench_cv2.destroyed is True
