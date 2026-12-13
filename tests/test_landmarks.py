"""Tests de l'adaptateur MediaPipe sans caméra ni modèle externe."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from contract import N_LANDMARKS
from landmarks import LandmarkDetector


class _FakeDetector:
    def __init__(self, results):
        self.results = iter(results)
        self.timestamps = []
        self.closed = False

    def detect_for_video(self, image, timestamp_ms):
        self.timestamps.append(timestamp_ms)
        return next(self.results)

    def close(self):
        self.closed = True


def _result(points=None):
    return SimpleNamespace(face_landmarks=[] if points is None else [points])


def _points(count=N_LANDMARKS):
    return [SimpleNamespace(x=i / count, y=(count - i) / count) for i in range(count)]


def _make_detector(tmp_path, monkeypatch, fake_detector):
    model = tmp_path / "fake.task"
    model.write_bytes(b"test")
    from mediapipe.tasks.python import vision

    monkeypatch.setattr(
        vision.FaceLandmarker,
        "create_from_options",
        lambda options: fake_detector,
    )
    return LandmarkDetector(model)


def test_landmark_detector_convertit_les_points_normalises_en_pixels(
    tmp_path, monkeypatch
):
    fake = _FakeDetector([_result(_points())])
    detector = _make_detector(tmp_path, monkeypatch, fake)
    frame = np.zeros((200, 400, 3), dtype=np.uint8)

    result = detector.detect(frame, 10)

    assert result.shape == (N_LANDMARKS, 2)
    assert result.dtype == np.float32
    assert result[0] == pytest.approx((0, 200))
    assert result[-1] == pytest.approx(
        (
            (N_LANDMARKS - 1) / N_LANDMARKS * 400,
            (N_LANDMARKS - (N_LANDMARKS - 1)) / N_LANDMARKS * 200,
        )
    )
    assert fake.timestamps == [10]


def test_landmark_detector_retourne_none_sans_visage_et_ferme_le_backend(
    tmp_path, monkeypatch
):
    fake = _FakeDetector([_result()])
    detector = _make_detector(tmp_path, monkeypatch, fake)
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    assert detector.detect(frame, 0) is None
    with detector:
        pass
    assert fake.closed


def test_landmark_detector_rejette_timestamps_invalides_et_non_croissants(
    tmp_path, monkeypatch
):
    fake = _FakeDetector([_result(), _result()])
    detector = _make_detector(tmp_path, monkeypatch, fake)
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="entier"):
        detector.detect(frame, 1.5)
    detector.detect(frame, 10)
    with pytest.raises(ValueError, match="croissants"):
        detector.detect(frame, 10)


def test_landmark_detector_rejette_un_nombre_de_points_inattendu(tmp_path, monkeypatch):
    fake = _FakeDetector([_result(_points(10))])
    detector = _make_detector(tmp_path, monkeypatch, fake)

    with pytest.raises(ValueError, match="landmarks"):
        detector.detect(np.zeros((32, 32, 3), dtype=np.uint8), 0)


def test_landmark_detector_rejette_une_frame_non_bgr(tmp_path, monkeypatch):
    fake = _FakeDetector([])
    detector = _make_detector(tmp_path, monkeypatch, fake)

    with pytest.raises(ValueError, match="BGR"):
        detector.detect(np.zeros((32, 32), dtype=np.uint8), 0)
