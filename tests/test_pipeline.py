"""Tests d'intégration du pipeline avec un détecteur et un CNN factices."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import mock_results
from contract import NORMAL, SOMNOLENCE, VISAGE_PERDU, check_result
from pipeline import Pipeline


class _FakeDetector:
    def __init__(self, landmarks):
        self.landmarks = landmarks
        self.timestamps = []
        self.closed = False

    def detect(self, frame, timestamp_ms):
        self.timestamps.append(timestamp_ms)
        return self.landmarks

    def close(self):
        self.closed = True


class _FakeEyeCNN:
    def __init__(self, probabilities):
        self.probabilities = probabilities
        self.calls = []

    def closed_prob_many(self, crops):
        self.calls.append(len(crops))
        return self.probabilities


def _config():
    return {
        "preprocessing": {"width": 640, "denoise": "none", "clahe": False},
        "ear": {"threshold": 0.21, "hysteresis": 0.02, "smoothing_frames": 1},
        "cnn": {"threshold": 0.5, "crop_scale": 1.8},
        "mar": {"threshold": 0.6, "yawn_min_s": 1.5},
        "head_pose": {"yaw_max_deg": 30, "pitch_min_deg": -20, "ear_valid_yaw_deg": 35},
        "timing": {
            "drowsy_closed_s": 2.0,
            "distraction_s": 2.0,
            "face_lost_s": 2.0,
            "perclos_window_s": 60,
        },
    }


def _frame():
    return np.full((480, 640, 3), 80, dtype=np.uint8)


def test_pipeline_remplit_les_indicateurs_et_applique_les_etats():
    landmarks = mock_results.fake_landmarks(ear=0.3, mar=0.3)
    detector = _FakeDetector(landmarks)
    pipeline = Pipeline(_config(), detector=detector)

    result = pipeline.process(_frame(), 0.0)

    check_result(result)
    assert result.face_found
    assert result.ear == pytest.approx(0.3)
    assert result.mar == pytest.approx(0.3)
    assert result.state == NORMAL
    assert result.fps > 0
    assert detector.timestamps == [0]
    pipeline.close()
    assert detector.closed


def test_pipeline_perte_de_visage_est_geree_sans_exception():
    detector = _FakeDetector(None)
    pipeline = Pipeline(_config(), detector=detector)

    result = pipeline.process(_frame(), 0.0)
    assert result.state == NORMAL
    for i in range(1, 21):
        result = pipeline.process(_frame(), i / 10)

    check_result(result)
    assert not result.face_found
    assert result.state == VISAGE_PERDU


def test_pipeline_mode_both_calcule_ear_et_cnn_mais_decide_par_ear():
    landmarks = mock_results.fake_landmarks(ear=0.1, mar=0.3)
    cnn = _FakeEyeCNN([0.8, 0.6])
    pipeline = Pipeline(
        _config(), mode="both", detector=_FakeDetector(landmarks), eye_cnn=cnn
    )

    first = pipeline.process(_frame(), 0.0)
    second = pipeline.process(_frame(), 2.0)

    assert first.cnn_prob == pytest.approx(0.7)
    assert second.state == SOMNOLENCE
    assert cnn.calls == [2, 2]


def test_pipeline_mode_cnn_decide_sur_probabilite_et_peut_changer_de_mode():
    landmarks = mock_results.fake_landmarks(ear=0.3, mar=0.3)
    cnn = _FakeEyeCNN([0.9, 0.9])
    pipeline = Pipeline(
        _config(), mode="cnn", detector=_FakeDetector(landmarks), eye_cnn=cnn
    )

    first = pipeline.process(_frame(), 0.0)
    second = pipeline.process(_frame(), 2.0)
    assert first.eyes_closed is True
    assert second.state == SOMNOLENCE

    pipeline.set_mode("ear")
    result = pipeline.process(_frame(), 2.1)
    assert result.state == NORMAL


def test_pipeline_signale_mode_et_horodatages_invalides():
    with pytest.raises(ValueError, match="mode"):
        Pipeline(_config(), mode="invalid", detector=_FakeDetector(None))
    pipeline = Pipeline(_config(), detector=_FakeDetector(None))
    with pytest.raises(ValueError, match="fini"):
        pipeline.process(_frame(), float("nan"))
    pipeline.process(_frame(), 1.0)
    with pytest.raises(ValueError, match="croissants"):
        pipeline.process(_frame(), 1.0)
