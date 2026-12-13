"""Tests de la boucle principale avec une source vidéo factice."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from contract import FrameResult
import main as app


class _FakeCapture:
    def __init__(self, source):
        self.source = source
        self.frames = [np.zeros((20, 30, 3), dtype=np.uint8)]
        self.released = False

    def isOpened(self):
        return True

    def get(self, prop):
        if prop == app.cv2.CAP_PROP_FPS:
            return 25.0
        if prop == app.cv2.CAP_PROP_POS_MSEC:
            return 250.0
        return 0.0

    def read(self):
        return (True, self.frames.pop()) if self.frames else (False, None)

    def release(self):
        self.released = True


class _FakePipeline:
    def __init__(self, config, mode):
        self.config = config
        self.mode = mode
        self.times = []
        self.closed = False

    def process(self, frame, t_s):
        self.times.append(t_s)
        return FrameResult(t_s=t_s, face_found=False)

    def set_mode(self, mode):
        self.mode = mode

    def close(self):
        self.closed = True


class _FakeAlarm:
    def __init__(self, config):
        self.closed = False

    def update(self, state, t_s):
        pass

    def close(self):
        self.closed = True


def test_source_value_reconnait_index_camera_et_chemin_video():
    assert app._source_value("2") == 2
    assert app._source_value("sample.mp4") == "sample.mp4"


def test_video_time_repare_les_timestamps_absents_ou_repetees():
    capture = _FakeCapture("video.mp4")

    assert app._video_time(capture, 0, 25.0, -1.0) == 0.25
    assert app._video_time(capture, 1, 25.0, 0.25) == 0.29


def test_main_lance_et_libere_les_composants_sur_une_source_factice(
    tmp_path, monkeypatch
):
    config = tmp_path / "config.yaml"
    config.write_text("preprocessing:\n  clahe: true\n", encoding="utf-8")
    event_log = tmp_path / "events.csv"
    capture = _FakeCapture("sample.mp4")
    pipeline_instances = []
    alarm_instances = []

    monkeypatch.setattr(app.cv2, "VideoCapture", lambda source: capture)
    monkeypatch.setattr(app.cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(app.cv2, "waitKey", lambda delay: ord("q"))
    monkeypatch.setattr(app.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(app, "draw", lambda frame, result, cfg: frame)

    def create_pipeline(cfg, mode):
        pipeline_instances.append(_FakePipeline(cfg, mode))
        return pipeline_instances[-1]

    def create_alarm(cfg):
        alarm_instances.append(_FakeAlarm(cfg))
        return alarm_instances[-1]

    monkeypatch.setattr(app, "Pipeline", create_pipeline)
    monkeypatch.setattr(app, "Alarm", create_alarm)

    app.main(
        [
            "--source",
            "sample.mp4",
            "--config",
            str(config),
            "--no-clahe",
            "--mode",
            "cnn",
            "--event-log",
            str(event_log),
        ]
    )

    assert capture.source == "sample.mp4" and capture.released
    assert pipeline_instances[0].config["preprocessing"]["clahe"] is False
    assert pipeline_instances[0].times == [0.25]
    assert pipeline_instances[0].closed and alarm_instances[0].closed
    assert event_log.is_file()


def test_main_refuse_une_video_comme_source_du_parcours_live(tmp_path, monkeypatch):
    config = tmp_path / "config.yaml"
    config.write_text("preprocessing:\n  clahe: true\n", encoding="utf-8")
    monkeypatch.setattr(
        app.cv2,
        "VideoCapture",
        lambda source: pytest.fail("la capture ne doit pas s'ouvrir"),
    )

    with pytest.raises(ValueError, match="nécessite une webcam"):
        app.main(
            [
                "--source",
                "sample.mp4",
                "--config",
                str(config),
                "--guided-test",
            ]
        )
