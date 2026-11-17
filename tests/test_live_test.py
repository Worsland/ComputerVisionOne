import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.contract import DISTRACTION, NORMAL, SOMNOLENCE, VISAGE_PERDU, FrameResult
from src.live_test import LiveTestSession


def _result(t_s, state=NORMAL, face_found=True):
    return FrameResult(t_s=t_s, state=state, face_found=face_found)


def test_live_test_reussit_et_ecrit_les_resultats_csv(tmp_path):
    output = tmp_path / "live.csv"
    session = LiveTestSession("ear", output)
    session.start(0.0)

    # Les deux premières étapes restent normales ; la troisième détecte la somnolence.
    session.update(_result(3.0))
    session.update(_result(8.0))
    session.update(_result(11.0))
    session.update(_result(16.0))
    session.update(_result(19.0, SOMNOLENCE))
    session.update(_result(24.0, SOMNOLENCE))

    assert [row["outcome"] for row in session.results] == ["PASS", "PASS", "PASS"]
    with output.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert [row["scenario"] for row in rows] == ["normal", "blink", "eyes_closed"]
    assert rows[-1]["observed_states"] == SOMNOLENCE


def test_live_test_echoue_si_le_visage_est_absent_ou_alerte_inattendue(tmp_path):
    session = LiveTestSession("cnn", tmp_path / "live.csv")
    session.start(0.0)
    session.update(_result(3.0, face_found=False))
    session.update(_result(8.0, face_found=False))

    assert session.results[0]["outcome"] == "FAIL"
    assert session.results[0]["face_seen"] == 0

    session.update(_result(11.0, DISTRACTION))
    session.update(_result(16.0, DISTRACTION))
    assert session.results[1]["outcome"] == "FAIL"


def test_live_test_echoue_si_le_visage_est_perdu_pendant_une_etape(tmp_path):
    session = LiveTestSession("ear", tmp_path / "live.csv")
    session.start(0.0)
    session.update(_result(3.0))
    session.update(_result(8.0, VISAGE_PERDU))

    assert session.results[0]["outcome"] == "FAIL"


def test_live_test_permet_de_passer_une_etape(tmp_path):
    session = LiveTestSession("ear", tmp_path / "live.csv")
    session.start(0.0)
    session.skip(1.0)

    assert session.results[0]["outcome"] == "skipped"
    assert session.current_step.key == "blink"


def test_live_test_termine_les_six_etapes(tmp_path):
    session = LiveTestSession("ear", tmp_path / "live.csv")
    session.start(0.0)
    for index in range(6):
        start = index * 8.0
        state = (NORMAL, NORMAL, SOMNOLENCE, NORMAL, DISTRACTION, DISTRACTION)[index]
        session.update(_result(start + 3.0, state))
        session.update(_result(start + 8.0, state))

    assert session.finished
    assert len(session.results) == 6
    assert session.passed_count == 6
