"""Tests du journal CSV des changements de l'état."""

import csv
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from contract import NORMAL, SOMNOLENCE, FrameResult
from event_logger import EVENT_COLUMNS, EventLogger


def test_event_logger_ecrit_les_transitions_sans_dupliquer_les_frames(tmp_path):
    output = tmp_path / "logs" / "events.csv"
    logger = EventLogger(output)
    instant = datetime(2026, 11, 7, 12, 0, tzinfo=timezone.utc)

    assert logger.record(FrameResult(t_s=0.0, state=NORMAL), instant)
    assert logger.record(FrameResult(t_s=1.0, state=SOMNOLENCE, ear=0.1), instant)
    assert not logger.record(FrameResult(t_s=1.1, state=SOMNOLENCE, ear=0.1), instant)
    assert logger.record(FrameResult(t_s=3.0, state=NORMAL), instant)

    with output.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert tuple(rows[0]) == EVENT_COLUMNS
    assert len(rows) == 3
    assert rows[1]["event_type"] == "state_change"
    assert rows[1]["state"] == SOMNOLENCE
    assert rows[1]["timestamp_utc"] == "2026-11-07T12:00:00Z"


def test_event_logger_ecrit_une_seule_ligne_pour_transition_et_baillement(tmp_path):
    logger = EventLogger(tmp_path / "events.csv")

    assert logger.record(FrameResult(t_s=2.0, state=SOMNOLENCE, yawning=True))
    assert not logger.record(FrameResult(t_s=2.1, state=SOMNOLENCE, yawning=True))
    assert not logger.record(FrameResult(t_s=2.2, state=SOMNOLENCE, yawning=False))
    assert logger.record(FrameResult(t_s=2.3, state=SOMNOLENCE, yawning=True))

    with logger.path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert rows[0]["event_type"] == "state_change+yawn_start"
    assert [row["event_type"] for row in rows[1:]] == ["yawn_start"]


def test_event_logger_rejette_une_date_sans_timezone(tmp_path):
    logger = EventLogger(tmp_path / "events.csv")

    try:
        logger.record(FrameResult(t_s=0.0), datetime(2026, 11, 7))
    except ValueError as error:
        assert "fuseau horaire" in str(error)
    else:
        raise AssertionError("une date naïve aurait dû être rejetée")
