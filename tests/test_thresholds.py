"""Tests de sélection du seuil sur un jeu de validation."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from thresholds import select_threshold_for_recall


def test_select_threshold_meets_target_recall_using_strict_greater_than():
    truth = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.4, 0.4, 0.9])

    threshold = select_threshold_for_recall(truth, probabilities, target_recall=1.0)
    predictions = probabilities > threshold

    assert recall_score(truth, predictions) == 1.0
    assert threshold == np.nextafter(0.4, -np.inf)


def test_select_threshold_chooses_highest_threshold_for_target_recall():
    truth = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.4, 0.6, 0.9])

    threshold = select_threshold_for_recall(truth, probabilities, target_recall=0.5)

    assert threshold == np.nextafter(0.9, -np.inf)
    assert (probabilities > threshold)[truth == 1].sum() == 1


def test_select_threshold_preserves_float32_score_ties():
    truth = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.4, 0.4, 0.9], dtype=np.float32)

    threshold = select_threshold_for_recall(truth, probabilities, target_recall=1.0)

    assert (probabilities > threshold)[truth == 1].sum() == 2


@pytest.mark.parametrize(
    ("truth", "scores", "target"),
    [
        ([], [], 0.9),
        ([0, 1], [0.2], 0.9),
        ([0, 0], [0.1, 0.2], 0.9),
        ([0, 1], [0.2, np.nan], 0.9),
        ([0, 1], [0.2, 1.2], 0.9),
        ([0, 1], [0.2, 0.9], 0),
        ([0, 1], [0.2, 0.9], 1.1),
    ],
)
def test_select_threshold_rejects_invalid_data(truth, scores, target):
    with pytest.raises(ValueError):
        select_threshold_for_recall(truth, scores, target)


def recall_score(truth, predictions):
    return np.sum(predictions & (truth == 1)) / np.sum(truth == 1)
