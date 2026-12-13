"""Choix de seuils de classification à partir d'un jeu de validation."""

import numpy as np
from sklearn.metrics import precision_recall_curve


def select_threshold_for_recall(y_true, probabilities, target_recall=0.97):
    """Renvoie le seuil le plus élevé conservant le rappel demandé.

    Les décisions utilisent la convention `probabilité > seuil`. Le seuil
    retourné est ajusté d'un flottant vers le bas pour inclure, comme
    `precision_recall_curve`, les scores égaux au seuil sélectionné.
    """
    truth = np.asarray(y_true).reshape(-1)
    raw_scores = np.asarray(probabilities).reshape(-1)
    scores = np.asarray(raw_scores, dtype=np.float64)
    if truth.size == 0 or truth.size != scores.size:
        raise ValueError(
            "y_true et probabilities doivent être non vides et de même taille"
        )
    if not np.isfinite(scores).all():
        raise ValueError("probabilities doit contenir uniquement des valeurs finies")
    if not np.isin(truth, [0, 1]).all() or not np.any(truth == 1):
        raise ValueError("y_true doit être binaire et contenir au moins un positif")
    if not np.isfinite(target_recall) or not 0 < target_recall <= 1:
        raise ValueError("target_recall doit être compris dans ]0, 1]")
    if np.any((scores < 0) | (scores > 1)):
        raise ValueError("probabilities doit être compris entre 0 et 1")

    _, recall, thresholds = precision_recall_curve(truth, scores)
    candidates = np.flatnonzero(recall[:-1] >= target_recall)
    if candidates.size == 0:
        raise ValueError("aucun seuil ne permet d'atteindre le rappel demandé")
    decision_dtype = (
        raw_scores.dtype
        if np.issubdtype(raw_scores.dtype, np.floating)
        else np.dtype(np.float64)
    )
    threshold = np.asarray(thresholds[candidates].max(), dtype=decision_dtype)
    return float(np.nextafter(threshold, np.asarray(-np.inf, dtype=decision_dtype)))
