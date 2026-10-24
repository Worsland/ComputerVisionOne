"""Tests des modules de P2 (ui, alarm, mock_results). Lancer : pytest tests/test_p2.py"""
import sys
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "src"))
sys.path.insert(0, str(RACINE / "tools"))

import mock_results as mock  # noqa: E402
import ui  # noqa: E402
from alarm import Alarm  # noqa: E402
from contract import DISTRACTION, NORMAL, SOMNOLENCE, STATES  # noqa: E402


def test_scenarios_respectent_le_contrat_et_les_etats_attendus():
    mock.check_all()


def test_ui_dessine_chaque_etat_sans_erreur():
    # Pour chaque état on prend une frame de la séquence qui le produit
    sources = {NORMAL: "normal", SOMNOLENCE: "yeux_fermes_3s", DISTRACTION: "tete_cote_3s", "VISAGE_PERDU": "visage_perdu_3s"}
    for etat, nom in sources.items():
        r = next(x for x in mock.make_sequence(nom) if x.state == etat)
        frame = np.zeros((480, 640, 3), np.uint8)
        sortie = ui.draw(frame, r)
        assert sortie.shape == (480, 640, 3) and sortie.any(), etat   # la frame n'est plus noire
    assert set(sources) == set(STATES)


def test_ui_accepte_une_autre_resolution_et_un_resultat_vide():
    from contract import FrameResult
    frame = np.zeros((720, 1280, 3), np.uint8)
    ui.draw(frame, FrameResult(t_s=0.0))      # aucun visage, toutes les valeurs à None


def test_alarm_respecte_min_gap_et_distingue_les_etats():
    a = Alarm({"alarm": {"enabled": False, "min_gap_s": 3.0}})
    a.update(NORMAL, 0.0)                     # normal : jamais de son
    a.update(SOMNOLENCE, 1.0)                 # 1er son
    a.update(SOMNOLENCE, 2.5)                 # trop tôt (1,5 s < 3 s)
    a.update(DISTRACTION, 3.9)                # trop tôt aussi, même pour un autre état
    a.update(DISTRACTION, 4.0)                # 3,0 s écoulées : second son
    assert a.triggered == [(1.0, SOMNOLENCE), (4.0, DISTRACTION)]