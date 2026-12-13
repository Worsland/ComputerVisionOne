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
    sources = {
        NORMAL: "normal",
        SOMNOLENCE: "yeux_fermes_3s",
        DISTRACTION: "tete_cote_3s",
        "VISAGE_PERDU": "visage_perdu_3s",
    }
    for etat, nom in sources.items():
        r = next(x for x in mock.make_sequence(nom) if x.state == etat)
        frame = np.zeros((480, 640, 3), np.uint8)
        sortie = ui.draw(frame, r)
        assert (
            sortie.shape == (480, 640, 3) and sortie.any()
        ), etat  # la frame n'est plus noire
    assert set(sources) == set(STATES)


def test_ui_accepte_une_autre_resolution_et_un_resultat_vide():
    from contract import FrameResult

    frame = np.zeros((720, 1280, 3), np.uint8)
    ui.draw(frame, FrameResult(t_s=0.0))  # aucun visage, toutes les valeurs à None


def test_alarm_respecte_min_gap_et_distingue_les_etats():
    a = Alarm({"alarm": {"enabled": False, "min_gap_s": 3.0}})
    a.update(NORMAL, 0.0)  # normal : jamais de son
    a.update(SOMNOLENCE, 1.0)  # 1er son
    a.update(SOMNOLENCE, 2.5)  # trop tôt (1,5 s < 3 s)
    a.update(DISTRACTION, 3.9)  # trop tôt aussi, même pour un autre état
    a.update(DISTRACTION, 4.0)  # 3,0 s écoulées : second son
    assert a.triggered == [(1.0, SOMNOLENCE), (4.0, DISTRACTION)]


# ---------------------------------------------------------------- vidéos maison : annotations et export
def test_check_annotations_detecte_les_erreurs_courantes(tmp_path):
    import check_annotations as ca

    def ecrire(nom, texte):
        p = tmp_path / nom
        p.write_text(texte, encoding="utf-8")
        return p

    # CSV correct, et CSV sans événement (en-tête seul)
    assert (
        ca.verifier(
            ecrire(
                "p2_03_yeux_fermes.csv", "debut_s,fin_s,type\n10.0,13.5,yeux_fermes\n"
            )
        )[0]
        == []
    )
    assert ca.verifier(ecrire("p2_01_normal.csv", "debut_s,fin_s,type\n"))[0] == []
    assert (
        ca.verifier(
            ecrire("p2_06_retroviseur.csv", "debut_s,fin_s,type\n10.0,10.8,retro\n")
        )[0]
        == []
    )
    # Excel français (séparateur « ; »), type inconnu, fin avant début, chevauchement
    assert "Excel" in ca.verifier(ecrire("a.csv", "debut_s;fin_s;type\n"))[0][0]
    assert ca.verifier(ecrire("b.csv", "debut_s,fin_s,type\n1,2,danse\n"))[0]
    assert ca.verifier(ecrire("c.csv", "debut_s,fin_s,type\n5,4,yeux_fermes\n"))[0]
    assert ca.verifier(
        ecrire("d.csv", "debut_s,fin_s,type\n1,5,yeux_fermes\n3,6,yeux_fermes\n")
    )[0]
    # Fin au-delà de la durée de la vidéo
    assert ca.verifier(
        ecrire("e.csv", "debut_s,fin_s,type\n1,50,yeux_fermes\n"), duree_s=20.0
    )[0]
    # Événement trop court pour une alerte : avertissement, pas erreur
    err, avert = ca.verifier(ecrire("f.csv", "debut_s,fin_s,type\n1,2,yeux_fermes\n"))
    assert err == [] and avert


def test_export_frame_scores_mock_ecrit_le_bon_format(tmp_path):
    import csv
    import export_frame_scores as ex
    from contract import FRAME_SCORES_COLUMNS

    sortie = tmp_path / "scores.csv"
    ex.main(["--mock", "--mode", "both", "--out", str(sortie)])
    lignes = list(csv.DictReader(open(sortie, encoding="utf-8")))
    assert tuple(lignes[0].keys()) == FRAME_SCORES_COLUMNS and len(lignes) > 100
    assert {"mock_yeux_fermes_3s", "mock_normal"} <= {row["video"] for row in lignes}
    assert "SOMNOLENCE_SUSPECTEE" in {row["state"] for row in lignes}
    perdus = [row for row in lignes if row["face_found"] == "0"]
    assert perdus and all(
        row["ear"] == "" for row in perdus
    )  # visage perdu : cases vides
    assert (tmp_path / "scores_fps.csv").exists()


def test_check_annotations_dossier_absent_ou_vide_ne_plante_pas(tmp_path):
    import check_annotations as ca

    assert (
        ca.main([str(tmp_path / "pas_encore_cree")]) == 1
    )  # dossier inexistant : message, pas de traceback
    assert ca.main([str(tmp_path)]) == 1  # dossier sans CSV


# ---------------------------------------------------------------- évaluation du système complet
def test_episodes_fusionne_les_alertes_trop_proches():
    import evaluate_events as evl

    t = np.arange(20) / 10.0  # 10 FPS, 2 s
    flag = np.array([0, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0], bool)
    # trou d'une frame (0,1 s) entre les deux premières suites : fusionnées ; la dernière est à part
    assert len(evl.episodes(t, flag, 0.1, ecart_fusion_s=0.5)) == 2
    assert len(evl.episodes(t, flag, 0.1, ecart_fusion_s=0.05)) == 3
    assert evl.episodes(t, np.zeros(20, bool), 0.1, 0.5) == []


def _scores_mock(tmp_path):
    import export_frame_scores as ex
    import pandas as pd

    sortie = tmp_path / "s.csv"
    ex.main(["--mock", "--mode", "both", "--out", str(sortie)])
    return pd.read_csv(sortie)


def _annotations_mock():
    return {"mock_" + n: mock.ANNOTATIONS_MOCK.get(n, []) for n in mock.SCENARIOS}


def test_evaluation_parfaite_sur_les_scenarios_factices(tmp_path):
    import evaluate_events as evl

    _, alertes, _ = evl.evaluer(_scores_mock(tmp_path), _annotations_mock(), by="all")
    a = alertes.set_index("alerte")
    for kind in ("somnolence", "distraction", "baillement"):
        assert a.loc[kind, "rappel"] == 1.0 and a.loc[kind, "fausses"] == 0, kind
    assert (
        1.9 <= a.loc["somnolence", "delai_moyen_s"] <= 2.2
    )  # seuil de 2 s de la mini machine à états


def test_evaluation_compte_alertes_manquees_et_fausses_alertes(tmp_path):
    import evaluate_events as evl

    sc = _scores_mock(tmp_path)
    sc.loc[sc.video == "mock_yeux_fermes_3s", "state"] = "NORMAL"  # alerte manquée
    sc.loc[(sc.video == "mock_normal") & sc.t_s.between(1.0, 3.5), "state"] = (
        "SOMNOLENCE_SUSPECTEE"  # fausse alerte
    )
    _, alertes, _ = evl.evaluer(sc, _annotations_mock(), by="all")
    s = alertes.set_index("alerte").loc["somnolence"]
    assert s["evenements"] == 1 and s["manques"] == 1 and s["rappel"] == 0.0
    assert (
        s["alertes"] == 1
        and s["fausses"] == 1
        and s["precision"] == 0.0
        and s["f1"] == 0.0
    )
    assert s["fausses_par_min"] > 0
