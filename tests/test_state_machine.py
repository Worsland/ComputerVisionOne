"""Tests de la fusion temporelle sur des séquences synthétiques."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from contract import DISTRACTION, NORMAL, SOMNOLENCE, VISAGE_PERDU, FrameResult
from state_machine import StateMachine


def _machine(smoothing_frames=1):
    return StateMachine(
        {
            "ear": {
                "threshold": 0.21,
                "hysteresis": 0.02,
                "smoothing_frames": smoothing_frames,
            },
            "cnn": {"threshold": 0.5},
            "mar": {"threshold": 0.6, "yawn_min_s": 1.5},
            "head_pose": {
                "yaw_max_deg": 30,
                "pitch_min_deg": -20,
                "ear_valid_yaw_deg": 35,
            },
            "timing": {
                "drowsy_closed_s": 2.0,
                "distraction_s": 2.0,
                "face_lost_s": 2.0,
                "perclos_window_s": 60,
                "blink_min_s": 0.1,
                "blink_max_s": 0.4,
            },
        }
    )


def _result(
    t_s, *, ear=0.3, mar=0.3, yaw=0.0, pitch=0.0, face=True, mode="ear", cnn_prob=None
):
    return FrameResult(
        t_s=t_s,
        face_found=face,
        ear=ear if face else None,
        mar=mar if face else None,
        yaw=yaw if face else None,
        pitch=pitch if face else None,
        mode=mode,
        cnn_prob=cnn_prob,
    )


def _run(machine, times, **kwargs):
    return [machine.update(_result(t_s, **kwargs)) for t_s in times]


def test_clignement_bref_ne_declenche_pas_de_somnolence():
    machine = _machine()
    results = []
    for i in range(31):
        ear = 0.1 if 10 <= i < 13 else 0.3
        results.append(machine.update(_result(i / 10, ear=ear)))

    assert all(result.state == NORMAL for result in results)
    assert results[-1].eyes_closed is False
    assert results[-1].blink_count_per_min == 1
    assert results[-1].blink_mean_duration_s == pytest.approx(0.3)


def test_fermeture_prolongee_n_est_pas_comptee_comme_clignement():
    machine = _machine()
    results = [
        machine.update(_result(i / 10, ear=0.1 if 10 <= i < 20 else 0.3))
        for i in range(31)
    ]

    assert results[-1].blink_count_per_min == 0
    assert results[-1].blink_mean_duration_s is None


def test_compteur_clignements_expire_apres_60_secondes_et_reset():
    machine = _machine()
    results = [
        machine.update(_result(i / 10, ear=0.1 if 10 <= i < 13 else 0.3))
        for i in range(31)
    ]
    assert results[-1].blink_count_per_min == 1

    expired = machine.update(_result(61.31))
    assert expired.blink_count_per_min == 0
    assert expired.blink_mean_duration_s is None

    machine.reset()
    reset_result = machine.update(_result(0.0))
    assert reset_result.blink_count_per_min == 0


def test_yeux_fermes_declenchent_apres_deux_secondes_et_se_reinitialisent():
    machine = _machine()
    results = _run(machine, [i / 10 for i in range(31)], ear=0.1)

    assert results[19].state == NORMAL
    assert results[20].state == SOMNOLENCE
    assert results[-1].closed_duration_s == pytest.approx(3.0)

    opened = machine.update(_result(3.1, ear=0.3))
    assert opened.state == NORMAL
    assert opened.closed_duration_s == 0.0


def test_hysteresis_evite_les_oscillations_dans_la_zone_grise():
    machine = _machine()

    assert machine.update(_result(0.0, ear=0.2)).eyes_closed is True
    assert machine.update(_result(0.1, ear=0.22)).eyes_closed is True
    assert machine.update(_result(0.2, ear=0.24)).eyes_closed is False


def test_lissage_utilise_la_majorite_des_cinq_frames():
    machine = _machine(smoothing_frames=5)

    outputs = [
        machine.update(_result(i / 10, ear=ear)).eyes_closed
        for i, ear in enumerate([0.1, 0.3, 0.1, 0.1, 0.1])
    ]

    assert outputs == [True, False, True, True, True]


def test_coup_d_oeil_bref_ne_declenche_pas_mais_tete_detournee_prolongee_oui():
    machine = _machine()
    brief = [
        machine.update(_result(i / 10, yaw=40 if 10 <= i < 18 else 0))
        for i in range(31)
    ]

    assert all(result.state == NORMAL for result in brief)

    machine.reset()
    prolonged = [
        machine.update(_result(i / 10, yaw=40 if i >= 10 else 0)) for i in range(41)
    ]
    assert prolonged[29].state == NORMAL
    assert prolonged[30].state == DISTRACTION


def test_visage_perdu_declenche_apres_le_delai_et_reset_au_retour():
    machine = _machine()
    results = [machine.update(_result(i / 10, face=False)) for i in range(31)]

    assert results[19].state == NORMAL
    assert results[20].state == VISAGE_PERDU
    assert machine.update(_result(3.1)).state == NORMAL


def test_somnolence_est_prioritaire_sur_la_distraction():
    machine = _machine()
    results = [machine.update(_result(i / 10, ear=0.1, yaw=32)) for i in range(31)]

    assert results[-1].state == SOMNOLENCE


def test_mode_cnn_decide_a_partir_de_la_probabilite_fermee():
    machine = _machine()
    results = [
        machine.update(_result(i / 10, mode="cnn", cnn_prob=0.9)) for i in range(31)
    ]

    assert results[-1].state == SOMNOLENCE


def test_perclos_est_pondere_par_le_temps_observe():
    machine = _machine()
    states = [False] * 20 + [True] * 20 + [False] * 11
    results = []
    for i, closed in enumerate(states):
        results.append(machine.update(_result(i / 10, ear=0.1 if closed else 0.3)))

    assert results[-1].perclos == pytest.approx(0.4)


def test_perclos_exclut_les_intervalles_sans_visage():
    machine = _machine()
    machine.update(_result(0.0, ear=0.1))
    machine.update(_result(0.1, ear=0.1))
    machine.update(_result(0.2, face=False))
    missing = machine.update(_result(0.3, face=False))

    assert missing.perclos == pytest.approx(1.0)


def test_compte_une_fois_chaque_baillement_confirme():
    machine = _machine()
    first_yawn = [machine.update(_result(i / 10, mar=0.8)) for i in range(16)]
    assert first_yawn[-1].yawning is True
    assert first_yawn[-1].yawns_per_min == 1

    machine.update(_result(1.6, mar=0.3))
    second_yawn = [machine.update(_result(i / 10, mar=0.8)) for i in range(20, 36)]
    assert second_yawn[-1].yawning is True
    assert second_yawn[-1].yawns_per_min == 2


def test_compteur_baillements_expire_apres_la_fenetre_glissante():
    machine = _machine()
    for i in range(16):
        result = machine.update(_result(i / 10, mar=0.8))
    assert result.yawns_per_min == 1

    expired = machine.update(_result(61.6, mar=0.3))
    assert expired.yawns_per_min == 0


def test_horodatages_non_monotones_sont_rejetes():
    machine = _machine()
    machine.update(_result(1.0))

    with pytest.raises(ValueError, match="monotones"):
        machine.update(_result(0.9))
