"""Séquences factices de FrameResult : pour tester ui.py et alarm.py SANS webcam ni pipeline.

    python tools/mock_results.py                    # joue tous les scénarios dans une fenêtre
    python tools/mock_results.py yeux_fermes_3s     # un seul scénario (q pour quitter)
    python tools/mock_results.py --check            # vérifie tout sans fenêtre (états attendus)

Les états sont calculés ici par une machine à états MINIATURE (durées du README :
2 s de fermeture, 2 s de tête détournée, 1,5 s de bâillement). Ce n'est PAS le vrai
state_machine.py de P1 : elle sert seulement à produire des états plausibles.
"""

import sys
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent / "src")
)  # pour importer contract, ui, alarm
from contract import (
    DISTRACTION,
    LEFT_EYE,
    MOUTH,
    N_LANDMARKS,
    NORMAL,
    RIGHT_EYE,  # noqa: E402
    SOMNOLENCE,
    VISAGE_PERDU,
    FrameResult,
    check_result,
)

# Seuils de la mini machine à états (points de départ du README, 4.8)
EAR_SEUIL, YAW_MAX, PITCH_MIN = 0.21, 30.0, -20.0
FERME_S, DISTRACTION_S, BAILLEMENT_S, VISAGE_PERDU_S, MAR_SEUIL = (
    2.0,
    2.0,
    1.5,
    2.0,
    0.6,
)

# ------------------------------------------------------------------ scénarios
OUVERT = dict(ear=0.30, mar=0.30, yaw=0.0, pitch=0.0, face=True)  # conducteur normal


def seg(duree_s, **changements):
    """Un segment : `duree_s` secondes où certaines valeurs diffèrent du conducteur normal."""
    return duree_s, {**OUVERT, **changements}


SCENARIOS = {
    "normal": [seg(6)],
    "clignement": [seg(2), seg(0.3, ear=0.08), seg(2)],  # clignement de 0,3 s
    "yeux_fermes_3s": [seg(1), seg(3, ear=0.08), seg(1)],
    "baillement": [seg(1), seg(2.5, mar=0.75), seg(1)],
    "tete_cote_3s": [seg(1), seg(3, yaw=40.0), seg(1)],  # |yaw| = 40 degrés pendant 3 s
    "regard_bref_0.8s": [
        seg(1),
        seg(0.8, yaw=40.0),
        seg(1),
    ],  # rétroviseur : aucune alerte
    "regard_bas_3s": [seg(1), seg(3, pitch=-30.0), seg(1)],
    "visage_perdu_3s": [seg(1), seg(3, face=False), seg(1)],
}

# États NON NORMAUX qui doivent apparaître dans chaque scénario (README, section 5)
ATTENDU = {
    "normal": set(),
    "clignement": set(),
    "baillement": set(),
    "regard_bref_0.8s": set(),
    "yeux_fermes_3s": {SOMNOLENCE},
    "tete_cote_3s": {DISTRACTION},
    "regard_bas_3s": {DISTRACTION},
    "visage_perdu_3s": {VISAGE_PERDU},
}


# Vérité terrain des scénarios factices, au format des CSV d'annotation : (debut_s, fin_s, type).
# Les scénarios absents (normal, clignement, regard_bref_0.8s, visage_perdu_3s) n'ont aucun événement.
ANNOTATIONS_MOCK = {
    "yeux_fermes_3s": [(1.0, 4.0, "yeux_fermes")],
    "baillement": [(1.0, 3.5, "baillement")],
    "tete_cote_3s": [(1.0, 4.0, "tete_cote")],
    "regard_bas_3s": [(1.0, 4.0, "regard_bas")],
}


# ------------------------------------------------------------------ visage factice
def fake_landmarks(ear, mar, size=(640, 480)):
    """478 points factices : un nuage en ellipse (le visage) + yeux et bouche aux bons indices.

    Les yeux et la bouche sont placés pour que eye_aspect_ratio / mouth_aspect_ratio
    redonnent exactement `ear` et `mar` : la boîte et les contours dessinés par ui.py
    suivent donc les valeurs.
    """
    w, h = size
    rng = np.random.default_rng(0)  # graine fixe : visage stable d'une frame à l'autre
    angle, rayon = rng.uniform(0, 2 * np.pi, N_LANDMARKS), np.sqrt(
        rng.uniform(0, 1, N_LANDMARKS)
    )
    lm = np.stack(
        [w / 2 + 120 * rayon * np.cos(angle), h / 2 + 155 * rayon * np.sin(angle)], 1
    )
    for indices, cx in ((RIGHT_EYE, w / 2 - 55), (LEFT_EYE, w / 2 + 55)):
        v = ear * 30  # EAR = 4v / (2 x 60)  ->  v = 30 x EAR  (œil large de 60 px)
        cy = h / 2 - 45
        lm[indices] = [
            [cx - 30, cy],
            [cx - 10, cy - v],
            [cx + 10, cy - v],
            [cx + 30, cy],
            [cx + 10, cy + v],
            [cx - 10, cy + v],
        ]
    by = h / 2 + 80  # MAR = ouverture / largeur, largeur = 80 px
    lm[MOUTH["left"]], lm[MOUTH["right"]] = [w / 2 - 40, by], [w / 2 + 40, by]
    lm[MOUTH["top"]], lm[MOUTH["bottom"]] = [w / 2, by - mar * 40], [
        w / 2,
        by + mar * 40,
    ]
    return lm.astype("float32")


# ------------------------------------------------------------------ génération
def make_sequence(nom, fps=15, mode="ear", size=(640, 480)):
    """Renvoie la liste des FrameResult d'un scénario, frame par frame."""
    dt = 1.0 / fps
    ferme = tourne = baille = perdu = 0.0  # durées continues en cours (s)
    fenetre = deque(maxlen=int(60 * fps))  # pour le PERCLOS : 60 dernières secondes
    resultats, t = [], 0.0
    for duree, v in SCENARIOS[nom]:
        for _ in range(int(round(duree * fps))):
            if not v["face"]:  # visage perdu : plus aucun indicateur
                perdu += dt
                ferme = tourne = baille = 0.0
                r = FrameResult(
                    t_s=t,
                    face_found=False,
                    mode=mode,
                    fps=fps,
                    state=VISAGE_PERDU if perdu >= VISAGE_PERDU_S else NORMAL,
                )
            else:
                perdu = 0.0
                est_ferme = v["ear"] < EAR_SEUIL
                ferme = ferme + dt if est_ferme else 0.0
                tourne = (
                    tourne + dt
                    if (abs(v["yaw"]) > YAW_MAX or v["pitch"] < PITCH_MIN)
                    else 0.0
                )
                baille = baille + dt if v["mar"] > MAR_SEUIL else 0.0
                fenetre.append(est_ferme)
                etat = (
                    SOMNOLENCE
                    if ferme >= FERME_S
                    else DISTRACTION if tourne >= DISTRACTION_S else NORMAL
                )
                r = FrameResult(
                    t_s=t,
                    face_found=True,
                    state=etat,
                    landmarks=fake_landmarks(v["ear"], v["mar"], size),
                    ear=v["ear"],
                    mar=v["mar"],
                    yaw=v["yaw"],
                    pitch=v["pitch"],
                    roll=0.0,
                    cnn_prob=(0.95 if est_ferme else 0.03) if mode != "ear" else None,
                    eyes_closed=est_ferme,
                    closed_duration_s=ferme,
                    perclos=sum(fenetre) / len(fenetre),
                    yawning=baille >= BAILLEMENT_S,
                    mode=mode,
                    fps=fps,
                )
            resultats.append(r)
            t += dt
    return resultats


def check_all():
    """Vérifie le contrat sur chaque frame et les états attendus de chaque scénario."""
    for nom in SCENARIOS:
        seq = make_sequence(nom)
        for r in seq:
            check_result(r)
        vus = {r.state for r in seq} - {NORMAL}
        assert vus == ATTENDU[nom], f"{nom} : états vus {vus}, attendus {ATTENDU[nom]}"
    print(f"{len(SCENARIOS)} scénarios OK (contrat + états attendus)")


# ------------------------------------------------------------------ lecture en fenêtre
def jouer(noms):
    import cv2
    import ui
    from alarm import Alarm

    alarm, fps = Alarm({"alarm": {}}), 15
    for nom in noms:
        for r in make_sequence(nom, fps):
            frame = np.full((480, 640, 3), 60, np.uint8)  # fond gris uni
            ui.draw(frame, r)
            cv2.putText(
                frame, nom, (10, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1
            )
            alarm.update(r.state, r.t_s)
            cv2.imshow("mock_results (q = quitter)", frame)
            if cv2.waitKey(int(1000 / fps)) & 0xFF == ord("q"):
                alarm.close()
                return
    alarm.close()


if __name__ == "__main__":
    if "--check" in sys.argv:
        check_all()
    else:
        arg = [a for a in sys.argv[1:] if not a.startswith("-")]
        jouer(arg or list(SCENARIOS))
