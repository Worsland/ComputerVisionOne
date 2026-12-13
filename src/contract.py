"""Contrat partagé entre les composants P1 et P2.

Les noms, formats, constantes, conversions CSV et validation de `FrameResult`
définis ici sont la source de vérité pour le pipeline, l'interface et les tests.

Qui écrit quoi
    P1 : preprocessing.py, landmarks.py, features.py, state_machine.py, pipeline.py, main.py
    P2 : eye_classifier.py, ui.py, alarm.py, evaluate*.py, export_frame_scores.py, tools/

Les 6 règles à retenir
    1. Toutes les coordonnées sont en PIXELS, dans le repère de la frame de
       référence (voir REFERENCE_FRAME) : celle que reçoivent `ui.draw` et
       `crop_eyes`.
    2. « Visage perdu » = `landmarks is None` (jamais une exception).
    3. Une valeur indisponible vaut `None` (pas 0, pas NaN), sauf dans les CSV
       où elle devient une case vide.
    4. Les angles sont en DEGRÉS, les durées en SECONDES.
    5. `closed_prob` renvoie la probabilité que l'œil soit FERMÉ (1 = fermé),
       comme l'étiquette `closed` du jeu MRL.
    6. Les états sont les chaînes de STATES, jamais des nombres.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

# ===================================================================== 1. États
NORMAL = "NORMAL"
SOMNOLENCE = "SOMNOLENCE_SUSPECTEE"
DISTRACTION = "DISTRACTION_SUSPECTEE"
VISAGE_PERDU = "VISAGE_PERDU"
STATES = (NORMAL, SOMNOLENCE, DISTRACTION, VISAGE_PERDU)

# Priorité (README 4.8) : la somnolence l'emporte sur la distraction.
# Les deux peuvent être affichés ; `FrameResult.state` contient le plus grave.

# ===================================================================== 2. Landmarks
# Tableau float32 de forme (478, 2) : (x, y) en pixels. None si visage perdu.
N_LANDMARKS = 478
# Ordre p1..p6 attendu par eye_aspect_ratio (README 8, semaines 1-2)
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = {"left": 78, "right": 308, "top": 13, "bottom": 14}

# Frame de référence : la frame REDIMENSIONNÉE (largeur cfg preprocessing.width),
# SANS CLAHE, en BGR. Les landmarks sont calculés dessus (ou ramenés dessus),
# et c'est elle qu'on affiche et qu'on recadre pour le CNN, car le CNN a été
# entraîné sur des yeux non égalisés. (À valider avec P1 ; l'étude « avec/sans
# CLAHE » pourra changer ce choix via cfg cnn.use_clahe.)
REFERENCE_FRAME = "redimensionnée, sans CLAHE, BGR"

# ===================================================================== 3. Signatures
# `cfg` partout = le dict COMPLET chargé depuis config.yaml (yaml.safe_load) :
# chaque module y lit sa propre section (ui.draw -> cfg['ui'], Alarm -> cfg['alarm']...).
#
# --- P1 : landmarks.py
#   class FaceLandmarker:
#       def detect(self, frame_bgr, timestamp_ms: int) -> Optional[np.ndarray]:
#           """(478, 2) float32 en pixels, ou None si aucun visage."""
#
# --- P1 : features.py (mêmes signatures que le README)
#   def eye_aspect_ratio(pts) -> float                  # pts : (6, 2), ordre p1..p6
#   def mouth_aspect_ratio(top, bottom, left, right) -> float
#   def head_pose(landmarks, frame_shape) -> Optional[tuple[float, float, float]]
#       # (yaw, pitch, roll) en degrés. La CONVENTION DE SIGNE (quel côté est
#       # yaw > 0 ? pitch < 0 = tête vers le bas ?) est à écrire dans la
#       # docstring de head_pose : P1 la fixe, P2 l'affiche telle quelle.
#   EAR d'une frame = moyenne de l'EAR des deux yeux.
#
# --- P2 : eye_classifier.py
#   def crop_eyes(frame_bgr, landmarks) -> list[np.ndarray]
#       """[œil droit, œil gauche] recadrés (niveaux de gris, taille libre : le
#       redimensionnement à 32x32 est fait par cnn_model.preprocess).
#       Liste vide si le recadrage est impossible (œil hors image)."""
#   class EyeCNN:
#       def __init__(self, model_path: str)
#       def closed_prob(self, eye_img) -> float                  # 0..1, 1 = fermé
#       def closed_prob_many(self, eye_imgs) -> list[float]      # un seul appel : plus rapide
#   Probabilité d'une frame (mode cnn) = moyenne des deux yeux.
#
# --- P1 : pipeline.py
#   class Pipeline:
#       def __init__(self, cfg: dict, mode: str = "ear")         # "ear" | "cnn" | "both"
#       def process(self, frame_bgr, t_s: float) -> "FrameResult"
#   Le mode "both" calcule EAR ET CNN sur chaque frame (pour l'export des scores).
#   La décision d'état n'utilise que le mode choisi ("both" -> EAR par défaut).
#
# --- P2 : ui.py
#   def draw(frame_bgr, result: "FrameResult", cfg: Optional[dict] = None) -> np.ndarray
#       """Dessine sur la frame (en place) et la renvoie."""
#
# --- P2 : alarm.py
#   class Alarm:
#       def __init__(self, cfg: dict)
#       def update(self, state: str, t_s: float) -> None
#           """Non bloquant. Son différent pour SOMNOLENCE et DISTRACTION,
#           jamais deux sons à moins de alarm.min_gap_s d'écart."""
#
# --- P1 : main.py lit les touches (ui.py n'en lit aucune)
KEYS = {"q": "quitter", "m": "basculer EAR / CNN", "c": "calibration"}


# ===================================================================== 4. Résultat par frame
@dataclass
class FrameResult:
    """Tout ce que ui.draw et l'export ont besoin de savoir sur UNE frame."""

    t_s: float  # temps depuis le début de la vidéo, en secondes
    face_found: bool = False
    state: str = NORMAL  # une valeur de STATES
    landmarks: Optional[np.ndarray] = None  # (478, 2) ou None
    # --- indicateurs bruts (None = indisponible)
    ear: Optional[float] = None
    mar: Optional[float] = None
    yaw: Optional[float] = None  # degrés
    pitch: Optional[float] = None
    roll: Optional[float] = None
    cnn_prob: Optional[float] = (
        None  # P(fermé) moyenne des deux yeux ; None en mode "ear"
    )
    # --- indicateurs temporels (calculés par state_machine.py)
    eyes_closed: Optional[bool] = None  # décision lissée de la frame
    closed_duration_s: float = 0.0  # durée de fermeture continue en cours
    perclos: Optional[float] = None  # 0..1 sur la fenêtre cfg timing.perclos_window_s
    blink_count_per_min: int = 0
    blink_mean_duration_s: Optional[float] = None
    yawning: bool = False
    yawns_per_min: int = 0  # bâillements confirmés sur les 60 dernières secondes
    # --- système
    mode: str = "ear"  # mode utilisé pour la décision
    fps: float = 0.0


# ===================================================================== 5. Fichiers CSV
# 5.1 Annotations des vidéos maison (README 5)
ANNOTATION_COLUMNS = ("debut_s", "fin_s", "type")
EVENT_TYPES = (
    "yeux_fermes",
    "baillement",
    "hochement",
    "tete_cote",
    "regard_bas",
    "retro",
)
# État qu'une alerte doit produire pour « détecter » chaque type d'événement.
# None = pas d'état : le bâillement est un indice (FrameResult.yawning), il
# s'évalue à part (rappel et fausses détections par minute).
EVENT_TO_STATE = {
    "yeux_fermes": SOMNOLENCE,
    "hochement": SOMNOLENCE,
    "tete_cote": DISTRACTION,
    "regard_bas": DISTRACTION,
    "baillement": None,
}

# 5.2 Scores par frame, écrits par export_frame_scores.py (une ligne par frame).
# `state` et `yawning` servent à l'évaluation du système complet (evaluate_events.py) ;
# les autres colonnes servent à la comparaison EAR / CNN. Un fichier par mode
# (frame_scores_ear.csv, frame_scores_cnn.csv...) : `state` dépend du mode choisi.
FRAME_SCORES_COLUMNS = (
    "video",
    "frame",
    "t_s",
    "face_found",
    "ear",
    "cnn_prob",
    "mar",
    "yaw",
    "pitch",
    "state",
    "yawning",
)


def frame_scores_row(video: str, frame_idx: int, r: FrameResult) -> dict:
    """Une ligne de frame_scores.csv à partir d'un FrameResult (None -> case vide)."""
    return {
        "video": video,
        "frame": frame_idx,
        "t_s": round(r.t_s, 4),
        "face_found": int(r.face_found),
        "ear": r.ear,
        "cnn_prob": r.cnn_prob,
        "mar": r.mar,
        "yaw": r.yaw,
        "pitch": r.pitch,
        "state": r.state,
        "yawning": int(r.yawning),
    }


# ===================================================================== 6. Vérificateur
def check_result(r: FrameResult) -> None:
    """Lève une AssertionError si un FrameResult viole le contrat.

    À appeler dans les tests (pytest) et dans tools/mock_results.py : si le
    pipeline de P1 et les mocks de P2 passent tous les deux ce test, l'interface
    est compatible.
    """
    assert r.state in STATES, f"état inconnu : {r.state!r}"
    if r.landmarks is not None:
        assert r.landmarks.shape == (
            N_LANDMARKS,
            2,
        ), f"landmarks : forme {r.landmarks.shape}"
    if not r.face_found:
        assert r.landmarks is None, "face_found=False mais des landmarks sont fournis"
    for nom in ("cnn_prob", "perclos"):
        v = getattr(r, nom)
        assert v is None or 0.0 <= v <= 1.0, f"{nom} hors de [0, 1] : {v}"
    for nom in ("ear", "mar"):
        v = getattr(r, nom)
        assert v is None or v >= 0.0, f"{nom} négatif : {v}"
    assert r.closed_duration_s >= 0.0 and r.fps >= 0.0
    assert r.mode in ("ear", "cnn", "both"), f"mode inconnu : {r.mode!r}"


if __name__ == "__main__":
    # Auto-test minimal : `python src/contract.py`
    check_result(FrameResult(t_s=0.0))
    check_result(
        FrameResult(
            t_s=1.0,
            face_found=True,
            landmarks=np.zeros((N_LANDMARKS, 2), "float32"),
            ear=0.27,
            cnn_prob=0.03,
            state=NORMAL,
        )
    )
    print("contrat OK ; colonnes frame_scores :", FRAME_SCORES_COLUMNS)
