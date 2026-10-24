# README P1 : vision classique et moteur temporel

**Nom : Lina THMOUNI**

> ⚠️ **Prototype d'aide à la prévention** : le système ne remplace pas un dispositif de sécurité automobile certifié. Cette mention doit figurer dans l'interface, le rapport et la soutenance.

Projet de fin de module INFO-CV401 (Vision par Ordinateur & Deep Learning). Sujet : détection de la **somnolence** puis de la **distraction** du conducteur à partir d'une webcam, avec alerte visuelle et sonore. Le groupe compte 3 membres mais **seuls 2 sont actifs** : le travail a donc été redistribué en deux blocs indépendants (P1 et P2) qui se rejoignent à des points de fusion définis.

Ce fichier **complète** le `README.md` principal (théorie, données, barème) : il ne le remplace pas. Il décrit **votre** part, comment l'avancer seul, et comment la raccorder à celle de l'autre.

**Ordre recommandé par l'enseignant :** somnolence d'abord (semaines 1 à 4), distraction ensuite (semaines 5 et 6). Une première version géométrique + analyse temporelle suffit ; le CNN sert à la comparaison.

---

## Sommaire

1. [Votre mission](#1-votre-mission)
2. [Vos fichiers](#2-vos-fichiers)
3. [Contrat d'interface](#3-contrat-dinterface-section-identique-dans-les-deux-readme)
4. [Travailler de votre côté](#4-travailler-de-votre-côté)
5. [Guide pas à pas](#5-guide-pas-à-pas)
6. [Points de fusion](#6-points-de-fusion)
7. [Règles de travail avec Git](#7-règles-de-travail-avec-git)
8. [Vos livrables personnels](#8-vos-livrables-personnels)
9. [Pièges à éviter](#9-pièges-à-éviter)
10. [Si un troisième membre revient](#10-si-un-troisième-membre-revient)

---

## 1. Votre mission

**P1 : de l'image à l'état du conducteur.** Vous construisez tout ce qui transforme une frame de la caméra en un `FrameResult` complet : prétraitement, landmarks, indicateurs géométriques (EAR, MAR, clignements, pose de la tête) et logique temporelle (machine à états, fusion en trois états). Vous êtes aussi propriétaire de `main.py`, qui assemble les deux moitiés.

Ce que cela couvre dans les consignes de l'enseignant :

- étape 2 : détection et suivi du visage (landmarks) ;
- étape 3 : EAR, yeux fermés trop longtemps, clignements, bâillements, mouvements de tête ;
- étape 4 : orientation de la tête, regard prolongé sur le côté ou vers le bas ;
- étape 5 : fusion temporelle pour limiter les fausses alertes.

**Vous livrez en fin de projet :** un `Pipeline.process(frame, t)` fiable, des seuils justifiés par des mesures, des tests unitaires, la figure avant/après CLAHE, et l'assemblage du rapport.

---

## 2. Vos fichiers

| Fichier | Contenu |
|---|---|
| `src/contract.py` | `DriverState`, `FrameResult` (à pousser dans les 48 h) |
| `configs/config.yaml` | Sections `video`, `preprocessing`, `geometry`, `temporal` |
| `src/preprocessing.py` | Redimensionnement, débruitage, CLAHE sur le canal L, fonction `degrade()` |
| `src/landmarks.py` | MediaPipe Face Landmarker, points en pixels, visage perdu |
| `src/features.py` | EAR, MAR, détection de clignement, `head_pose` |
| `src/state_machine.py` | Lissage, hystérésis, chronomètres, PERCLOS, états |
| `src/pipeline.py` | Assemble le tout : `Pipeline.process()` |
| `main.py` | Boucle vidéo, arguments `--source`, `--mode`, `--no-clahe` |
| `scripts/download_models.py` | Téléchargement de `face_landmarker.task` |
| `tests/test_features.py`, `tests/test_state_machine.py` | Tests unitaires |
| `notebooks/02_ear_threshold.ipynb` | Histogrammes et choix des seuils |

**Vous ne touchez pas** à : `cnn_model.py`, `train_cnn.py`, `eye_classifier.py`, `evaluate*.py`, `export_frame_scores.py`, `ui.py`, `alarm.py` (ce sont les fichiers de P2).

---

## 3. Contrat d'interface (section identique dans les deux README)

C'est ce qui permet de travailler séparément puis de fusionner sans surprise. **Ne changez jamais une signature sans prévenir l'autre** (message + pull request).

### 3.1 Qui écrit quoi

| Fichier | Responsable | Rôle |
|---|---|---|
| `src/contract.py` | **P1** | Types partagés (`DriverState`, `FrameResult`) |
| `configs/config.yaml` | **P1** (sections `video`, `preprocessing`, `geometry`, `temporal`) et **P2** (sections `cnn`, `ui`, `alarm`) | Réglages. Chacun ne modifie que ses sections |
| `src/preprocessing.py`, `src/landmarks.py`, `src/features.py` | **P1** | Vision classique |
| `src/state_machine.py`, `src/pipeline.py`, `main.py` | **P1** | Logique temporelle, assemblage, boucle principale |
| `scripts/download_models.py` | **P1** | Télécharge `face_landmarker.task` |
| `src/cnn_model.py`, `src/train_cnn.py`, `src/eye_classifier.py` | **P2** | CNN, recadrage des yeux, prédiction |
| `src/evaluate.py`, `src/export_frame_scores.py`, `src/evaluate_events.py` | **P2** | Toutes les évaluations |
| `src/ui.py`, `src/alarm.py`, `tools/mock_results.py` | **P2** | Interface, son, données factices pour tester |

Règle : **on ne modifie pas le fichier de l'autre.** Si vous avez besoin d'un changement, ouvrez une issue ou envoyez un message.

### 3.2 Types partagés (`src/contract.py`, écrit par P1 dans les 48 h)

```python
from dataclasses import dataclass
from enum import Enum
from typing import Optional
import numpy as np


class DriverState(str, Enum):
    NORMAL = "NORMAL"
    SOMNOLENCE_SUSPECTEE = "SOMNOLENCE_SUSPECTEE"
    DISTRACTION_SUSPECTEE = "DISTRACTION_SUSPECTEE"
    VISAGE_PERDU = "VISAGE_PERDU"


@dataclass
class FrameResult:
    t: float                                   # horodatage en secondes
    face_found: bool
    landmarks: Optional[np.ndarray] = None     # (478, 2) pixels, None si visage perdu
    ear: Optional[float] = None
    mar: Optional[float] = None
    yaw: Optional[float] = None                # degrés
    pitch: Optional[float] = None
    roll: Optional[float] = None
    cnn_closed_prob: Optional[float] = None    # rempli en modes cnn et both
    eyes_closed: Optional[bool] = None         # décision par frame (après lissage)
    closure_duration: float = 0.0              # secondes de fermeture continue
    blink_rate: Optional[float] = None         # clignements par minute
    perclos: Optional[float] = None
    yawning: bool = False
    yawn_count: int = 0
    state: DriverState = DriverState.NORMAL
    alert_sound: bool = False                  # True quand l'alarme doit sonner
    fps: Optional[float] = None
```

### 3.3 Signatures

```python
# --- P1 ---
# preprocessing.py
def preprocess(frame_bgr, use_clahe=True, width=640): ...        # -> frame BGR
def degrade(frame_bgr, kind, level): ...   # kind: "dark" | "blur" | "noise" -> frame BGR (tests de robustesse)

# landmarks.py
class LandmarkDetector:
    def __init__(self, model_path): ...
    def detect(self, frame_bgr, t_ms): ...   # -> np.ndarray (478, 2) en pixels, ou None si visage perdu

# features.py
def eye_aspect_ratio(pts6): ...                       # -> float
def mouth_aspect_ratio(top, bottom, left, right): ... # -> float
def head_pose(landmarks, frame_shape): ...            # -> (yaw, pitch, roll) en degrés

# state_machine.py
class StateMachine:
    def __init__(self, cfg): ...
    def update(self, result): ...   # complète state, eyes_closed, closure_duration, yawning, alert_sound... et renvoie result

# pipeline.py
class Pipeline:
    def __init__(self, cfg, mode="ear"): ...   # mode : "ear" | "cnn" | "both"
    def process(self, frame_bgr, t): ...       # -> FrameResult complet

# --- P2 ---
# eye_classifier.py
def crop_eyes(frame_bgr, landmarks): ...        # -> (crop_gauche, crop_droit) en niveaux de gris, taille cnn.input_size
class EyeCNN:
    def __init__(self, model_path): ...
    def closed_prob(self, eye_crop_gray): ...   # -> float entre 0 (ouvert) et 1 (fermé)

# ui.py
def draw(frame_bgr, result): ...                # -> frame BGR avec tout l'affichage

# alarm.py
class Alarm:
    def __init__(self, cfg): ...
    def update(self, result): ...               # non bloquant ; son différent selon l'état
```

### 3.4 Modes du pipeline

| Mode | Décision « yeux fermés » | Usage |
|---|---|---|
| `ear` | EAR sous le seuil | Démo par défaut |
| `cnn` | `cnn_closed_prob` au-dessus de `cnn.closed_threshold` | Démo `--mode cnn` |
| `both` | EAR (mais les deux valeurs sont calculées et renseignées) | Export des scores pour comparer EAR et CNN |

### 3.5 Clés de `configs/config.yaml`

```yaml
video:                      # P1
  width: 640
preprocessing:              # P1
  clahe: true
  clip_limit: 2.0
  tile_grid: 8
  blur_kernel: 3
geometry:                   # P1
  ear_threshold: 0.21
  ear_hysteresis: 0.02
  mar_threshold: 0.6
  yaw_max_deg: 30
  pitch_min_deg: -20
  ear_valid_yaw_deg: 35     # au-delà, l'EAR n'est pas évalué
temporal:                   # P1
  smooth_frames: 4
  closure_alert_s: 2.0
  yawn_min_s: 1.5
  distraction_s: 2.0
  face_lost_s: 2.0
  perclos_window_s: 60
cnn:                        # P2
  model_path: models/eye_cnn.keras
  input_size: 24
  closed_threshold: 0.5
ui:                         # P2
  show_landmarks: true
  warning_text: "Prototype d'aide à la prévention"
alarm:                      # P2
  min_gap_s: 3.0
```

Les valeurs ci-dessus sont des **points de départ**, à remplacer par celles que vous mesurez.

### 3.6 Formats de fichiers partagés

**Nommage des vidéos maison** (dans `data/raw/home_videos/`) : `{sujet}_{scenario:02d}_{variante}.mp4`, par exemple `p1_03_yeux_fermes.mp4`. Sujets : `p1`, `p2`, puis `ext1`, `ext2`... pour d'éventuels volontaires extérieurs. L'annotation porte le même nom en `.csv`.

**CSV d'annotation** (un par vidéo) :

```
debut_s,fin_s,type
12.0,15.5,yeux_fermes
30.2,31.8,baillement
45.0,48.0,tete_cote
```

Types autorisés : `yeux_fermes`, `baillement`, `hochement`, `tete_cote`, `regard_bas`, `retro` (coup d'œil bref au rétroviseur : événement qui **ne doit pas** déclencher d'alerte).

| Type annoté | Alerte attendue |
|---|---|
| `yeux_fermes`, `hochement` | `SOMNOLENCE_SUSPECTEE` |
| `tete_cote`, `regard_bas` | `DISTRACTION_SUSPECTEE` |
| `baillement` | drapeau `yawning` (pas un changement d'état) |
| `retro` et tout passage sans événement | aucune alerte |

**CSV de scores par frame** (`reports/data/frame_scores.csv`, produit par `export_frame_scores.py`) :

```
video,frame,t,subject,label,ear,cnn_prob
p1_03_yeux_fermes,0,0.00,p1,0,0.31,0.04
```

`label` vaut 1 (fermé) dans un intervalle `yeux_fermes`, 0 (ouvert) quand le sujet regarde devant, et reste **vide** pour les frames à moins de 0,5 s d'une transition ou pendant un autre événement : elles sont ignorées dans les métriques.

---

## 4. Travailler de votre côté

Vous n'avez besoin ni du CNN ni de l'interface finale :

- **Affichage provisoire** : dans `main.py`, gardez une fonction `debug_overlay(frame, result)` en `cv2.putText` simple. Quand `ui.draw` de P2 arrive (M0 ou M1), vous la remplacez par un appel à `ui.draw`.
- **CNN absent** : `Pipeline` en mode `ear` ne doit pas importer TensorFlow. Importez `eye_classifier` seulement quand `mode` vaut `cnn` ou `both`.
- **Machine à états** : testez-la **sans caméra**, avec des séquences synthétiques (liste de `FrameResult` avec des EAR, yaw, pitch inventés). C'est le moyen le plus rapide d'attraper les bugs de logique.
- **Données** : filmez-vous (webcam) pour mesurer vos EAR et vos angles. Aucun jeu externe n'est nécessaire pour votre bloc.
- **Contrôle avant chaque pull request** : `pytest` passe, `python main.py --source 0` tourne, 15 FPS ou plus.

---

## 5. Guide pas à pas

### Semaine 1 : vers M0 (contrat figé)

1. **Dans les 48 h** : écrire `src/contract.py` (section 3.2), `configs/config.yaml` (section 3.5) et un `Pipeline` minimal qui renvoie un `FrameResult` factice. Pousser. P2 en a besoin pour ses stubs.
2. **`preprocessing.py`** : redimensionnement à 640 px de large, `cv2.GaussianBlur`, conversion BGR vers Lab, CLAHE sur le canal L (`cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))`), retour en BGR. Produire la **figure avant/après** sur une image sombre et une image en contre-jour.
3. **`landmarks.py`** avec l'API Tasks (vérifiez avec la documentation de votre version de MediaPipe) :

```python
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

options = vision.FaceLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path="models/face_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1,
    output_facial_transformation_matrixes=True,   # utile pour vérifier head_pose
)
detector = vision.FaceLandmarker.create_from_options(options)

# à chaque frame (t_ms croissant, en entier) :
rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
res = detector.detect_for_video(
    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(t_ms))
# res.face_landmarks[0] : points normalisés -> multiplier x par la largeur, y par la hauteur
```

   Renvoyer un tableau (478, 2) en pixels, ou `None` si aucun visage. **Dessiner les indices** pour les vérifier :

```python
RIGHT_EYE = [33, 160, 158, 133, 153, 144]     # ordre p1..p6
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
MOUTH = {"left": 78, "right": 308, "top": 13, "bottom": 14}
```

4. **`features.py`** : `eye_aspect_ratio` et `mouth_aspect_ratio` (formules dans le README principal, section 4), puis `tests/test_features.py` avec des points synthétiques d'EAR connu.
5. **`main.py`** : ouvrir la webcam ou un fichier (`--source`), appeler `Pipeline.process`, afficher, mesurer les FPS. Utiliser le **temps réel** (`time.time()` ou le temps de la vidéo) pour `t`, jamais un compteur de frames : le FPS varie.
6. **`scripts/download_models.py`** : télécharge `face_landmarker.task` dans `models/` (adresse dans la documentation MediaPipe).

### Semaine 2 : vers M1 (démo EAR/MAR en direct)

7. **Notebook `02_ear_threshold`** : enregistrer vos EAR yeux ouverts puis yeux fermés (webcam), tracer les histogrammes, choisir un seuil initial, le mettre dans `config.yaml`.
8. **Détection de clignement** (dans `features.py`) : un clignement est une baisse de l'EAR sous le seuil pendant 2 frames ou plus, suivie d'une réouverture ; durée typique 0,1 à 0,4 s. Produire la fréquence (par minute) et la durée moyenne.
9. **`state_machine.py` v1**, pseudo-code :

```
à chaque frame (avec le temps t) :
    si pas de visage : gérer le compteur "visage perdu", ne rien conclure sur les yeux
    sinon :
        fermé_brut = ear < seuil                       # hystérésis : rouvrir seulement si ear > seuil + marge
        fermé = vote majoritaire sur les smooth_frames dernières frames
        si fermé : closure_duration += dt   sinon : closure_duration = 0
        si closure_duration > closure_alert_s : état = SOMNOLENCE_SUSPECTEE, alert_sound = True
```

   Tests : un clignement de 0,3 s ne déclenche jamais ; 3 s de fermeture déclenche ; le visage perdu ne plante pas.
10. **Fusion M1** (voir section 6).

### Semaines 3-4 : vers M2 (somnolence complète)

11. **Bâillement** : MAR supérieur à `mar_threshold` pendant plus de `yawn_min_s` ; compteur par minute. Fixer le seuil MAR sur vos vidéos (et YawDD si P2 l'a obtenu).
12. **Valeurs EAR par frame** : quand les vidéos annotées existent, P2 fait tourner `export_frame_scores.py`. Vous **analysez les échecs de l'EAR** : lister 10 à 20 faux positifs et faux négatifs, sauvegarder les images, identifier les causes (lunettes, reflets, yeux plissés, regard vers le bas, landmarks ratés). Rédiger 1 paragraphe.
13. **Valider le seuil** : P2 le choisit sur la validation et le teste (voir son README). Vous ajustez `config.yaml` avec le résultat.
14. **`degrade(frame, kind, level)`** : fonctions pour assombrir, flouter, bruiter une frame. P2 s'en sert pour les tests de robustesse.
15. **Début de `head_pose`** (fin de semaine 4) : `solvePnP` sur six points (bout du nez, menton, coins des yeux, coins de la bouche) avec un modèle 3D générique. Même brute, livrez-la à M2.
16. **Fusion M2.**

### Semaines 5-6 : vers M3 puis M4 (distraction, fusion, finition)

17. **`head_pose` finalisée** : lissage, convention de signe **documentée**, vérification en bougeant la tête (option : comparer à la matrice de transformation du Face Landmarker). Tracer yaw et pitch dans le temps sur vos vidéos de distraction et **choisir les seuils**.
18. **Distraction** : |yaw| au-dessus de `yaw_max_deg` ou pitch sous `pitch_min_deg` pendant plus de `distraction_s` secondes. Un coup d'œil bref (scénario 6, rétroviseur) ne déclenche rien. Au-delà de `ear_valid_yaw_deg`, ne pas évaluer l'EAR.
19. **Fusion des trois états**, avec les règles : la somnolence est prioritaire sur la distraction ; tête baissée + yeux fermés = somnolence, tête baissée + yeux ouverts = distraction ; visage perdu plus de `face_lost_s` = `VISAGE_PERDU`.
20. **Extensions** par ordre de valeur : 🟡 PERCLOS (60 s), 🟡 calibration de 10 s (seuil = environ 75 % de l'EAR moyen, touche `c`), 🟡 hochements de tête (chute répétée du pitch), 🟢 regard par l'iris.
21. **Fusion M3**, puis **M4** : PEP8 (`black`, `flake8`), docstrings, `pip freeze > requirements.txt`, **installation sur une machine propre**.

---

## 6. Points de fusion

Chaque personne avance seule entre deux points de fusion, puis vous faites une **session de fusion** ensemble (30 à 60 min).

| Point | Quand | P1 apporte | P2 apporte | Test de fusion |
|---|---|---|---|---|
| **M0** : contrat figé | Fin semaine 1 | `contract.py`, `config.yaml`, `main.py`, `Pipeline` (même partiel), landmarks + EAR/MAR si prêts | Stubs de `eye_classifier.py`, `ui.draw` v0, `alarm.py`, `tools/mock_results.py` ; MRL exploré, splits faits | `python main.py --source 0` ouvre la fenêtre et affiche des valeurs sans planter ; `pytest` passe |
| **M1** : démo EAR/MAR | Fin semaine 2 | Pipeline réelle (prétraitement, landmarks, EAR, MAR), seuil initial, machine à états v1 | `ui` v1 (états, jauges), `alarm` réel, premières vidéos | Démo à 15 FPS ou plus, alerte à 2 s avec son |
| **M2** : somnolence complète | Fin semaine 4 | Clignements, bâillements, machine à états testée, `degrade()`, `head_pose` brute | CNN entraîné, `eye_classifier` réel, `export_frame_scores`, tableau EAR/CNN, vidéos annotées | `--mode cnn` fonctionne ; l'export tourne sur une vidéo annotée |
| **M3** : distraction | Milieu semaine 5 | `head_pose` finalisée, distraction, fusion des trois états | `ui` à trois états, sons distincts, `evaluate_events` sur la vraie pipeline | Scénarios 6, 7, 8 se comportent comme prévu ; le tableau d'événements est produit |
| **M4** : gel du code | Début semaine 6 | Qualité du code, `requirements.txt`, test sur machine propre | Évaluations de robustesse, tableau par scénario, vidéo de secours | Plus aucune nouvelle fonctionnalité : rapport et diapositives |

**Rituel de fusion :**

1. Chacun pousse sa branche et ouvre une pull request.
2. L'autre relit et teste (`git pull`, `pytest`, lancer la démo).
3. Fusion dans `main`, puis les deux repartent de `main` à jour (`git pull --rebase`).
4. Noter en une ligne ce qui a changé dans le contrat, s'il y a eu un changement.

---

## 7. Règles de travail avec Git

- Une branche par fonctionnalité, préfixée par votre rôle : `p1/landmarks`, `p2/cnn`...
- `main` doit toujours fonctionner : on y entre uniquement par pull request relue par l'autre.
- Commits petits et fréquents, message clair (`features: ajoute head_pose`).
- **Chacun ne modifie que ses fichiers** (voir 3.1). C'est ce qui évite presque tous les conflits.
- Pour `config.yaml`, chacun ne touche que ses sections.
- `data/` n'est jamais dans Git. Les modèles légers (`eye_cnn.keras`) peuvent l'être ; `face_landmarker.task` se télécharge avec `scripts/download_models.py`.
- Poussez au moins une fois par jour de travail : une machine qui plante ne doit pas faire perdre une semaine.

---

## 8. Vos livrables personnels

**Pour le rapport (vous l'assemblez à M4 avec la partie de P2) :**

- introduction, choix du sujet, objectifs, avertissement prototype, schéma du pipeline ;
- prétraitement et figure CLAHE ;
- EAR, MAR, clignements, pose de la tête, PERCLOS (justification mathématique) ;
- fusion temporelle : états, priorités, seuils et comment vous les avez choisis ;
- analyse des échecs de l'EAR et analyse de robustesse (les chiffres viennent des exécutions de P2) ;
- limites du système et **tableau des contributions individuelles**.

Longueur totale : 6 à 10 pages, export PDF.

**Pour la soutenance** (12 min d'exposé, **6 min chacun**) : vous parlez du contexte (1), du pipeline et de la fusion temporelle (2), du prétraitement (1) et d'EAR/MAR/pose de la tête (2). Pendant la démo, vous êtes le **pilote** (au clavier) pendant que P2 joue le conducteur, puis vous échangez. **Chacun doit maîtriser tout le pipeline**, y compris la partie de l'autre.

---

## 9. Pièges à éviter (votre bloc)

1. **Compter les frames au lieu du temps** : « 2 secondes » ne vaut pas « 60 frames », le FPS varie.
2. **Pas d'hystérésis ni de lissage** : l'état clignote et l'alerte devient inutilisable.
3. **EAR évalué avec la tête très tournée** : l'œil est vu de profil, la valeur est fausse.
4. **Regarder le rétroviseur = distraction** : sans durée minimale, le système sonne tout le temps.
5. **Convention de signe des angles non documentée** : P2 et le jury ne sauront pas ce que veut dire « pitch négatif ».
6. **Seuils choisis à l'œil sur une seule personne** : vérifiez sur les vidéos de P2 aussi.
7. **MediaPipe** : l'horodatage en mode vidéo doit être croissant ; une API différente selon la version est la cause d'erreurs la plus fréquente.
8. **Importer TensorFlow dans le mode `ear`** : démarrage lent et dépendance inutile.

---

## 10. Si un troisième membre revient

Tâches de votre bloc les plus faciles à lui confier, car peu couplées au reste : la figure CLAHE et la comparaison de filtres, le PERCLOS, la calibration, `degrade()`, le journal CSV, la relecture du rapport.
