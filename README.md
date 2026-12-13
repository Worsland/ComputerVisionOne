# 😴 Détection de somnolence et de distraction du conducteur

**Module INFO-CV401 : Vision par Ordinateur & Deep Learning**
Projet de fin de module, équipe de 3 étudiants, Cycle Ingénieur Informatique (M1)

> Un système de vision par webcam qui surveille le visage d'un conducteur en temps réel, détecte les signes de **somnolence** (yeux fermés, clignements anormaux, bâillements, tête qui tombe) et de **distraction** (tête ou regard détournés sur le côté ou vers le bas), affiche l'état du conducteur (*normal*, *somnolence suspectée* ou *distraction suspectée*) et déclenche une alerte sonore et visuelle.
>
> ⚠️ **Prototype d'aide à la prévention** : ce système ne remplace pas un dispositif de sécurité automobile certifié.

---

## Sommaire

1. [Contexte et objectifs](#1-contexte-et-objectifs)
2. [Fonctionnalités](#2-fonctionnalités)
3. [Architecture du pipeline](#3-architecture-du-pipeline)
4. [Bases théoriques](#4-bases-théoriques)
5. [Données](#5-données)
6. [Structure du dépôt](#6-structure-du-dépôt)
7. [Installation et lancement](#7-installation-et-lancement)
8. [Guide pas à pas](#8-guide-pas-à-pas)
9. [Protocole d'évaluation](#9-protocole-dévaluation)
10. [Répartition des rôles](#10-répartition-des-rôles)
11. [Livrables](#11-livrables)
12. [Correspondance avec le barème](#12-correspondance-avec-le-barème)
13. [Pièges à éviter](#13-pièges-à-éviter)
14. [Références](#14-références)

---

## 1. Contexte et objectifs

La somnolence et la distraction au volant sont parmi les causes majeures d'accidents graves. Les constructeurs équipent leurs véhicules de systèmes de surveillance du conducteur, et ils sont obligatoires sur les véhicules neufs vendus dans l'UE depuis juillet 2024.

**Notre mission :** concevoir un prototype de système de surveillance directe du conducteur (par caméra embarquée ou webcam), capable de détecter en temps réel les signes de **somnolence** et les comportements de **distraction**, l'évaluer rigoureusement, et comparer deux approches pour estimer l'état des yeux :

| Approche | Principe |
|---|---|
| **Classique / géométrique** | Landmarks du visage, puis calcul de ratios géométriques (EAR, MAR), angles de la tête, seuils |
| **Deep learning** | CNN léger qui classe directement l'image de l'œil en *ouvert* ou *fermé* (option : CNN de comportement pour repérer l'usage du téléphone) |

**Démarche recommandée :** commencer par la **somnolence** (phase 1), puis ajouter la **distraction** (phase 2). Une première version fondée sur des indicateurs géométriques du visage et une analyse temporelle suffit à produire un système complet ; le CNN apporte la comparaison attendue dans ce module de deep learning.

> ⚠️ **Avertissement.** Ce projet est un prototype d'aide à la prévention. Il ne remplace pas un dispositif de sécurité automobile certifié et n'a pas été validé en conditions réelles de conduite. Cette limite doit apparaître dans le README, l'interface, le rapport et la soutenance.

**Objectifs mesurables :**

- Détecter les yeux fermés avec un **rappel supérieur à 90 %** sur le jeu de test du classifieur d'œil.
- **Somnolence** : déclencher l'alerte quand les yeux restent fermés **plus de 2 secondes** ; un clignement normal (0,1 à 0,4 s) ne doit jamais déclencher l'alarme ; mesurer aussi la fréquence des clignements et les bâillements.
- **Distraction** : déclencher l'alerte quand la tête (ou le regard) reste détournée sur le côté ou vers le bas **plus de 2 secondes** ; un coup d'œil bref au rétroviseur ne doit rien déclencher (seuils à valider sur vos données).
- **Fusion temporelle** : afficher un état du conducteur (normal, somnolence suspectée, distraction suspectée) calculé sur plusieurs frames pour limiter les fausses alertes.
- Fonctionner en temps réel, **au moins 15 FPS sur CPU**.
- Évaluer avec le **F1-score, le rappel, le taux de fausses alertes (par minute) et le délai de détection**, et comparer EAR contre CNN avec des métriques chiffrées (accuracy, précision, rappel, F1, matrice de confusion, courbe ROC).
- Analyser la robustesse : **éclairage, lunettes, mouvements de tête**.

---

## 2. Fonctionnalités

**Phase 1 : somnolence (socle obligatoire, à terminer en priorité)**

- [x] Acquisition vidéo : boucle webcam/fichier implémentée (`main.py`), lancement webcam vérifié
- [x] Prétraitement : redimensionnement, débruitage et CLAHE
- [x] Détection MediaPipe Face Landmarker et gestion de l'absence de visage
- [x] Calcul de l'**EAR** (yeux) et du **MAR** (bouche)
- [x] Détection temporelle des yeux fermés ; seuil de 2 s couvert par tests synthétiques et vérifié en live
- [x] Mesure et affichage de la fréquence et de la durée moyenne des clignements (validés lors des essais live)
- [x] Compteur glissant des bâillements confirmés par minute (détection MAR/durée implémentée)
- [x] CNN œil ouvert/fermé entraîné et évalué sur MRL ; comparaison EAR/CNN faite avec le parcours live guidé
- [x] Machine à états temporelle (lissage, hystérésis) et alarme sonore non bloquante
- [x] Interface OpenCV et affichage des indicateurs ; lisibilité webcam validée
- [x] Essais fonctionnels live en modes EAR et CNN (parcours guidé) ; l'évaluation chiffrée événementielle sur vidéos annotées reste facultative

**Phase 2 : distraction (obligatoire, une fois la phase 1 stable)**

- [x] **Pose de la tête** (yaw/pitch/roll) par `solvePnP` ; convention testée sur poses synthétiques et validée sur mouvements réels
- [x] Détection d'une tête détournée de façon prolongée (côtés, vers le bas) après 2 s
- [x] **Fusion temporelle** : états, priorités et gestion du « visage perdu », testée sur séquences synthétiques
- [ ] Évaluation du système complet sur vidéos : F1, rappel, fausses alertes par minute, délai de détection (le mode factice est vérifié)
- [ ] Étude de robustesse sur données réelles : éclairage, lunettes, mouvements de tête, avec et sans CLAHE

**Extensions (si le temps le permet, par ordre de valeur)**

- [ ] **Hochements de tête** (chute du pitch) comme indice d'endormissement
- [x] Score **PERCLOS** sur fenêtre glissante de 60 s (calcul temporel implémenté, à valider sur vidéo)
- [ ] **Calibration automatique** de 10 secondes au démarrage (seuil EAR personnalisé)
- [ ] **Direction du regard** à partir des points de l'iris (indices 468 à 477)
- [ ] **Comportement téléphone** : CNN entraîné sur State Farm, uniquement si les données et les annotations le permettent
- [ ] Interface Streamlit avec journal des événements et graphiques

---

## 3. Architecture du pipeline

```
 Webcam / Vidéo (visage et haut du corps du conducteur)
                              │
                              ▼
┌──────────────────────────────────────────────────────────┐
│ 1. Acquisition vidéo + prétraitement                     │
│    redimensionnement, débruitage, CLAHE (canal L)        │
└──────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────┐
│ 2. Détection et suivi du visage                          │
│    MediaPipe Face Landmarker (mode vidéo), 478 points    │
│    repli : Haar cascade si échec                         │
└──────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────┐
│ 3. Indicateurs de SOMNOLENCE (phase 1)                   │
│    ├─ EAR : fermeture des yeux, durée, clignements       │
│    ├─ MAR : bâillements                                  │
│    ├─ Recadrage des yeux ──► CNN (option --mode cnn)     │
│    └─ Hochements de tête (chute du pitch)                │
├──────────────────────────────────────────────────────────┤
│ 4. Indicateurs de DISTRACTION (phase 2)                  │
│    ├─ Pose de la tête (solvePnP) : yaw, pitch, roll      │
│    ├─ Tête ou regard détourné (côtés, vers le bas)       │
│    └─ Option : comportement téléphone (CNN State Farm)   │
└──────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────┐
│ 5. Fusion temporelle                                     │
│    lissage, hystérésis, durées minimales, PERCLOS        │
│    états : normal / somnolence / distraction             │
└──────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────┐
│ 6. Système d'alerte et interface                         │
│    état affiché, alarme sonore, journal                  │
└──────────────────────────────────────────────────────────┘
```

---

## 4. Bases théoriques

### 4.1 EAR (Eye Aspect Ratio)

Avec six points autour de l'œil (p1 et p4 aux coins, p2, p3 en haut, p5, p6 en bas) :

```
EAR = ( ||p2 - p6|| + ||p3 - p5|| ) / ( 2 · ||p1 - p4|| )
```

- Œil ouvert : EAR autour de 0,25 à 0,35.
- Œil fermé : EAR proche de 0, généralement sous 0,20.
- Le ratio est invariant à l'échelle (distance à la caméra), mais dépend du visage : d'où la calibration.

### 4.2 MAR (Mouth Aspect Ratio)

```
MAR = ||lèvre_haut_interne - lèvre_bas_interne|| / ||coin_gauche - coin_droit||
```

Un MAR élevé (par exemple supérieur à 0,6) maintenu plus de 1,5 s indique un bâillement (à distinguer de la parole : c'est le rôle de la durée).

### 4.3 PERCLOS

Pourcentage de temps pendant lequel les yeux sont fermés (au moins 80 % de fermeture) sur une fenêtre glissante, classiquement 1 minute. C'est une mesure de référence dans la littérature de la somnolence. Un PERCLOS supérieur à environ 0,15 à 0,20 indique une fatigue importante (seuils à valider expérimentalement sur vos données).

### 4.4 Pose de la tête

On associe six points 2D du visage (bout du nez, menton, coins des yeux, coins de la bouche) à un modèle 3D générique, puis `cv2.solvePnP` donne la rotation de la tête. On en déduit les angles yaw (gauche/droite), pitch (haut/bas) et roll. Un |yaw| élevé maintenu indique une tête ou un regard détourné sur le côté ; un pitch fortement négatif maintenu indique une tête ou un regard vers le bas (téléphone, objet) ; une chute rapide du pitch suivie d'un redressement est typique d'un hochement de tête (micro-sommeil).

Points de départ à valider sur vos vidéos : |yaw| supérieur à environ 30°, pitch inférieur à environ -20° (le signe dépend de votre convention : documentez-la). Le Face Landmarker peut aussi fournir une matrice de transformation faciale, utile pour **vérifier** votre `solvePnP`.

**Attention :** quand la tête est très tournée, l'EAR devient peu fiable (l'œil est vu de profil). La machine à états ne doit pas en conclure « yeux fermés » dans ce cas.

### 4.5 CLAHE

Égalisation adaptative d'histogramme limitée en contraste, appliquée **sur le canal L de l'espace Lab** pour ne pas déformer les couleurs. Elle compense le contre-jour et la faible luminosité.

### 4.6 CNN œil ouvert/fermé

- Entrée : image d'œil en niveaux de gris, 24×24 ou 32×32, normalisée entre 0 et 1.
- Architecture indicative : 3 blocs `Conv2D + ReLU + MaxPooling`, `Dropout(0.3 à 0.5)`, `Dense(64)`, `Dense(1, sigmoid)`.
- Perte : `binary_crossentropy`. Augmentation : rotations légères, variations de luminosité, flou léger.

### 4.7 Clignements et hochements de tête

Un clignement est une baisse de l'EAR sous le seuil pendant quelques frames consécutives, suivie d'une réouverture ; il dure typiquement 0,1 à 0,4 s. On en tire la **fréquence** (clignements par minute) et la **durée moyenne**. Avec la fatigue, les clignements ont tendance à devenir plus longs et plus lents, et de vraies fermetures prolongées apparaissent. Ces mesures sont des indices, à interpréter sur une fenêtre de temps, pas image par image.

### 4.8 Fusion temporelle et états du conducteur

Chaque indicateur est instable image par image ; on les combine donc sur plusieurs frames (moyenne glissante de 3 à 5 frames, hystérésis, durée minimale) pour décider d'un état. Valeurs ci-dessous : points de départ à valider expérimentalement.

| Indicateur | Condition | État |
|---|---|---|
| Yeux fermés en continu | EAR sous le seuil pendant plus de 2 s | Somnolence suspectée |
| PERCLOS (extension) | supérieur à environ 0,15 sur 60 s | Somnolence suspectée |
| Bâillement | MAR supérieur à environ 0,6 pendant plus de 1,5 s, répété | Indice de somnolence |
| Clignements | durée moyenne en hausse, fermetures prolongées | Indice de somnolence |
| Hochement de tête (extension) | chute du pitch répétée | Indice de somnolence |
| Tête détournée | \|yaw\| supérieur à environ 30° pendant plus de 2 s | Distraction suspectée |
| Tête ou regard vers le bas | pitch inférieur à environ -20° pendant plus de 2 s | Distraction suspectée |
| Visage perdu | aucun visage pendant plus de 2 s | Traité comme suspect, à documenter |

Règles de décision à écrire explicitement :

- **Priorité** : la somnolence l'emporte sur la distraction (c'est le risque le plus grave) ; les deux peuvent être affichés.
- **Tête baissée** : yeux fermés → somnolence ; yeux ouverts → distraction.
- **Regard bref** (rétroviseur, moins de 1 s) : aucune alerte, d'où la durée minimale.
- **Fiabilité** : si |yaw| est grand, ne pas évaluer l'EAR.
- **Sortie** : un état parmi `NORMAL`, `SOMNOLENCE_SUSPECTEE`, `DISTRACTION_SUSPECTEE` (et éventuellement `VISAGE_PERDU`), plus les valeurs brutes pour l'affichage.

---

## 5. Données

| Jeu de données | Usage | Remarque |
|---|---|---|
| **MRL Eye Dataset** | Entraînement/test du CNN œil ouvert/fermé (images) | Plus de 80 000 images d'yeux, plusieurs sujets, avec ou sans lunettes, plusieurs conditions d'éclairage |
| **YawDD** ([IEEE DataPort](https://ieee-dataport.org/documents/yawdd-yawning-detection-dataset)) | Évaluation des bâillements (MAR) | Vidéos de conducteurs ; vérifier les conditions d'accès (connexion IEEE DataPort) |
| **NTHU-DDD** ([page du jeu](https://cv.cs.nthu.edu.tw/php/callforpaper/datasets/DDD/)) | Évaluation de la somnolence au niveau vidéo | L'accès peut nécessiter une demande : à lancer dès la semaine 1 ; prévoir un plan B si l'accès tarde |
| **State Farm Distracted Driver** ([Kaggle](https://www.kaggle.com/c/state-farm-distracted-driver-detection)) | Option : classifier des comportements de distraction (téléphone, etc.) | Compte Kaggle et acceptation des règles ; 10 classes, fichier `driver_imgs_list.csv` avec l'identifiant du conducteur ; la vue (caméra latérale) diffère d'une webcam frontale |
| **Essai webcam guidé** | Vérification fonctionnelle courte du système complet | Six exercices sont proposés à l'écran ; aucune vidéo n'est enregistrée |
| **Vidéos annotées (optionnelles)** | Calcul de métriques événementielles (rappel, F1, fausses alertes, délai) | À envisager seulement si une évaluation quantitative complète est nécessaire |

> ⚠️ Vérifiez l'accès et les licences de chaque jeu de données, et téléchargez-les dès la semaine 1. Le projet reste présentable avec MRL, les tests automatiques et une démonstration webcam guidée. Les vidéos annotées ne sont pas un prérequis pour avancer.

**Règle d'or : découpez train/validation/test PAR SUJET** (une personne ne doit apparaître que dans un seul sous-ensemble). Sinon le CNN mémorise les visages et votre accuracy est artificiellement gonflée. Le nom des fichiers MRL contient l'identifiant du sujet ; pour State Farm, utilisez `driver_imgs_list.csv`.

### Essai webcam guidé (sans tournage ni annotation)

Le parcours intégré demande six actions courtes : rester au repos, cligner naturellement,
fermer les yeux, faire un coup d'œil bref, tourner la tête et regarder vers le bas.
Il compare les états du système aux états attendus et écrit un résultat par exercice
dans `reports/data/live_test_results.csv`. Aucune image ni vidéo n'est sauvegardée.

Cet essai est une vérification fonctionnelle indicative, pas une mesure de F1 ou de
rappel : l'action réalisée n'est pas vérifiée indépendamment et le résultat dépend
de la webcam, de la lumière et de la personne. Les vidéos annotées restent une option
si une évaluation événementielle quantitative est demandée. Voir le
[protocole live simplifié](docs/scenarios_tournage.md).

---

## 6. Structure du dépôt

```
drowsiness-detection/
├── README.md
├── TODO.md
├── requirements.txt
├── main.py                  # point d'entrée : python main.py --source 0
├── configs/
│   └── config.yaml          # seuils, tailles, chemins
├── data/                    # (ignoré par git)
│   ├── raw/
│   └── processed/
├── models/
│   ├── eye_cnn.keras        # modèle entraîné
│   └── face_landmarker.task # modèle MediaPipe (téléchargé)
├── notebooks/
│   ├── 01_exploration.ipynb
│   ├── 02_ear_threshold.ipynb
│   ├── 03_cnn_training.ipynb
│   └── 04_distraction_statefarm.ipynb   # optionnel
├── src/
│   ├── preprocessing.py     # débruitage, CLAHE, normalisation
│   ├── landmarks.py         # MediaPipe Face Landmarker, indices yeux/bouche
│   ├── features.py          # EAR, MAR, clignements, pose de la tête
│   ├── cnn_model.py         # architecture Keras
│   ├── train_cnn.py         # entraînement
│   ├── state_machine.py     # logique temporelle, fusion, états, alertes
│   ├── alarm.py             # son
│   ├── ui.py                # overlay OpenCV
│   ├── evaluate.py          # métriques du classifieur d'œil
│   └── evaluate_events.py   # métriques événementielles (vidéos annotées)
├── tests/
│   ├── test_features.py
│   └── test_state_machine.py
├── reports/
│   ├── figures/
│   └── rapport.pdf
└── docs/
    └── soutenance.pdf
```

---

## 7. Installation et lancement

### Prérequis

- Python 3.10 ou plus
- Une webcam (ou une vidéo de test)
- Git

### Installation

```bash
git clone <url-du-depot>
cd drowsiness-detection
python -m venv venv
source venv/bin/activate        # Windows : venv\Scripts\activate
pip install -r requirements.txt
```

### `requirements.txt` (point de départ)

```
opencv-python
mediapipe
numpy
scipy
matplotlib
scikit-learn
tensorflow
pyyaml
pygame
pandas
streamlit        # optionnel
pytest           # optionnel
```

> Fixez les versions exactes avec `pip freeze` une fois que tout fonctionne, pour garantir la reproductibilité. Ce projet utilise l'API **Face Landmarker (Tasks)** de MediaPipe : téléchargez le fichier `face_landmarker.task` depuis la documentation officielle, placez-le dans `models/` et utilisez le mode vidéo pour bénéficier du suivi. L'ancienne API `solutions.face_mesh` est à éviter, car elle n'est plus la voie recommandée.

### État actuel et vérifications sans vidéo

Le pipeline, la boucle principale, le détecteur MediaPipe, les modes EAR/CNN et la machine à états sont implémentés et validés. Les tests automatiques passent (96 tests) et les scénarios factices couvrent l'interface ainsi que l'évaluation événementielle. Les parcours live guidés ont été refaits en modes EAR et CNN : les essais webcam fonctionnent correctement, y compris la pose de la tête (tête tournée, regard vers le bas). Le FPS mesuré en direct est de 50 à 75 FPS (objectif : au moins 15). Ces essais restent des vérifications fonctionnelles indicatives (une personne, une webcam), pas des mesures de F1 ou de rappel. Les résultats sont dans `reports/data/`. La touche `c` affiche encore un message ; la calibration interactive n'est pas implémentée (extension).

**Qualité du code** : formaté avec `black`, vérifié avec `flake8` (ignorant E402/E203 faux positifs), `requirements.txt` figé via `pip freeze`. Le pipeline mock complet est validé :

```bash
python tools/mock_results.py --check
python -m pytest tests -q
python src/export_frame_scores.py --mock --out reports/data/frame_scores_mock.csv --mode both
python src/evaluate_events.py --mock --scores reports/data/frame_scores_mock.csv --by all
```

### Lancer la démonstration (1 ligne)

```bash
python main.py --source 0                 # webcam
python main.py --source video_test.mp4    # fichier vidéo
python main.py --source 0 --mode cnn      # utiliser le CNN au lieu de l'EAR
python main.py --source 0 --mode ear --guided-test  # parcours live guidé
```

Dans le parcours guidé : `Espace` démarre, `n` passe l'exercice courant et `q`
quitte. Les résultats sont enregistrés dans `reports/data/live_test_results.csv`
par défaut ; choisissez un autre chemin avec `--live-test-results`.

---

## 8. Guide pas à pas

### Étape 0 : Mise en place (avant la semaine 1)

1. Créer le dépôt GitHub, inviter tous les membres.
2. Convenir d'un workflow Git : une branche par fonctionnalité (`feat/ear`, `feat/cnn`…), pull request relue par un autre membre, `main` toujours fonctionnel.
3. Créer la structure de dossiers de la section 6 et le `.gitignore` (`data/`, `venv/`, `__pycache__/`, `*.keras` lourds).
4. Faire valider le sujet par l'enseignant, en précisant la comparaison EAR contre CNN.
5. Chaque membre installe l'environnement et vérifie que la webcam s'ouvre avec ce test :

```python
import cv2
cap = cv2.VideoCapture(0)
ok, frame = cap.read()
print("Webcam OK" if ok else "Problème webcam")
cap.release()
```

---

### Semaines 1-2 : Jalon 1, données, prétraitement, landmarks

**Objectif : une webcam qui affiche le visage, les landmarks et l'EAR en direct.**

1. **Télécharger les données** (MRL Eye Dataset en priorité ; YawDD, NTHU-DDD et State Farm selon l'accès, faire les demandes dès maintenant) et explorer : nombre d'images par classe, par sujet, exemples visuels, déséquilibre de classes. *(Notebook `01_exploration`.)*
2. **Écrire `preprocessing.py`** :
   - redimensionnement de la frame (par exemple largeur 640 px) ;
   - débruitage `cv2.GaussianBlur` (essayer aussi `cv2.bilateralFilter`) ;
   - conversion BGR vers Lab, CLAHE sur le canal L (`cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))`), retour en BGR ;
   - **comparer visuellement avant/après** sur une image sombre et une image en contre-jour (figure pour le rapport).
3. **Écrire `landmarks.py`** : initialiser le **MediaPipe Face Landmarker** en mode vidéo (`num_faces=1`) et renvoyer les 478 points en coordonnées pixels, ou « visage perdu » proprement. Les points de l'iris (468 à 477) sont disponibles pour une extension. Indices couramment utilisés (à vérifier en les dessinant sur l'image) :

```python
# Indices MediaPipe Face Mesh (ordre p1, p2, p3, p4, p5, p6)
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
# Bouche : coins 78 et 308, lèvres internes 13 (haut) et 14 (bas)
MOUTH = {"left": 78, "right": 308, "top": 13, "bottom": 14}
```

4. **Écrire `features.py`** :

```python
import numpy as np

def eye_aspect_ratio(pts):
    """pts : tableau (6, 2) dans l'ordre p1..p6."""
    p1, p2, p3, p4, p5, p6 = pts
    vertical = np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)
    horizontal = 2.0 * np.linalg.norm(p1 - p4)
    return vertical / horizontal

def mouth_aspect_ratio(top, bottom, left, right):
    return np.linalg.norm(top - bottom) / np.linalg.norm(left - right)
```

5. **Écrire des tests unitaires** (`tests/test_features.py`) avec des points synthétiques dont l'EAR est connu.
6. **Premier affichage** : dessiner les contours des yeux, afficher l'EAR et le MAR en direct, et mesurer les FPS.
7. **Premier fichier de seuils** : lancer le script, enregistrer des EAR yeux ouverts et yeux fermés, tracer les histogrammes (notebook `02_ear_threshold`), choisir un seuil initial.

**Critère de sortie du jalon 1 :** la démo EAR/MAR tourne en direct à 15 FPS ou plus, les données sont explorées, la comparaison de prétraitement est documentée.

---

### Semaines 3-4 : Jalon 2, CNN, classifieur, évaluation et somnolence temporelle

**Objectif : deux détecteurs d'œil fermé (EAR et CNN) comparés sur le même jeu de test, et une alerte de somnolence complète en direct (phase 1 terminée).**

1. **Préparer le jeu du CNN** (`train_cnn.py`) :
   - lire les images d'yeux MRL, niveaux de gris, redimensionnement 24×24 ou 32×32 ;
   - **split par sujet** (par exemple 70/15/15) ;
   - normalisation `/255`, éventuelle égalisation des classes.
2. **Définir le CNN** (`cnn_model.py`) : 3 blocs convolutifs, Dropout, Dense sigmoïde. Compter les paramètres (`model.summary()`) et viser un modèle léger.
3. **Entraîner** : `Adam`, early stopping sur la validation, sauvegarde du meilleur modèle. Tracer les courbes **loss/accuracy** (train et validation) pour le rapport.
4. **Lutter contre le surapprentissage** : augmentation de données, dropout, comparer avec et sans, et noter les résultats.
5. **Évaluer** (`evaluate.py`) sur le jeu de test jamais vu : accuracy, précision, rappel, F1, matrice de confusion, courbe ROC et AUC.
6. **Évaluer l'EAR sur le même jeu** : calculer l'EAR sur les images de test (landmarks), puis balayer le seuil et choisir celui qui maximise le F1 **sur la validation** (jamais sur le test).
7. **Tableau comparatif** : EAR contre CNN (accuracy, rappel, F1, temps d'inférence par image, FPS).
8. **Analyse des échecs** : sauvegarder des exemples d'erreurs (faux positifs et faux négatifs) et chercher les causes (lunettes, reflets, yeux plissés, regard vers le bas).
9. **Intégrer le CNN dans la démo** : recadrer chaque œil selon les landmarks, prédire, option `--mode cnn`.
10. **Machine à états de somnolence v1** (`state_machine.py`) : état `ouvert`/`fermé` par frame avec **hystérésis** et lissage (3 à 5 frames), chronomètre de fermeture continue, **alerte si supérieure à 2 s** ; un clignement normal ne déclenche jamais l'alerte. Tests unitaires sur des séquences synthétiques (`tests/test_state_machine.py`).
11. **Indicateurs complémentaires** : fréquence et durée des clignements, bâillements (MAR supérieur au seuil pendant plus de 1,5 s, compteur par minute). Fixer le seuil MAR sur YawDD ou sur vos vidéos.
12. **Alarme et interface v1** (`alarm.py`, `ui.py`) : son non bloquant, état affiché (normal / somnolence suspectée), boîte verte/rouge, EAR, MAR, FPS.

**Critère de sortie du jalon 2 :** modèle entraîné et sauvegardé, métriques du CNN sur MRL, matrices de confusion, courbes d'apprentissage, alerte de somnolence à 2 s et parcours live guidé. Les vidéos maison annotées sont facultatives.

---

### Semaines 5-6 : Jalon 3, distraction, fusion temporelle, évaluation globale

**Objectif : un système complet qui distingue somnolence et distraction, une démo fiable et un rapport.**

1. **Pose de la tête** (`features.py`) : `solvePnP` sur six points, angles yaw/pitch/roll, lissage, convention de signe documentée. Vérifier les angles en bougeant la tête face à la caméra (et, si possible, contre la matrice de transformation du Face Landmarker). Tracer yaw et pitch dans le temps sur vos vidéos pour **choisir les seuils**.
2. **Distraction** (`state_machine.py`) : |yaw| au-dessus du seuil pendant plus de 2 s, ou pitch vers le bas pendant plus de 2 s. Un regard bref (rétroviseur) ne déclenche rien. Ne pas évaluer l'EAR quand |yaw| est grand.
3. **Fusion temporelle** : combiner les indicateurs de somnolence et de distraction en trois états avec les priorités de la section 4.8 (somnolence prioritaire, tête baissée yeux fermés = somnolence), gérer le cas « visage perdu ». Extensions : hochements de tête, PERCLOS sur 60 s.
4. **Calibration** (extension recommandée) : pendant les 10 premières secondes, demander de regarder la route yeux ouverts, calculer l'EAR moyen, définir le seuil à environ 75 % de cette valeur.
5. **Alarme et interface** (`alarm.py`, `ui.py`), version complète :
   - boîte autour du visage : **verte** (normal), **rouge** (somnolence suspectée), **orange** (distraction suspectée) ;
   - contours des yeux et de la bouche ;
   - valeurs EAR, MAR, yaw, pitch, PERCLOS, durée de fermeture, FPS ;
   - bandeau clignotant « ⚠ SOMNOLENCE SUSPECTÉE » ou « ⚠ DISTRACTION SUSPECTÉE », avec un son distinct ;
   - mention « Prototype d'aide à la prévention » ;
   - touches : `q` quitter, `m` changer de mode (EAR/CNN), `c` recalibrer.
6. **Vérification live** : exécuter le parcours guidé en modes EAR et CNN, relever les résultats par exercice et les FPS. Si une évaluation quantitative est exigée, les vidéos annotées permettent ensuite de calculer rappel, précision, F1 événementiel, fausses alarmes/minute et délai avec `evaluate_events.py`.
7. **Étude de robustesse** : mesurer les performances avec lunettes, en faible luminosité, avec des **mouvements de tête**, avec et sans CLAHE (montre l'intérêt du prétraitement), avec flou artificiel.
8. **Option téléphone** : CNN de comportement sur State Farm (split par conducteur), à intégrer seulement si les résultats sont convaincants.
9. **Finalisation du code** : PEP8 (`flake8` ou `black`), docstrings, `README` testé sur une machine propre, `requirements.txt` figé.
10. **Rapport** (6 à 10 pages) et **diapositives** (voir section 11), avec une section sur les limites du système.
11. **Répétitions** de la soutenance chronométrées (20 min), avec une vidéo de secours de la démo.

---

## 9. Protocole d'évaluation

| Niveau | Jeu de test | Métriques |
|---|---|---|
| Classifieur d'œil (EAR et CNN) | MRL, split par sujet | Accuracy, précision, rappel, F1, matrice de confusion, ROC/AUC |
| Bâillements | YawDD ou vidéos maison | Rappel, fausses détections par minute |
| Somnolence (système) | Vidéos maison annotées, NTHU-DDD si accessible | Rappel, F1 événementiel, fausses alertes par minute, délai de détection |
| Distraction (système) | Vidéos maison annotées | Rappel, F1 événementiel, fausses alertes par minute, délai de détection |
| Performance | Machine de démo | FPS moyen, latence par frame, répartition du temps par étape |
| Robustesse | Éclairage, lunettes, mouvements de tête, flou | Variation du F1 et du rappel, avec et sans CLAHE |

**Définitions à fixer et à écrire dans le rapport (niveau événement) :**

- un événement annoté est **détecté** si une alerte du bon type démarre entre son début et sa fin plus une marge (par exemple 1 s) ;
- une alerte hors de tout événement est une **fausse alerte** ; on la rapporte **par minute de vidéo** ;
- le **délai de détection** est le temps entre le début de l'événement annoté et le début de l'alerte (il ne peut pas être inférieur à la durée minimale de 2 s) ;
- le rappel, la précision et le F1 se calculent à partir de ces comptes.

La [méthodologie de fusion temporelle](docs/methodologie_fusion.md) détaille les
règles implémentées et distingue les paramètres initiaux des validations vidéo
encore à réaliser. Voir aussi les [définitions de l'évaluation événementielle](docs/definitions_evaluation.md)
et la [méthodologie du CNN](docs/methodologie_cnn.md).

**Pour la sécurité, le rappel est plus important que la précision** : une somnolence manquée est plus grave qu'une fausse alarme. Mais un taux de fausses alertes élevé pousse le conducteur à désactiver le système. Discutez ce compromis dans le rapport.

**Résultats à présenter (figures du rapport) :**

1. Comparaison avant/après CLAHE
2. Histogrammes d'EAR (ouvert contre fermé) avec le seuil choisi
3. Courbes loss/accuracy du CNN
4. Matrices de confusion EAR et CNN
5. Courbes ROC superposées
6. Yaw et pitch dans le temps avec les seuils de distraction
7. Tableau des métriques événementielles par scénario maison
8. Exemples d'échecs commentés

---

## 10. Répartition des rôles

Équipe de **3 membres**. Chaque module a un responsable clair ; les points d'interface (format des landmarks, fonctions `eye_aspect_ratio` et `head_pose`, fonction de prédiction du CNN, états du conducteur, clés de `config.yaml`, format des CSV d'annotation) sont fixés dès la semaine 1.

| Membre | Rôle | Responsabilités dans ce projet |
|---|---|---|
| **A** | Vision classique : prétraitement, landmarks, géométrie | `preprocessing.py` (débruitage, CLAHE), `landmarks.py`, `features.py` (EAR, MAR, clignements, **pose de la tête**), tests unitaires, choix des seuils EAR, MAR et yaw/pitch, calibration, évaluation de l'EAR comme classifieur, étude de robustesse (lunettes, lumière, mouvements de tête, avec/sans CLAHE) |
| **B** | Données et deep learning | Téléchargement et exploration des données (MRL, YawDD, NTHU-DDD, State Farm), split par sujet, `cnn_model.py`, `train_cnn.py`, `evaluate.py` (métriques, matrices de confusion, ROC), recadrage des yeux et prédiction du CNN, comparaison EAR/CNN (classifieur puis système complet), option CNN téléphone |
| **C** | Système, temps réel et rapport | Dépôt et organisation, `state_machine.py` (hystérésis, alerte 2 s, **fusion temporelle et états**, bâillement, distraction, PERCLOS), `alarm.py`, `ui.py`, `main.py`, `configs/config.yaml`, `evaluate_events.py`, parcours live guidé et FPS, assemblage du rapport et des diapositives |

*Tâches partagées : tous exécutent le parcours webcam guidé ; le tournage et l'annotation sont facultatifs. Chacun rédige la partie du rapport correspondant à son bloc et prépare ses diapositives (environ 4 min de parole chacun).*

Chacun doit pouvoir expliquer **tout** le pipeline, car chaque étudiant est interrogé individuellement. Tenez le tableau des contributions à jour dans le rapport au fil des semaines.

---

## 11. Livrables

1. **Rapport technique PDF (6 à 10 pages)**
   - Introduction : contexte, choix du sujet, objectifs
   - Méthodologie : schéma du pipeline, justification mathématique (EAR, MAR, pose de la tête, PERCLOS, CLAHE, CNN), fusion temporelle et définition des états
   - Expérimentations : courbes, matrices de confusion, métriques, FPS, analyse des échecs
   - Conclusion, **limites du système** (prototype, pas un dispositif certifié ; caméra infrarouge, vibrations, embarqué) et **tableau des contributions individuelles**
2. **Code source** : scripts propres ou notebooks exécutés, `requirements.txt`, `README.md` avec lancement en une commande
3. **Support de soutenance PDF**

### Soutenance (20 min)

| Phase | Durée | Contenu suggéré |
|---|---|---|
| Exposé | 12 min | Contexte (1), pipeline et fusion temporelle (2), prétraitement (1), EAR/MAR et pose de la tête (3), CNN (2), résultats et comparaison (2), conclusion et limites (1) : chaque membre parle environ 4 min |
| Démo live | 5 min | Conduite normale, clignement, yeux fermés (alarme somnolence), bâillement, tête baissée, tête tournée ou regard vers le bas (alerte distraction), coup d'œil bref sans alerte, bascule EAR/CNN |
| Questions | 3 min | Chaque membre peut être interrogé |

---

## 12. Correspondance avec le barème

| Critère | Pts | Ce qui y répond dans le projet |
|---|---|---|
| Démarche et prétraitement | 4 | Lab + CLAHE, débruitage, recadrage des yeux (ROI), étude avec/sans CLAHE, démarche en deux phases (somnolence puis distraction) |
| Algorithmes et performance | 6 | EAR/MAR/pose (géométrie), CNN, fusion temporelle, comparaison chiffrée (F1, rappel, fausses alertes, délai), ROC, analyse des échecs |
| Interface et démo live | 4 | Overlay temps réel, états verts/rouges/orange, jauges, alarme, bascule EAR/CNN |
| Qualité du code | 3 | Modules séparés, PEP8, tests unitaires, `requirements.txt`, lancement en une commande |
| Soutenance et équipe | 3 | Temps de parole équilibré, 20 min respectées, tableau des contributions |

---

## 13. Pièges à éviter

1. **Fuite de données** : un même sujet dans train et test. Découpez par sujet.
2. **Seuil choisi sur le test** : choisissez-le sur la validation uniquement.
3. **Alerte instable** : sans lissage ni hystérésis, l'alerte clignote. Un clignement normal dure 0,1 à 0,4 s, il ne doit jamais déclencher l'alarme.
4. **Démo uniquement sur vous-mêmes** : testez avec d'autres personnes, avec et sans lunettes.
5. **Webcam de la salle de soutenance** : lumière et angle différents. Prévoyez la calibration et testez sur place si possible.
6. **Alarme bloquante** : si le son est joué dans la boucle principale, la vidéo gèle.
7. **Dépendances** : testez l'installation sur une machine propre avant le rendu.
8. **Dérive de périmètre** : le socle (EAR + CNN + machine à états + interface) d'abord, les extensions ensuite.
9. **Vidéo de secours** : enregistrez une démo qui fonctionne en cas de problème matériel.
10. **Regard normal pris pour de la distraction** : regarder les rétroviseurs est normal. Sans durée minimale, le système sonne en permanence.
11. **EAR non fiable quand la tête est tournée** : ne concluez pas « yeux fermés » avec un |yaw| élevé, et testez l'EAR avec des mouvements de tête.
12. **Confondre somnolence et distraction** : une tête baissée yeux fermés n'est pas une distraction. Écrivez les règles de priorité.
13. **Sur-promettre** : présentez le système comme un prototype d'aide à la prévention, jamais comme un dispositif de sécurité.
14. **Dépendre d'un jeu inaccessible** : NTHU-DDD ou YawDD peuvent tarder ou être bloqués. Le socle doit tenir avec MRL et vos vidéos.

---

## 14. Références

- Soukupová, T. et Čech, J., *Real-Time Eye Blink Detection using Facial Landmarks* (2016) : article d'origine de l'EAR
- Dinges, D. et Grace, R., *PERCLOS: A Valid Psychophysiological Measure of Alertness* (1998)
- Documentation MediaPipe Face Landmarker : [ai.google.dev](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker)
- Documentation OpenCV : `cv2.createCLAHE`, `cv2.solvePnP`
- MRL Eye Dataset (Media Research Lab, Université de technologie de Brno)
- YawDD : Yawning Detection Dataset
- NTHU Driver Drowsiness Detection Dataset : [page du jeu](https://cv.cs.nthu.edu.tw/php/callforpaper/datasets/DDD/)
- State Farm Distracted Driver Detection (Kaggle) : [concours](https://www.kaggle.com/c/state-farm-distracted-driver-detection)
- OpenCV : [opencv.org](https://opencv.org/)
- Règlement (UE) 2019/2144 sur la sécurité générale des véhicules

---

## Équipe

| Nom | Rôle | GitHub |
|---|---|---|
|BABIO Hishaam | A | Worsland|
|Lina THMOUNI | B | |
|ACHRAF CHLIOUI | C | |

## Licence

Projet académique. Les jeux de données conservent leurs licences d'origine.