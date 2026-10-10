# 😴 Détection de somnolence et de distraction du conducteur

**Module INFO-CV401 : Vision par Ordinateur & Deep Learning**
Projet de fin de module, équipe de 3 à 4 étudiants, Cycle Ingénieur Informatique (M1)

> Un système de vision par webcam qui surveille le visage d'un conducteur en temps réel, détecte les signes de fatigue (yeux fermés, bâillements, tête qui tombe ou regard détourné) et déclenche une alerte sonore et visuelle.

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

La somnolence au volant est l'une des causes majeures d'accidents graves sur autoroute. Les constructeurs équipent leurs véhicules de systèmes de surveillance du conducteur, et ils sont obligatoires sur les véhicules neufs vendus dans l'UE depuis juillet 2024.

**Notre mission :** concevoir un prototype de système de surveillance directe du conducteur (par caméra), l'évaluer rigoureusement, et comparer deux approches :

| Approche | Principe |
|---|---|
| **Classique / géométrique** | Landmarks du visage, puis calcul de ratios géométriques (EAR, MAR), angles de la tête, seuils |
| **Deep learning** | CNN léger qui classe directement l'image de l'œil en *ouvert* ou *fermé* |

**Objectifs mesurables :**

- Détecter les yeux fermés avec un **rappel supérieur à 90 %** sur le jeu de test.
- Déclencher l'alerte quand les yeux restent fermés **plus de 2 secondes**.
- Fonctionner en temps réel, **au moins 15 FPS sur CPU**.
- Comparer EAR contre CNN avec des métriques chiffrées (accuracy, précision, rappel, F1, matrice de confusion, courbe ROC).
- Analyser la robustesse : lunettes, faible luminosité, angle de la tête.

---

## 2. Fonctionnalités

**Socle obligatoire (à terminer en priorité)**

- [ ] Lecture de la webcam ou d'un fichier vidéo
- [ ] Prétraitement : débruitage, CLAHE, normalisation de l'éclairage
- [ ] Détection du visage et de 468 landmarks (MediaPipe Face Mesh)
- [ ] Calcul de l'**EAR** (yeux) et du **MAR** (bouche)
- [ ] CNN œil ouvert/fermé entraîné par l'équipe
- [ ] Machine à états temporelle : alerte si yeux fermés plus de 2 s
- [ ] Interface OpenCV : boîtes vertes/rouges, jauges, compteurs, alarme sonore
- [ ] Évaluation chiffrée : EAR contre CNN

**Extensions (si le temps le permet, par ordre de valeur)**

- [ ] Score **PERCLOS** sur fenêtre glissante de 60 s
- [ ] Détection de **bâillements** et comptage par minute
- [ ] **Pose de la tête** (yaw/pitch/roll) pour détecter la distraction
- [ ] **Calibration automatique** de 10 secondes au démarrage (seuil personnalisé)
- [ ] Étude de robustesse (lunettes, faible luminosité, flou)
- [ ] Interface Streamlit avec journal des événements et graphiques

---

## 3. Architecture du pipeline

```
 Webcam / Vidéo
      │
      ▼
┌──────────────────┐
│ 1. Prétraitement │  redimensionnement, débruitage gaussien,
│                  │  CLAHE sur canal L (Lab)
└────────┬─────────┘
         ▼
┌──────────────────┐
│ 2. Détection     │  MediaPipe Face Mesh : visage + 468 landmarks
│    du visage     │  (repli : Haar cascade si échec)
└────────┬─────────┘
         ▼
┌─────────────────────────────────────────────┐
│ 3. Extraction de caractéristiques           │
│  ├─ EAR (œil gauche et droit) ──────────┐   │
│  ├─ MAR (bouche)                        │   │
│  ├─ Pose de la tête (solvePnP)          │   │
│  └─ Recadrage des yeux ──► CNN ─────────┤   │
└─────────────────────────────────────────┼───┘
                                          ▼
                              ┌────────────────────┐
                              │ 4. Machine à états │  fenêtre glissante,
                              │    temporelle      │  PERCLOS, durées, seuils
                              └─────────┬──────────┘
                                        ▼
                              ┌────────────────────┐
                              │ 5. Alerte + UI     │  overlay, son, journal
                              └────────────────────┘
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

On associe six points 2D du visage (bout du nez, menton, coins des yeux, coins de la bouche) à un modèle 3D générique, puis `cv2.solvePnP` donne la rotation de la tête. On en déduit les angles yaw (gauche/droite), pitch (haut/bas) et roll. Un pitch qui chute ou un yaw élevé maintenu indiquent une tête qui tombe ou un regard détourné.

### 4.5 CLAHE

Égalisation adaptative d'histogramme limitée en contraste, appliquée **sur le canal L de l'espace Lab** pour ne pas déformer les couleurs. Elle compense le contre-jour et la faible luminosité.

### 4.6 CNN œil ouvert/fermé

- Entrée : image d'œil en niveaux de gris, 24×24 ou 32×32, normalisée entre 0 et 1.
- Architecture indicative : 3 blocs `Conv2D + ReLU + MaxPooling`, `Dropout(0.3 à 0.5)`, `Dense(64)`, `Dense(1, sigmoid)`.
- Perte : `binary_crossentropy`. Augmentation : rotations légères, variations de luminosité, flou léger.

---

## 5. Données

| Jeu de données | Usage | Remarque |
|---|---|---|
| **MRL Eye Dataset** | Entraînement/test du CNN œil ouvert/fermé | Plus de 80 000 images d'yeux, plusieurs sujets, avec ou sans lunettes, plusieurs conditions d'éclairage |
| **YawDD** | Évaluation des bâillements | Vidéos de conducteurs, avec accès sur demande ou via Kaggle selon la version |
| **Vos propres vidéos** | Évaluation finale du système complet | **Indispensable** : l'équipe se filme dans des scénarios annotés |

> ⚠️ Vérifiez l'accès et les licences de chaque jeu de données, et téléchargez-les dès la semaine 1.

**Règle d'or : découpez train/validation/test PAR SUJET** (une personne ne doit apparaître que dans un seul sous-ensemble). Sinon le CNN mémorise les visages et votre accuracy est artificiellement gonflée. Le nom des fichiers MRL contient l'identifiant du sujet.

### Jeu de test maison (scénarios à filmer)

Chaque membre se filme environ 1 minute dans les situations suivantes :

| # | Scénario | Résultat attendu |
|---|---|---|
| 1 | Conduite normale, regard devant | Aucune alerte |
| 2 | Clignements naturels | Aucune alerte |
| 3 | Yeux fermés 3 secondes | Alerte somnolence |
| 4 | Bâillement | Détection de bâillement |
| 5 | Tête qui tombe vers l'avant | Alerte distraction |
| 6 | Regard tourné sur le côté plus de 2 s | Alerte distraction |
| 7 | Avec lunettes | Comportement identique à 1, 2, 3 |
| 8 | Lumière faible | Comportement identique à 1, 2, 3 |

Annotez à la main les instants de début et de fin de chaque événement (fichier CSV). Cela fournit la vérité terrain pour mesurer les alertes manquées et les fausses alarmes.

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
│   └── eye_cnn.keras        # modèle entraîné
├── notebooks/
│   ├── 01_exploration.ipynb
│   ├── 02_ear_threshold.ipynb
│   └── 03_cnn_training.ipynb
├── src/
│   ├── preprocessing.py     # débruitage, CLAHE, normalisation
│   ├── landmarks.py         # MediaPipe, indices des yeux/bouche
│   ├── features.py          # EAR, MAR, pose de la tête
│   ├── cnn_model.py         # architecture Keras
│   ├── train_cnn.py         # entraînement
│   ├── state_machine.py     # logique temporelle, PERCLOS, alertes
│   ├── alarm.py             # son
│   ├── ui.py                # overlay OpenCV
│   └── evaluate.py          # métriques, matrices de confusion
├── tests/
│   └── test_features.py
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

> Fixez les versions exactes avec `pip freeze` une fois que tout fonctionne, pour garantir la reproductibilité. MediaPipe évolue vite : si l'API `solutions.face_mesh` n'est pas disponible dans votre version, utilisez l'API `FaceLandmarker` (Tasks).

### Lancer la démonstration (1 ligne)

```bash
python main.py --source 0                 # webcam
python main.py --source video_test.mp4    # fichier vidéo
python main.py --source 0 --mode cnn      # utiliser le CNN au lieu de l'EAR
```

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

1. **Télécharger les données** (MRL Eye Dataset, éventuellement YawDD) et explorer : nombre d'images par classe, par sujet, exemples visuels, déséquilibre de classes. *(Notebook `01_exploration`.)*
2. **Écrire `preprocessing.py`** :
   - redimensionnement de la frame (par exemple largeur 640 px) ;
   - débruitage `cv2.GaussianBlur` (essayer aussi `cv2.bilateralFilter`) ;
   - conversion BGR vers Lab, CLAHE sur le canal L (`cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))`), retour en BGR ;
   - **comparer visuellement avant/après** sur une image sombre et une image en contre-jour (figure pour le rapport).
3. **Écrire `landmarks.py`** : initialiser MediaPipe Face Mesh (`refine_landmarks=True`) et renvoyer les coordonnées en pixels. Indices couramment utilisés :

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

### Semaines 3-4 : Jalon 2, CNN, classifieur et évaluation

**Objectif : deux détecteurs d'œil fermé (EAR et CNN) comparés sur le même jeu de test.**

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

**Critère de sortie du jalon 2 :** modèle entraîné et sauvegardé, tableau comparatif chiffré, matrices de confusion, courbes d'apprentissage.

---

### Semaines 5-6 : Jalon 3, logique temporelle, interface, évaluation globale

**Objectif : un système complet, une démo fiable et un rapport.**

1. **Machine à états** (`state_machine.py`) :
   - `ouvert` / `fermé` par frame avec **hystérésis** et lissage (moyenne glissante sur 3 à 5 frames) pour éviter le scintillement ;
   - chronomètre de fermeture continue : **alerte si supérieure à 2 s** ;
   - PERCLOS sur fenêtre glissante de 60 s ;
   - détection de bâillement : MAR supérieur au seuil pendant plus de 1,5 s ;
   - distraction : |yaw| ou pitch hors limites pendant plus de 2 s.
2. **Calibration** (extension recommandée) : pendant les 10 premières secondes, demander de regarder la route yeux ouverts, calculer l'EAR moyen, définir le seuil à environ 75 % de cette valeur.
3. **Alarme** (`alarm.py`) : bip via `pygame.mixer`, déclenché dans un thread ou de façon non bloquante, avec un délai minimal entre deux alertes.
4. **Interface** (`ui.py`) :
   - boîte autour du visage, **verte** (conducteur vigilant) ou **rouge** (alerte active) ;
   - contours des yeux et de la bouche ;
   - valeurs EAR, MAR, PERCLOS, durée de fermeture, FPS ;
   - bandeau « ⚠ SOMNOLENCE DÉTECTÉE » clignotant ;
   - touches : `q` quitter, `m` changer de mode (EAR/CNN), `c` recalibrer.
5. **Évaluation du système complet** : rejouer les vidéos maison annotées et calculer, par scénario, les alertes détectées, les alertes manquées, les fausses alarmes par minute, le délai de détection et les FPS.
6. **Étude de robustesse** : mesurer les performances avec lunettes, en faible luminosité, avec et sans CLAHE (montre l'intérêt du prétraitement), avec flou artificiel.
7. **Finalisation du code** : PEP8 (`flake8` ou `black`), docstrings, `README` testé sur une machine propre, `requirements.txt` figé.
8. **Rapport** (6 à 10 pages) et **diapositives** (voir section 11).
9. **Répétitions** de la soutenance chronométrées (20 min), avec une vidéo de secours de la démo.

---

## 9. Protocole d'évaluation

| Niveau | Jeu de test | Métriques |
|---|---|---|
| Classifieur d'œil (EAR et CNN) | MRL, split par sujet | Accuracy, précision, rappel, F1, matrice de confusion, ROC/AUC |
| Détection d'événements (système) | Vidéos maison annotées | Rappel des alertes, fausses alarmes par minute, délai de détection |
| Performance | Machine de démo | FPS moyen, latence par frame, répartition du temps par étape |
| Robustesse | Scénarios lunettes / faible lumière / flou | Variation de F1 avec et sans CLAHE |

**Pour la sécurité, le rappel est plus important que la précision** sur la classe « yeux fermés » : une somnolence manquée est plus grave qu'une fausse alarme. Discutez ce compromis dans le rapport.

**Résultats à présenter (figures du rapport) :**

1. Comparaison avant/après CLAHE
2. Histogrammes d'EAR (ouvert contre fermé) avec le seuil choisi
3. Courbes loss/accuracy du CNN
4. Matrices de confusion EAR et CNN
5. Courbes ROC superposées
6. Tableau des performances par scénario maison
7. Exemples d'échecs commentés

---

## 10. Répartition des rôles

| Membre | Rôle (guide) | Responsabilités dans ce projet |
|---|---|---|
| **A** | Données, débruitage, espaces couleur, prétraitement | Téléchargement et exploration des données, split par sujet, `preprocessing.py`, CLAHE, étude de robustesse à l'éclairage, enregistrement et annotation des vidéos maison |
| **B** | Algorithmes de segmentation et géométrie | `landmarks.py`, `features.py` (EAR, MAR, pose de la tête), choix des seuils, PERCLOS, calibration |
| **C** | Modèle de classification | `cnn_model.py`, `train_cnn.py`, courbes d'apprentissage, métriques du classifieur, comparaison EAR/CNN |
| **D** | Interface, temps réel, métriques, rapport | `state_machine.py`, `alarm.py`, `ui.py`, `main.py`, mesure des FPS, assemblage du rapport et des diapositives |

*À 3 membres : A et B fusionnent leurs tâches de données et de caractéristiques en gardant un responsable clair par module.*

Chacun doit pouvoir expliquer **tout** le pipeline, car chaque étudiant est interrogé individuellement. Tenez le tableau des contributions à jour dans le rapport au fil des semaines.

---

## 11. Livrables

1. **Rapport technique PDF (6 à 10 pages)**
   - Introduction : contexte, choix du sujet, objectifs
   - Méthodologie : schéma du pipeline, justification mathématique (EAR, MAR, PERCLOS, CLAHE, CNN)
   - Expérimentations : courbes, matrices de confusion, métriques, FPS, analyse des échecs
   - Conclusion et **tableau des contributions individuelles**
2. **Code source** : scripts propres ou notebooks exécutés, `requirements.txt`, `README.md` avec lancement en une commande
3. **Support de soutenance PDF**

### Soutenance (20 min)

| Phase | Durée | Contenu suggéré |
|---|---|---|
| Exposé | 12 min | Contexte (1), pipeline (2), prétraitement (2), EAR/MAR (2), CNN (2), résultats et comparaison (2), conclusion (1) : chaque membre parle environ 3 min |
| Démo live | 5 min | Conduite normale, clignement, yeux fermés (alarme), bâillement, tête baissée, bascule EAR/CNN |
| Questions | 3 min | Chaque membre peut être interrogé |

---

## 12. Correspondance avec le barème

| Critère | Pts | Ce qui y répond dans le projet |
|---|---|---|
| Démarche et prétraitement | 4 | Lab + CLAHE, débruitage, recadrage des yeux (ROI), étude avec/sans CLAHE |
| Algorithmes et performance | 6 | EAR/MAR/pose (géométrie), CNN, comparaison chiffrée, ROC, analyse des échecs |
| Interface et démo live | 4 | Overlay temps réel, boîtes vertes/rouges, jauges, alarme, bascule EAR/CNN |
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

---

## 14. Références

- Soukupová, T. et Čech, J., *Real-Time Eye Blink Detection using Facial Landmarks* (2016) : article d'origine de l'EAR
- Dinges, D. et Grace, R., *PERCLOS: A Valid Psychophysiological Measure of Alertness* (1998)
- Documentation MediaPipe Face Mesh / Face Landmarker
- Documentation OpenCV : `cv2.createCLAHE`, `cv2.solvePnP`
- MRL Eye Dataset (Media Research Lab, Université de technologie de Brno)
- YawDD : Yawning Detection Dataset
- Règlement (UE) 2019/2144 sur la sécurité générale des véhicules

---

## Équipe

| Nom | Rôle | GitHub |
|---|---|---|
| | A | |
| | B | |
| | C | |
| | D | |

## Licence

Projet académique. Les jeux de données conservent leurs licences d'origine.
