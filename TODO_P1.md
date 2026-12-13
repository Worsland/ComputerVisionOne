# ✅ TODO P1 : vision classique et moteur temporel

**Nom : Lina THMOUNI** · Voir `README_P1.md` pour le détail, le contrat d'interface et les règles Git.

**Priorité :** 🔴 indispensable · 🟡 important · 🟢 bonus · **🔀 = point de fusion** avec l'autre personne (voir le README, section 6).
Cochez au fur et à mesure (`- [x]`).

> ⚠️ Prototype d'aide à la prévention : ne remplace pas un dispositif de sécurité automobile certifié.

**Vos fichiers :** `contract.py`, `configs/config.yaml`, `preprocessing.py`, `landmarks.py`, `features.py`, `state_machine.py`, `pipeline.py`, `main.py`, `scripts/download_models.py`, tests, notebook `02`.
**Pas les fichiers de P2** (CNN, evaluate, ui, alarm).

---

## 🚀 Avant la semaine 1

- [x] 🔴 Créer le dépôt GitHub (ou s'accorder sur qui le fait), inviter P2
- [x] 🔴 Structure de dossiers (`src/`, `data/`, `models/`, `notebooks/`, `tests/`, `reports/`, `scripts/`, `tools/`) et `.gitignore`
- [x] 🔴 Python 3.10+, venv, dépendances, webcam OpenCV vérifiée
- [x] 🔴 Lire avec P2 la section 3 du README (contrat) et la valider ensemble
- [x] 🟡 Noter la date de la soutenance dès qu'elle est communiquée

---

## 📅 Semaine 1 : vers 🔀 M0 (contrat figé)

- [x] 🔴 **Dans les 48 h** : `src/contract.py` (`DriverState`, `FrameResult`) poussé sur `main`
- [x] 🔴 **Dans les 48 h** : `configs/config.yaml` avec toutes les clés du README (section 3.5), `Pipeline` minimal (même factice) poussé
- [x] 🔴 `preprocessing.py` : redimensionnement conservant le ratio + débruitage gaussien/bilatéral (ou désactivé)
- [x] 🔴 `preprocessing.py` : CLAHE sur le canal L (Lab), avec option de désactivation
- [ ] 🔴 Figure **avant/après CLAHE** (image sombre + contre-jour)
- [ ] 🟡 Comparer gaussien, bilatéral et Non-Local Means sur une image bruitée
- [x] 🔴 `scripts/download_models.py` : télécharge `face_landmarker.task` dans `models/`
- [x] 🔴 `landmarks.py` : Face Landmarker en mode vidéo, points (478, 2) en pixels
- [x] 🔴 Vérifier les indices des yeux et de la bouche en les dessinant sur une vraie image (contours affichés par l'interface en webcam)
- [x] 🔴 Gérer « aucun visage » : `None`, pas de crash (testé sur frame synthétique)
- [x] 🔴 `features.py` : `eye_aspect_ratio`, `mouth_aspect_ratio` (formes et coordonnées invalides rejetées)
- [x] 🔴 `tests/test_features.py` : valeurs synthétiques connues, invariance à l'échelle et entrées invalides
- [x] 🔴 `main.py` : `--source`, `--mode`, `--no-clahe`, boucle, affichage via `ui.draw`
- [x] 🔀 **M0** : tests automatiques passés (96 tests), démarrage webcam vérifié, 50 à 75 FPS

---

## 📅 Semaine 2 : vers 🔀 M1 (démo EAR/MAR en direct)

- [x] 🔴 `Pipeline.process` réel : prétraitement, landmarks, EAR, MAR, remplit `FrameResult`
- [ ] 🔴 Notebook `02_ear_threshold` : EAR yeux ouverts / fermés (webcam), histogrammes
- [x] 🔴 Seuil EAR initial dans `config.yaml` (à calibrer sur vidéo)
- [x] 🔴 Mesurer et afficher la fréquence des clignements sur 60 s et leur durée moyenne ; seuils initiaux 0,1–0,4 s à valider sur vidéo
- [x] 🔴 `state_machine.py` : lissage, hystérésis et chronométrage sur le temps réel
- [x] 🔴 Alerte somnolence si fermeture continue supérieure à 2 s (tests synthétiques)
- [x] 🔴 `tests/test_state_machine.py` : durées, distraction, priorité et visage perdu (tests synthétiques)
- [x] 🔴 Intégrer `ui.draw` de P2 dans la boucle principale
- [x] 🔀 **M1** : démo à 15 FPS ou plus (50 à 75 mesurés), alerte à 2 s avec son
- [ ] 🔴 Tout poussé, le README démarre sur une autre machine

---

## 📅 Semaines 3-4 : vers 🔀 M2 (somnolence complète)

- [x] 🔴 Bâillement : détection après 1,5 s et compteur glissant par minute implémentés
- [ ] 🔴 Vérifier le seuil MAR pendant les essais live (YawDD reste facultatif)
- [x] 🔴 `Pipeline` en modes `ear`, `cnn` et `both`
- [x] 🔴 `degrade(frame, kind, level)` : assombrir, flouter, bruiter (intensité 0 à 1, bruit reproductible avec un générateur fourni)
- [ ] 🟢 **Analyse des échecs EAR sur vidéos** : facultative ; si des vidéos annotées sont disponibles, relever quelques faux positifs/négatifs et leurs causes
- [ ] 🔴 Ajuster `ear_threshold` avec le résultat de la validation faite par P2
- [x] 🔴 Refaire un parcours webcam guidé complet en mode EAR (refait, fonctionne)
- [ ] 🟡 Répéter avec des lunettes, en faible lumière ou avec un volontaire si ces essais sont réalisables
- [x] 🔴 Premier jet de `head_pose` (`solvePnP`) ; testé sur poses synthétiques et confirmé sur mouvements réels
- [ ] 🟡 Rédiger la méthodologie de votre bloc (prétraitement, EAR, MAR)
- [x] 🔀 **M2** : `--mode cnn` fonctionne et le parcours live guidé est testé dans les deux modes

---

## 📅 Semaines 5-6 : vers 🔀 M3 puis 🔀 M4

### Distraction et fusion
- [x] 🔴 `head_pose` (`solvePnP`) et convention de signe documentée ; validation réelle faite
- [x] 🔴 Vérifier les angles en bougeant réellement la tête pendant le parcours guidé (pitch corrigé : yaw ≈ 0,5° et pitch ≈ -4° en visage frontal)
- [ ] 🔴 Ajuster yaw/pitch à partir des essais live (points de départ : |yaw| 30°, pitch -20°) ; le tracé sur vidéo est facultatif
- [x] 🔴 État distraction : |yaw| ou pitch bas maintenu plus de 2 s (test synthétique)
- [x] 🔴 Un coup d'œil bref (rétroviseur, moins de 1 s) ne déclenche rien (test synthétique)
- [x] 🔴 EAR non évalué quand |yaw| dépasse `ear_valid_yaw_deg`
- [x] 🔴 Fusion des états : priorité à la somnolence et gestion de `VISAGE_PERDU` après 2 s
- [x] 🟡 PERCLOS pondéré par le temps sur 60 s
- [ ] 🟡 Calibration de 10 s au démarrage (seuil ≈ 75 % de l'EAR moyen), touche `c` (pas encore implémentée)
- [ ] 🟡 Hochements de tête (chute répétée du pitch)
- [ ] 🟢 Direction du regard par l'iris
- [x] 🔀 **M3** : les exercices de tête tournée et regard vers le bas du parcours guidé déclenchent les états attendus

### Qualité et gel
- [x] 🔴 `black` / `flake8` sur vos fichiers, docstrings sur chaque fonction publique
- [x] 🔴 `pip freeze > requirements.txt`
- [ ] 🔴 **Test d'installation sur une machine propre** (clone neuf, `python main.py --source 0`)
- [ ] 🔀 **M4** : gel du code, plus de nouvelle fonctionnalité

### Rapport (vous assemblez)
- [ ] 🔴 Introduction, objectifs, avertissement prototype, schéma du pipeline
- [ ] 🔴 Méthodologie : prétraitement + figure CLAHE, EAR, MAR, clignements, pose de la tête, PERCLOS (justification mathématique et validation réelle)
- [ ] 🔴 Fusion temporelle : états, priorités, choix des seuils
- [ ] 🔴 Analyse des échecs EAR et analyse de robustesse (chiffres fournis par P2)
- [ ] 🔴 Intégrer la partie de P2 (données, CNN, évaluation)
- [ ] 🔴 Conclusion, **limites** (prototype, 2 sujets seulement, pas certifié), **tableau des contributions**
- [ ] 🔴 6 à 10 pages, export PDF, relecture croisée avec P2

### Soutenance
- [ ] 🔴 Vos diapositives : contexte (1), pipeline et fusion (2), prétraitement (1), EAR/MAR/pose (2) = **6 min**
- [ ] 🔴 Maîtriser aussi le CNN et l'évaluation (questions individuelles)
- [ ] 🔴 Deux répétitions chronométrées avec P2 (20 min)
- [ ] 🔴 Démo : vous pilotez, P2 joue le conducteur
- [ ] 🟡 Tester sur l'ordinateur de présentation

---

## ❓ Questions du jury que vous devez savoir traiter

1. Comment avez-vous choisi le seuil de l'EAR ? Sur quel jeu ?
2. Comment distinguez-vous un clignement d'une fermeture prolongée ?
3. À quoi sert le CLAHE sur le canal L plutôt que sur RGB ?
4. Comment calcule-t-on la pose de la tête ? Que deviennent l'EAR et le système quand la tête est tournée ?
5. Pourquoi un coup d'œil au rétroviseur ne déclenche-t-il pas d'alerte ?
6. Comment distinguez-vous distraction et somnolence ? Qui a priorité ?
7. Qu'est-ce que le PERCLOS ?
8. Limites pour un vrai véhicule ? Pourquoi le système n'est-il pas certifié ?

---

## 🧭 Si vous prenez du retard (à 2, soyez réalistes)

Ordre de sacrifice, commun aux deux :

1. 🟢 Tout ce qui est bonus : Streamlit, journal CSV, transfert d'apprentissage, CNN téléphone (State Farm), regard par l'iris.
2. 🟡 Calibration, PERCLOS, hochements de tête, comparaison de filtres de prétraitement.
3. 🟡 Évaluation sur NTHU-DDD (si l'accès est compliqué).
4. **Ne jamais sacrifier :** EAR + CNN entraîné + comparaison chiffrée + machine à états à 2 s + distraction par pose de la tête (version simple yaw/pitch) + trois états + interface + rapport.

Si l'un des deux est bloqué, **prévenez l'autre tout de suite** : c'est lui qui peut absorber une tâche (voir la section « Si un troisième membre revient » pour les tâches les plus faciles à transférer).

**Goulot propre à P1 :** P2 attend `contract.py` (48 h) et un `Pipeline` qui renvoie quelque chose (M0), puis `landmarks` + `head_pose`. Livrez une version brute tôt plutôt qu'une version parfaite tard.