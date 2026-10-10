# ✅ TODO : Détection de somnolence du conducteur

**Légende des rôles :** **A** = données et prétraitement · **B** = landmarks, EAR/MAR, pose · **C** = CNN et métriques · **D** = interface, logique temporelle, rapport · **Tous** = toute l'équipe

Cochez au fur et à mesure (`- [x]`). Priorité : 🔴 indispensable · 🟡 important · 🟢 bonus

---

## 🚀 Avant la semaine 1 : mise en place

- [ ] 🔴 **Tous** : former l'équipe (3 à 4 personnes), attribuer les rôles A/B/C/D
- [ ] 🔴 **Tous** : faire valider le sujet par l'enseignant (insister sur EAR contre CNN)
- [ ] 🔴 **D** : créer le dépôt GitHub, inviter les membres
- [ ] 🔴 **D** : créer la structure de dossiers (`src/`, `data/`, `models/`, `notebooks/`, `tests/`, `reports/`)
- [ ] 🔴 **D** : ajouter `.gitignore` (`data/`, `venv/`, `__pycache__/`)
- [ ] 🔴 **Tous** : convenir du workflow Git (branches `feat/...`, pull requests, `main` stable)
- [ ] 🔴 **Tous** : installer Python 3.10+, créer le venv, installer les dépendances
- [ ] 🔴 **Tous** : vérifier que la webcam fonctionne avec OpenCV
- [ ] 🟡 **D** : créer un tableau de suivi (GitHub Projects ou ce fichier) et fixer un point d'équipe hebdomadaire
- [ ] 🟡 **Tous** : noter la date de la soutenance dès qu'elle est communiquée

---

## 📅 Semaines 1-2 : Jalon 1 (données, prétraitement, landmarks)

### Données (A)
- [ ] 🔴 Télécharger le **MRL Eye Dataset**
- [ ] 🟡 Télécharger **YawDD** (ou repérer une alternative si l'accès est bloqué)
- [ ] 🔴 Explorer : nombre d'images par classe, par sujet, déséquilibre, exemples (notebook `01_exploration`)
- [ ] 🔴 Écrire le script de **split par sujet** (train/val/test), sans aucun sujet partagé
- [ ] 🔴 Sauvegarder les listes de fichiers de chaque split dans `data/processed/`

### Prétraitement (A)
- [ ] 🔴 `preprocessing.py` : redimensionnement + débruitage gaussien
- [ ] 🔴 `preprocessing.py` : CLAHE sur le canal L (Lab)
- [ ] 🟡 Comparer gaussien, bilatéral et Non-Local Means sur une image bruitée
- [ ] 🔴 Produire la figure **avant/après CLAHE** (image sombre + contre-jour) pour le rapport

### Landmarks et caractéristiques (B)
- [ ] 🔴 `landmarks.py` : initialiser MediaPipe Face Mesh, renvoyer les points en pixels
- [ ] 🔴 Vérifier les indices des yeux et de la bouche en les dessinant sur l'image
- [ ] 🔴 `features.py` : fonction `eye_aspect_ratio`
- [ ] 🔴 `features.py` : fonction `mouth_aspect_ratio`
- [ ] 🔴 `tests/test_features.py` : tests unitaires avec des points synthétiques
- [ ] 🟡 Gérer le cas « aucun visage détecté » (pas de crash, état « visage perdu »)

### Prototype et mesures (B + D)
- [ ] 🔴 **D** : boucle webcam + affichage des landmarks, EAR, MAR et FPS en direct
- [ ] 🔴 **B** : enregistrer des EAR yeux ouverts / fermés, tracer les histogrammes (notebook `02_ear_threshold`)
- [ ] 🔴 **B** : choisir un seuil EAR initial et le mettre dans `configs/config.yaml`

### Vidéos maison (A)
- [ ] 🔴 Écrire le script de scénarios à filmer (voir README, section 5)
- [ ] 🟡 Premier enregistrement de test par chaque membre (3 à 4 vidéos d'environ 1 min)

### ✔ Critère de sortie du jalon 1
- [ ] La démo EAR/MAR tourne en direct à 15 FPS ou plus
- [ ] Données explorées, splits par sujet prêts
- [ ] Figure de comparaison du prétraitement faite
- [ ] Tout est poussé sur GitHub, le README démarre sur une autre machine

---

## 📅 Semaines 3-4 : Jalon 2 (CNN, classifieur, évaluation)

### CNN (C)
- [ ] 🔴 Charger MRL en niveaux de gris, redimensionner (24×24 ou 32×32), normaliser
- [ ] 🔴 `cnn_model.py` : 3 blocs Conv + MaxPool, Dropout, Dense sigmoïde
- [ ] 🔴 `train_cnn.py` : entraînement avec early stopping, sauvegarde du meilleur modèle
- [ ] 🔴 Tracer les courbes **loss et accuracy** (train/validation)
- [ ] 🟡 Augmentation de données (rotation légère, luminosité, flou) et comparer avec/sans
- [ ] 🟡 Tester 2 ou 3 variantes (taille d'entrée, nombre de filtres, dropout) et consigner les résultats
- [ ] 🟢 Comparer avec un transfert d'apprentissage léger (MobileNet) si le temps le permet

### Évaluation du classifieur (C)
- [ ] 🔴 `evaluate.py` : accuracy, précision, rappel, F1 sur le jeu de **test**
- [ ] 🔴 Matrice de confusion du CNN
- [ ] 🔴 Courbe ROC et AUC du CNN
- [ ] 🔴 Mesurer le temps d'inférence par image

### EAR comme classifieur (B + C)
- [ ] 🔴 **B** : calculer l'EAR sur toutes les images de validation/test
- [ ] 🔴 **B** : balayer le seuil, choisir celui qui maximise le F1 **sur la validation uniquement**
- [ ] 🔴 **C** : appliquer ce seuil au test, matrice de confusion et ROC de l'EAR
- [ ] 🔴 **B + C** : **tableau comparatif EAR contre CNN** (accuracy, rappel, F1, ms/image)

### Analyse des échecs (A + B + C)
- [ ] 🔴 Sauvegarder 10 à 20 faux positifs et faux négatifs de chaque méthode
- [ ] 🟡 Identifier les causes (lunettes, reflets, yeux plissés, regard vers le bas, landmarks ratés)
- [ ] 🟡 Rédiger 1 paragraphe d'analyse par méthode (pour le rapport)

### Intégration (D + C)
- [ ] 🔴 **C** : fonction de recadrage des yeux à partir des landmarks
- [ ] 🔴 **D** : option `--mode ear|cnn` dans `main.py`
- [ ] 🟡 **D** : comparer les FPS en mode EAR et en mode CNN

### Poursuite du travail (A)
- [ ] 🔴 Filmer toutes les vidéos maison définitives et les **annoter** (CSV : début, fin, type d'événement)
- [ ] 🟡 Filmer aussi avec lunettes et en faible lumière

### ✔ Critère de sortie du jalon 2
- [ ] Modèle CNN sauvegardé dans `models/`
- [ ] Tableau comparatif EAR/CNN chiffré
- [ ] Matrices de confusion, ROC et courbes d'apprentissage exportées dans `reports/figures/`
- [ ] Vidéos maison annotées

---

## 📅 Semaines 5-6 : Jalon 3 (système complet, démo, rapport)

### Logique temporelle (D, avec B)
- [ ] 🔴 `state_machine.py` : lissage sur 3 à 5 frames + hystérésis
- [ ] 🔴 Chronomètre de fermeture continue, **alerte si supérieure à 2 s**
- [ ] 🔴 Vérifier qu'un clignement normal ne déclenche jamais l'alerte
- [ ] 🟡 **PERCLOS** sur fenêtre glissante de 60 s
- [ ] 🟡 Détection de **bâillement** (MAR élevé plus de 1,5 s) + compteur par minute
- [ ] 🟡 **Pose de la tête** (`solvePnP`) et alerte de distraction (yaw/pitch maintenus plus de 2 s)
- [ ] 🟡 **Calibration de 10 s** au démarrage (seuil EAR personnalisé)

### Interface et alarme (D)
- [ ] 🔴 `alarm.py` : son non bloquant avec `pygame.mixer`
- [ ] 🔴 `ui.py` : boîte **verte** (vigilant) / **rouge** (alerte), contours yeux et bouche
- [ ] 🔴 Affichage EAR, MAR, PERCLOS, durée de fermeture, FPS
- [ ] 🔴 Bandeau d'alerte clignotant
- [ ] 🔴 Touches : `q` quitter, `m` changer de mode, `c` recalibrer
- [ ] 🟢 Journal des événements (CSV horodaté)
- [ ] 🟢 Version Streamlit avec graphiques

### Évaluation du système complet (A + B + C)
- [ ] 🔴 Rejouer les vidéos annotées : alertes détectées, manquées, fausses alarmes par minute
- [ ] 🔴 Mesurer le délai de détection et les FPS moyens
- [ ] 🟡 Robustesse : lunettes, faible luminosité, **avec et sans CLAHE**, flou artificiel
- [ ] 🔴 Compiler les résultats dans un tableau par scénario

### Qualité du code (Tous)
- [ ] 🔴 Passer `black` / `flake8` (PEP8) sur tout le code
- [ ] 🔴 Docstrings et commentaires sur chaque fonction publique
- [ ] 🔴 Figer `requirements.txt` (`pip freeze`) et le tester sur une machine propre
- [ ] 🔴 Vérifier que `python main.py --source 0` marche depuis un clone neuf
- [ ] 🟡 Nettoyer les notebooks (ordre d'exécution, sorties conservées)

### Rapport (D rédige, tous relisent)
- [ ] 🔴 Introduction : contexte, choix du sujet, objectifs
- [ ] 🔴 Méthodologie : schéma du pipeline, justification de EAR, MAR, PERCLOS, CLAHE, CNN
- [ ] 🔴 Résultats : courbes, matrices de confusion, ROC, tableaux, FPS
- [ ] 🔴 Analyse des cas d'échec
- [ ] 🔴 Conclusion et **tableau des contributions individuelles**
- [ ] 🔴 Vérifier la longueur : **6 à 10 pages**, export PDF
- [ ] 🟡 Relecture croisée (orthographe, légendes des figures, références)

### Soutenance (Tous)
- [ ] 🔴 Diapositives PDF (exposé de 12 min)
- [ ] 🔴 Répartir la parole équitablement (environ 3 min chacun)
- [ ] 🔴 Chacun maîtrise tout le pipeline (questions individuelles)
- [ ] 🔴 **Deux répétitions chronométrées** (20 min au total)
- [ ] 🔴 Script de démo de 5 min : normal, clignement, yeux fermés, bâillement, tête baissée, bascule EAR/CNN
- [ ] 🔴 **Vidéo de secours** de la démo, au cas où la webcam échoue
- [ ] 🟡 Préparer les réponses aux questions probables (voir ci-dessous)
- [ ] 🟡 Tester sur l'ordinateur de présentation (ou prévoir son propre portable, câble et adaptateur)

---

## 📦 Check-list finale de rendu

- [ ] Archive ZIP ou lien GitHub avec les trois éléments :
  - [ ] `reports/rapport.pdf` (6 à 10 pages)
  - [ ] Code + `requirements.txt` + `README.md`
  - [ ] `docs/soutenance.pdf`
- [ ] Les noms de tous les membres figurent dans le rapport et le README
- [ ] Le modèle entraîné est inclus (ou téléchargeable avec un script)
- [ ] Rendu déposé avant la date limite

---

## ❓ Questions probables du jury (à préparer)

1. Pourquoi l'EAR et pas seulement le CNN (et inversement) ?
2. Comment avez-vous choisi le seuil de l'EAR ? Sur quel jeu ?
3. Comment avez-vous évité la fuite de données entre train et test ?
4. Que se passe-t-il avec des lunettes de soleil ? Dans le noir total ?
5. Pourquoi le rappel est-il plus important que la précision ici ?
6. Comment distinguez-vous un clignement d'une fermeture prolongée ?
7. À quoi sert le CLAHE sur le canal L plutôt que sur RGB ?
8. Qu'est-ce que le PERCLOS et quel seuil avez-vous retenu ?
9. Quelles limites ce système a-t-il pour un vrai véhicule (caméra infrarouge, vibrations, embarqué) ?
10. Quelle a été votre contribution précise ? (posée à chaque membre)

---

## 🧭 Si vous prenez du retard (ordre de sacrifice)

1. 🟢 Streamlit, journal CSV, transfert d'apprentissage
2. 🟡 Pose de la tête, calibration
3. 🟡 Bâillements, PERCLOS
4. **Ne jamais sacrifier :** EAR + CNN entraîné + comparaison chiffrée + machine à états à 2 s + interface + rapport
