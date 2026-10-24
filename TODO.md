# ✅ TODO : Détection de somnolence et de distraction du conducteur (équipe de 3)

**Légende des rôles :**
**A** = vision classique : prétraitement, landmarks, EAR/MAR, pose de la tête, seuils ·
**B** = données et deep learning : datasets, splits, CNN, métriques du classifieur ·
**C** = système : dépôt, temps réel, machine à états, fusion, interface, alarme, rapport ·
**Tous** = toute l'équipe

Cochez au fur et à mesure (`- [x]`). Priorité : 🔴 indispensable · 🟡 important · 🟢 bonus

**Ordre de travail recommandé par l'enseignant :** commencer par la **somnolence** (jalons 1 et 2), puis ajouter la **distraction** (jalon 3). Une première version géométrique + analyse temporelle suffit ; le CNN sert à la comparaison.

> ⚠️ Le système reste un **prototype d'aide à la prévention** : il ne remplace pas un dispositif de sécurité automobile certifié. À écrire dans le README, l'interface, le rapport et la soutenance.

---

## 👥 Répartition à 3 : vue d'ensemble

| Rôle | Modules propriétaires | Livrables clés |
|---|---|---|
| **A** | `preprocessing.py`, `landmarks.py`, `features.py` (EAR, MAR, clignements, pose de la tête), `tests/test_features.py`, notebook `02_ear_threshold` | Figure CLAHE, seuils EAR/MAR/yaw/pitch, évaluation EAR, pose de la tête, calibration, étude de robustesse (éclairage, lunettes, mouvements de tête) |
| **B** | notebooks `01_exploration` et `03_cnn_training` (+ `04_distraction_statefarm` optionnel), `cnn_model.py`, `train_cnn.py`, `evaluate.py` | Splits par sujet, CNN entraîné, courbes, matrice de confusion, ROC, tableau comparatif EAR/CNN, comparaison dans le système complet |
| **C** | `state_machine.py`, `alarm.py`, `ui.py`, `main.py`, `evaluate_events.py`, `tests/test_state_machine.py`, `configs/config.yaml`, dépôt GitHub | Démo temps réel, alerte somnolence 2 s, alerte distraction, fusion temporelle et états, évaluation du système complet, rapport, diapositives |

**Points d'interface à fixer dès la semaine 1** (ce sont les endroits où le travail de l'un bloque l'autre) :
- **A → B / C** : signature de `landmarks.py` (format des points en pixels, cas « visage perdu ») et de `features.py` (`eye_aspect_ratio`, `mouth_aspect_ratio`, `head_pose` qui renvoie yaw/pitch/roll, convention de signe documentée).
- **B → C** : fonction de prédiction du CNN (entrée : recadrage d'œil, sortie : probabilité « fermé »).
- **A + B + C** : clés du fichier `configs/config.yaml` (seuils EAR, MAR, yaw, pitch, durées, tailles).
- **C → Tous** : noms des **états du conducteur** (`NORMAL`, `SOMNOLENCE_SUSPECTEE`, `DISTRACTION_SUSPECTEE`, éventuellement `VISAGE_PERDU`) et **format commun des CSV d'annotation** (`debut_s,fin_s,type`).

**Charge par jalon** : C pose les bases du système dès le jalon 2 (machine à états de somnolence, alarme, interface v1) pour que la distraction arrive à temps au jalon 3. A est le plus chargé au jalon 3 (pose de la tête, seuils, robustesse) : C et B l'aident pour les vidéos et l'intégration.

---

## 🚀 Avant la semaine 1 : mise en place

- [ ] 🔴 **Tous** : former l'équipe (3 personnes), attribuer les rôles A/B/C
- [ ] 🔴 **Tous** : faire valider le sujet par l'enseignant (somnolence puis distraction ; insister sur EAR contre CNN)
- [ ] 🔴 **C** : créer le dépôt GitHub, inviter les membres
- [ ] 🔴 **C** : créer la structure de dossiers (`src/`, `data/`, `models/`, `notebooks/`, `tests/`, `reports/`)
- [ ] 🔴 **C** : ajouter `.gitignore` (`data/`, `venv/`, `__pycache__/`)
- [ ] 🔴 **Tous** : convenir du workflow Git (branches `feat/...`, pull requests relues par un autre membre, `main` stable)
- [ ] 🔴 **Tous** : installer Python 3.10+, créer le venv, installer les dépendances
- [ ] 🔴 **Tous** : vérifier que la webcam fonctionne avec OpenCV
- [ ] 🔴 **Tous** : valider ensemble les points d'interface (voir ci-dessus)
- [ ] 🔴 **B** : lancer dès maintenant les **demandes d'accès** aux jeux de données (YawDD, NTHU-DDD, compte Kaggle pour State Farm), car les délais peuvent être longs
- [ ] 🟡 **C** : créer un tableau de suivi (GitHub Projects ou ce fichier) et fixer un point d'équipe hebdomadaire
- [ ] 🟡 **Tous** : noter la date de la soutenance dès qu'elle est communiquée

---

## 📅 Semaines 1-2 : Jalon 1 (données, prétraitement, landmarks)

### Données (B)
- [ ] 🔴 Télécharger le **MRL Eye Dataset**
- [ ] 🟡 Télécharger **YawDD** (ou repérer une alternative si l'accès est bloqué)
- [ ] 🟡 Demander/télécharger **NTHU-DDD** ; décider vite s'il est exploitable (plan B : MRL + vidéos maison)
- [ ] 🟢 Télécharger **State Farm** (Kaggle), uniquement pour l'option téléphone
- [ ] 🔴 Explorer : nombre d'images par classe, par sujet, déséquilibre, exemples (notebook `01_exploration`)
- [ ] 🔴 Écrire le script de **split par sujet** (train/val/test), sans aucun sujet partagé
- [ ] 🔴 Sauvegarder les listes de fichiers de chaque split dans `data/processed/`
- [ ] 🟡 Charger MRL en niveaux de gris (24×24 ou 32×32) et lancer un premier CNN jouet sur un sous-ensemble pour valider la chaîne de données

### Prétraitement (A)
- [ ] 🔴 `preprocessing.py` : redimensionnement + débruitage gaussien
- [ ] 🔴 `preprocessing.py` : CLAHE sur le canal L (Lab)
- [ ] 🟡 Comparer gaussien, bilatéral et Non-Local Means sur une image bruitée
- [ ] 🔴 Produire la figure **avant/après CLAHE** (image sombre + contre-jour) pour le rapport

### Landmarks et caractéristiques (A)
- [ ] 🔴 `landmarks.py` : initialiser **MediaPipe Face Landmarker** (API Tasks, mode vidéo, fichier `face_landmarker.task` dans `models/`), renvoyer les points en pixels
- [ ] 🔴 Vérifier les indices des yeux et de la bouche en les dessinant sur l'image
- [ ] 🔴 `features.py` : fonction `eye_aspect_ratio`
- [ ] 🔴 `features.py` : fonction `mouth_aspect_ratio`
- [ ] 🔴 `tests/test_features.py` : tests unitaires avec des points synthétiques
- [ ] 🔴 Gérer le cas « aucun visage détecté » (pas de crash, état « visage perdu »)

### Prototype et mesures (A + C)
- [ ] 🔴 **C** : boucle webcam + affichage des landmarks, EAR, MAR et FPS en direct (utilise `landmarks.py` et `features.py` de A)
- [ ] 🔴 **A** : enregistrer des EAR yeux ouverts / fermés, tracer les histogrammes (notebook `02_ear_threshold`)
- [ ] 🔴 **A** : choisir un seuil EAR initial et le mettre dans `configs/config.yaml`
- [ ] 🔴 **C** : créer `configs/config.yaml` avec les clés convenues (seuils, tailles, chemins)

### Vidéos maison (C pilote, Tous filment)
- [ ] 🔴 **C** : écrire le script des **11 scénarios** à filmer (voir README, section 5 : somnolence, distraction, rétroviseur, lunettes, faible lumière, mouvements de tête)
- [ ] 🔴 **C** : fixer le format commun des CSV d'annotation (`debut_s,fin_s,type`)
- [ ] 🟡 **Tous** : premier enregistrement de test par chaque membre (3 vidéos d'environ 1 min)

### ✔ Critère de sortie du jalon 1
- [ ] La démo EAR/MAR tourne en direct à 15 FPS ou plus
- [ ] Données explorées, splits par sujet prêts
- [ ] Figure de comparaison du prétraitement faite
- [ ] Tout est poussé sur GitHub, le README démarre sur une autre machine

---

## 📅 Semaines 3-4 : Jalon 2 (somnolence complète : CNN, classifieur, alerte)

### CNN (B)
- [ ] 🔴 Charger MRL en niveaux de gris, redimensionner (24×24 ou 32×32), normaliser
- [ ] 🔴 `cnn_model.py` : 3 blocs Conv + MaxPool, Dropout, Dense sigmoïde
- [ ] 🔴 `train_cnn.py` : entraînement avec early stopping, sauvegarde du meilleur modèle
- [ ] 🔴 Tracer les courbes **loss et accuracy** (train/validation)
- [ ] 🟡 Augmentation de données (rotation légère, luminosité, flou) et comparer avec/sans
- [ ] 🟡 Tester 2 ou 3 variantes (taille d'entrée, nombre de filtres, dropout) et consigner les résultats
- [ ] 🟢 Comparer avec un transfert d'apprentissage léger (MobileNet) si le temps le permet

### Évaluation du classifieur (B)
- [ ] 🔴 `evaluate.py` : accuracy, précision, rappel, F1 sur le jeu de **test**
- [ ] 🔴 Matrice de confusion du CNN
- [ ] 🔴 Courbe ROC et AUC du CNN
- [ ] 🔴 Mesurer le temps d'inférence par image

### EAR comme classifieur (A + B)
- [ ] 🔴 **A** : calculer l'EAR sur toutes les images de validation/test
- [ ] 🔴 **A** : balayer le seuil, choisir celui qui maximise le F1 **sur la validation uniquement**
- [ ] 🔴 **B** : appliquer ce seuil au test via `evaluate.py`, matrice de confusion et ROC de l'EAR
- [ ] 🔴 **A + B** : **tableau comparatif EAR contre CNN** (accuracy, rappel, F1, ms/image)

### Analyse des échecs (A + B)
- [ ] 🔴 **A** : sauvegarder 10 à 20 faux positifs et faux négatifs de l'EAR
- [ ] 🔴 **B** : sauvegarder 10 à 20 faux positifs et faux négatifs du CNN
- [ ] 🟡 **A + B** : identifier les causes (lunettes, reflets, yeux plissés, regard vers le bas, landmarks ratés)
- [ ] 🟡 **A** rédige 1 paragraphe d'analyse pour l'EAR, **B** pour le CNN (pour le rapport)

### Somnolence temporelle et alerte (C, avec A pour les seuils)
- [ ] 🔴 **C** : `state_machine.py` v1 : lissage sur 3 à 5 frames + hystérésis
- [ ] 🔴 **C** : chronomètre de fermeture continue, **alerte somnolence si supérieure à 2 s**
- [ ] 🔴 **C + A** : vérifier qu'un clignement normal ne déclenche jamais l'alerte
- [ ] 🔴 **C** : `tests/test_state_machine.py` : séquences synthétiques (clignement, fermeture 3 s, visage perdu)
- [ ] 🔴 **A + C** : **fréquence et durée des clignements** (A définit la détection d'un clignement, C l'intègre et l'affiche)
- [ ] 🔴 **A + C** : **détection de bâillement** (MAR élevé plus de 1,5 s) + compteur par minute ; seuil MAR fixé sur YawDD ou les vidéos maison
- [ ] 🔴 **C** : `alarm.py` : son non bloquant avec `pygame.mixer`
- [ ] 🔴 **C** : `ui.py` v1 : état affiché (normal / somnolence suspectée), boîte verte/rouge, EAR, MAR, FPS

### Intégration CNN (B + C)
- [ ] 🔴 **B** : fonction de recadrage des yeux à partir des landmarks et fonction de prédiction du CNN prête à l'emploi
- [ ] 🔴 **C** : option `--mode ear|cnn` dans `main.py`
- [ ] 🟡 **C** : comparer les FPS en mode EAR et en mode CNN

### Poursuite du travail (Tous)
- [ ] 🔴 **Tous** : filmer ses vidéos maison définitives (scénarios de somnolence d'abord) et les **annoter** au format CSV commun ; **C** vérifie le format
- [ ] 🟡 **Tous** : filmer aussi avec lunettes et en faible lumière (au moins un membre qui porte des lunettes)
- [ ] 🟡 **Tous** : filmer dès maintenant les scénarios de distraction (tête de côté, regard vers le bas, rétroviseur) pour que A règle la pose de la tête au jalon 3

### Rapport au fil de l'eau (Tous)
- [ ] 🟡 Chacun rédige dès maintenant la méthodologie de son bloc (A : prétraitement + EAR/MAR ; B : données + CNN ; C : pipeline + système)

### ✔ Critère de sortie du jalon 2
- [ ] Modèle CNN sauvegardé dans `models/`
- [ ] Tableau comparatif EAR/CNN chiffré
- [ ] Matrices de confusion, ROC et courbes d'apprentissage exportées dans `reports/figures/`
- [ ] Alerte de somnolence à 2 s fonctionnelle en direct, avec son et état affiché
- [ ] Vidéos maison annotées

---

## 📅 Semaines 5-6 : Jalon 3 (distraction, fusion temporelle, démo, rapport)

### Pose de la tête et distraction (A + C)
- [ ] 🔴 **A** : `features.py` : `head_pose` avec `solvePnP`, angles yaw/pitch/roll, lissage, convention de signe documentée
- [ ] 🔴 **A** : vérifier les angles en bougeant la tête face à la caméra (option : comparer à la matrice de transformation du Face Landmarker)
- [ ] 🔴 **A** : tracer yaw et pitch dans le temps sur les vidéos maison, **choisir les seuils** (points de départ : |yaw| ≈ 30°, pitch ≈ -20°) et les mettre dans `config.yaml`
- [ ] 🔴 **C** : état **distraction suspectée** : |yaw| ou pitch bas maintenu plus de 2 s
- [ ] 🔴 **C + A** : vérifier qu'un **coup d'œil bref au rétroviseur** (moins de 1 s) ne déclenche rien
- [ ] 🟡 **C** : ne pas évaluer l'EAR quand |yaw| est grand (l'œil est vu de profil)
- [ ] 🟡 **A + C** : **hochements de tête** (chute du pitch) comme indice de somnolence
- [ ] 🟢 **A** : direction du regard à partir de l'iris (points 468 à 477)
- [ ] 🟢 **B** : option **téléphone** : CNN sur State Farm (split par conducteur via `driver_imgs_list.csv`, classes regroupées), intégré seulement si les résultats sont convaincants (notebook `04_distraction_statefarm`)

### Fusion temporelle (C, avec A pour les seuils)
- [ ] 🔴 **C** : fusion des indicateurs en trois états (`NORMAL`, `SOMNOLENCE_SUSPECTEE`, `DISTRACTION_SUSPECTEE`) avec **priorité à la somnolence**
- [ ] 🔴 **C** : règle « tête baissée » : yeux fermés → somnolence, yeux ouverts → distraction
- [ ] 🔴 **C** : gérer l'état « visage perdu » (durée, comportement documenté)
- [ ] 🟡 **C** : **PERCLOS** sur fenêtre glissante de 60 s (A aide à fixer le seuil sur les données)
- [ ] 🟡 **A** : calibration de 10 s au démarrage (seuil EAR personnalisé, environ 75 % de l'EAR moyen) ; **C** : intégration dans la boucle et la touche `c`

### Interface et alarme (C)
- [ ] 🔴 `ui.py` version complète : boîte **verte** (normal) / **rouge** (somnolence) / **orange** (distraction), contours yeux et bouche
- [ ] 🔴 Affichage EAR, MAR, yaw, pitch, PERCLOS, durée de fermeture, FPS
- [ ] 🔴 Bandeau d'alerte clignotant selon l'état, avec un son distinct pour la distraction
- [ ] 🔴 Mention « Prototype d'aide à la prévention » visible dans l'interface
- [ ] 🔴 Touches : `q` quitter, `m` changer de mode, `c` recalibrer
- [ ] 🟢 Journal des événements (CSV horodaté)
- [ ] 🟢 Version Streamlit avec graphiques

### Évaluation du système complet (C pilote, A + B contribuent)
- [ ] 🔴 **C** : `evaluate_events.py` : rejouer les vidéos annotées et calculer, par scénario et par type (somnolence / distraction) : rappel, précision, **F1 événementiel**, **fausses alarmes par minute**, **délai de détection**
- [ ] 🔴 **C** : mesurer les FPS moyens
- [ ] 🔴 **C** : écrire dans le rapport les définitions (événement détecté, fausse alerte, délai) avant de calculer
- [ ] 🔴 **A** : robustesse : **éclairage, lunettes, mouvements de tête**, **avec et sans CLAHE**, flou artificiel
- [ ] 🔴 **B** : comparer EAR et CNN **dans le système complet** (alertes manquées et fausses alarmes selon le mode)
- [ ] 🟡 **B** : évaluer un sous-ensemble de **NTHU-DDD** si l'accès est obtenu
- [ ] 🔴 **A + B + C** : compiler les résultats dans un tableau par scénario

### Qualité du code (Tous, chacun sur ses modules)
- [ ] 🔴 Passer `black` / `flake8` (PEP8) sur tout le code
- [ ] 🔴 Docstrings et commentaires sur chaque fonction publique
- [ ] 🔴 **C** : figer `requirements.txt` (`pip freeze`)
- [ ] 🔴 **A** : tester l'installation sur une machine propre
- [ ] 🔴 **B** : vérifier que `python main.py --source 0` marche depuis un clone neuf (modèles `eye_cnn.keras` et `face_landmarker.task` présents ou script de téléchargement)
- [ ] 🟡 **B** : nettoyer les notebooks (ordre d'exécution, sorties conservées)

### Rapport (C assemble, chacun rédige sa partie, tous relisent)
- [ ] 🔴 **C** : introduction (contexte, choix du sujet, objectifs, **avertissement prototype**) et schéma du pipeline
- [ ] 🔴 **A** : méthodologie du prétraitement, EAR, MAR, clignements, pose de la tête, PERCLOS (justification mathématique) + résultats CLAHE et robustesse
- [ ] 🔴 **B** : méthodologie des données et du CNN + résultats (courbes, matrices de confusion, ROC)
- [ ] 🔴 **C** : méthodologie de la fusion temporelle (états, priorités, seuils)
- [ ] 🔴 **A + B** : analyse des cas d'échec
- [ ] 🔴 **C** : résultats du système complet (tableau par scénario, FPS), conclusion, **limites du système** (pas un dispositif certifié, caméra infrarouge, vibrations, embarqué) et **tableau des contributions individuelles**
- [ ] 🔴 **C** : vérifier la longueur : **6 à 10 pages**, export PDF
- [ ] 🟡 **Tous** : relecture croisée (orthographe, légendes des figures, références)

### Soutenance (Tous)
- [ ] 🔴 Diapositives PDF (exposé de 12 min) : **C** assemble, chacun prépare ses diapositives
- [ ] 🔴 Répartir la parole équitablement (environ **4 min chacun**) :
  - **A** : prétraitement (1) + EAR/MAR et pose de la tête (3)
  - **B** : CNN (2) + résultats et comparaison (2)
  - **C** : contexte (1) + pipeline et fusion temporelle (2) + conclusion et limites (1)
- [ ] 🔴 Chacun maîtrise tout le pipeline (questions individuelles)
- [ ] 🔴 **Deux répétitions chronométrées** (20 min au total)
- [ ] 🔴 **C** : script de démo de 5 min : normal, clignement, yeux fermés (alarme), bâillement, tête baissée, tête tournée ou regard vers le bas (distraction), coup d'œil bref sans alerte, bascule EAR/CNN (A et B se partagent les rôles de « conducteur » et de « pilote » pendant la démo)
- [ ] 🔴 **Vidéo de secours** de la démo, au cas où la webcam échoue
- [ ] 🟡 Préparer les réponses aux questions probables (voir ci-dessous)
- [ ] 🟡 Tester sur l'ordinateur de présentation (ou prévoir son propre portable, câble et adaptateur)

---

## 📦 Check-list finale de rendu

- [ ] Archive ZIP ou lien GitHub avec les trois éléments :
  - [ ] `reports/rapport.pdf` (6 à 10 pages)
  - [ ] Code + `requirements.txt` + `README.md`
  - [ ] `docs/soutenance.pdf`
- [ ] Les noms des 3 membres figurent dans le rapport et le README
- [ ] Les modèles entraînés sont inclus (ou téléchargeables avec un script)
- [ ] L'avertissement « prototype d'aide à la prévention » figure dans le README, l'interface et le rapport
- [ ] Rendu déposé avant la date limite

---

## ❓ Questions probables du jury (à préparer)

1. Pourquoi l'EAR et pas seulement le CNN (et inversement) ?
2. Comment avez-vous choisi le seuil de l'EAR ? Sur quel jeu ?
3. Comment avez-vous évité la fuite de données entre train et test ?
4. Que se passe-t-il avec des lunettes de soleil ? Dans le noir total ?
5. Pourquoi le rappel est-il plus important que la précision ici ? Et pourquoi les fausses alertes comptent-elles quand même ?
6. Comment distinguez-vous un clignement d'une fermeture prolongée ?
7. À quoi sert le CLAHE sur le canal L plutôt que sur RGB ?
8. Qu'est-ce que le PERCLOS et quel seuil avez-vous retenu ?
9. Comment distinguez-vous la distraction de la somnolence ? Qu'est-ce qui a priorité ?
10. Pourquoi un coup d'œil au rétroviseur ne déclenche-t-il pas d'alerte ? Comment avez-vous choisi les seuils de yaw et de pitch ?
11. Comment avez-vous mesuré le délai de détection et le taux de fausses alertes ?
12. Que devient l'EAR quand la tête est tournée ?
13. Quelles limites ce système a-t-il pour un vrai véhicule (caméra infrarouge, vibrations, embarqué) ? Pourquoi n'est-il pas un dispositif de sécurité certifié ?
14. Quelle a été votre contribution précise ? (posée à chaque membre)

---

## 🧭 Si vous prenez du retard (ordre de sacrifice)

1. 🟢 Streamlit, journal CSV, transfert d'apprentissage, CNN téléphone (State Farm), regard par l'iris
2. 🟡 Calibration, PERCLOS, hochements de tête
3. 🟡 Évaluation sur NTHU-DDD, comparaison de filtres de prétraitement
4. **Ne jamais sacrifier :** EAR + CNN entraîné + comparaison chiffrée + machine à états à 2 s + **distraction par pose de la tête (version simple yaw/pitch)** + trois états + interface + rapport

**À 3, attention au goulot :**
- si A prend du retard sur `landmarks.py`, B et C sont bloqués (recadrage des yeux, démo). Livrez une première version de `landmarks.py` et `features.py` avant la fin de la semaine 1, même imparfaite ;
- si A prend du retard sur `head_pose`, C ne peut pas faire la distraction : livrez d'abord une version brute (yaw/pitch sans lissage) au début du jalon 3, puis affinez ;
- si l'accès à un jeu de données tarde, ne bloquez pas : MRL et vos vidéos maison suffisent pour le socle.