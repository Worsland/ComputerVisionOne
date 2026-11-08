# ✅ TODO : Détection de somnolence et de distraction du conducteur

**Organisation actuelle :** le travail P1 et P2 est réalisé par la même personne. Dans ce suivi, A correspond à P1, B à P2 et C à l'intégration ; les validations qui nécessitent les vidéos maison restent à faire après leur tournage.
**Dernière mise à jour : 7 novembre 2026.** Le pipeline et le classifieur sont implémentés ; les 85 tests passent. Les vidéos maison et l'essai webcam réel ne sont pas encore faits.

**Légende des rôles :**
**A** = vision classique : prétraitement, landmarks, EAR/MAR, pose de la tête, seuils ·
**B** = données et deep learning : datasets, splits, CNN, métriques du classifieur ·
**C** = système : dépôt, temps réel, machine à états, fusion, interface, alarme, rapport ·
**Tous** = toute l'équipe

Cochez au fur et à mesure (`- [x]`). Priorité : 🔴 indispensable · 🟡 important · 🟢 bonus

**Ordre de travail recommandé par l'enseignant :** commencer par la **somnolence** (jalons 1 et 2), puis ajouter la **distraction** (jalon 3). Une première version géométrique + analyse temporelle suffit ; le CNN sert à la comparaison.

> ⚠️ Le système reste un **prototype d'aide à la prévention** : il ne remplace pas un dispositif de sécurité automobile certifié. À écrire dans le README, l'interface, le rapport et la soutenance.

---

## 👥 Répartition des responsabilités

| Rôle | Modules propriétaires | Livrables clés |
|---|---|---|
| **A / P1** | `preprocessing.py`, `landmarks.py`, `features.py`, notebook `02_ear_threshold` | Géométrie, prétraitement et pose ; validation sur vidéos, seuils et robustesse réels restent à faire |
| **B / P2** | notebooks `01_exploration` et `03_cnn_training`, `cnn_model.py`, `train_cnn.py`, `evaluate.py` | Données, CNN et évaluation MRL faits ; comparaison EAR/CNN sur vidéos reste à faire |
| **C / intégration** | `state_machine.py`, `alarm.py`, `ui.py`, `main.py`, `evaluate_events.py`, `configs/config.yaml` | Pipeline et tests synthétiques faits ; validation webcam/vidéo, rapport final et soutenance restent à faire |

Une seule personne porte actuellement les responsabilités P1 et P2 ; les rôles ci-dessus décrivent les blocs de travail, pas trois contributeurs confirmés.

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
- [x] 🔴 **C** : créer le dépôt GitHub et la structure de dossiers
- [x] 🔴 **C** : ajouter et ajuster `.gitignore`
- [ ] 🔴 **Tous** : convenir du workflow Git (branches `feat/...`, pull requests relues par un autre membre, `main` stable)
- [x] 🔴 **Tous** : créer le venv et installer les dépendances nécessaires aux tests et à l'entraînement
- [ ] 🔴 **Tous** : vérifier en présentiel que la webcam fonctionne avec OpenCV
- [x] 🔴 **Tous** : définir et implémenter les interfaces partagées (contrat et configuration)
- [ ] 🔴 **B** : lancer dès maintenant les **demandes d'accès** aux jeux de données (YawDD, NTHU-DDD, compte Kaggle pour State Farm), car les délais peuvent être longs
- [ ] 🟡 **C** : créer un tableau de suivi (GitHub Projects ou ce fichier) et fixer un point d'équipe hebdomadaire
- [ ] 🟡 **Tous** : noter la date de la soutenance dès qu'elle est communiquée

---

## 📅 Semaines 1-2 : Jalon 1 (données, prétraitement, landmarks)

### Données (B)
- [x] 🔴 Télécharger le **MRL Eye Dataset**
- [ ] 🟡 Télécharger **YawDD** (ou repérer une alternative si l'accès est bloqué)
- [ ] 🟡 Demander/télécharger **NTHU-DDD** ; décider vite s'il est exploitable (plan B : MRL + vidéos maison)
- [ ] 🟢 Télécharger **State Farm** (Kaggle), uniquement pour l'option téléphone
- [x] 🔴 Explorer : nombre d'images par classe, par sujet, déséquilibre, exemples (notebook `01_exploration`)
- [x] 🔴 Écrire le script de **split par sujet** (train/val/test), sans aucun sujet partagé
- [x] 🔴 Sauvegarder les listes de fichiers de chaque split dans `data/processed/`
- [x] 🟡 Charger MRL en niveaux de gris (32×32) et lancer un CNN jouet pour valider la chaîne de données

### Prétraitement (A)
- [x] 🔴 `preprocessing.py` : redimensionnement + débruitage
- [x] 🔴 `preprocessing.py` : CLAHE sur le canal L (Lab)
- [ ] 🟡 Comparer gaussien, bilatéral et Non-Local Means sur une image bruitée
- [ ] 🔴 Produire la figure **avant/après CLAHE** (image sombre + contre-jour) pour le rapport

### Landmarks et caractéristiques (A)
- [x] 🔴 `landmarks.py` : MediaPipe Face Landmarker (API Tasks, mode vidéo), points en pixels ; modèle téléchargé
- [ ] 🔴 Vérifier les indices des yeux et de la bouche en les dessinant sur une vraie image
- [x] 🔴 `features.py` : fonction `eye_aspect_ratio`
- [x] 🔴 `features.py` : fonction `mouth_aspect_ratio`
- [x] 🔴 `tests/test_features.py` : tests unitaires avec des points synthétiques
- [x] 🔴 Gérer le cas « aucun visage détecté » (retour `None`, tests sans visage synthétiques)

### Prototype et mesures (A + C)
- [x] 🔴 **C** : boucle d'acquisition webcam/fichier et affichage avec UI intégrée ; un essai webcam réel reste nécessaire
- [ ] 🔴 **A** : enregistrer des EAR yeux ouverts / fermés et tracer les histogrammes (vidéo/webcam nécessaire)
- [x] 🔴 **A** : définir un seuil EAR initial dans `configs/config.yaml` (à valider sur vidéos)
- [x] 🔴 **C** : créer `configs/config.yaml` avec les clés du pipeline et les paramètres partagés

### Vidéos maison (C pilote, Tous filment)
- [x] 🔴 **C** : écrire le script des **11 scénarios** à filmer
- [x] 🔴 **C** : fixer le format commun des CSV d'annotation (`debut_s,fin_s,type`) et ajouter leur vérification
- [ ] 🟡 **Tous** : premier enregistrement de test par chaque membre (3 vidéos d'environ 1 min)

### ✔ Critère de sortie du jalon 1
- [ ] La démo EAR/MAR tourne en direct à 15 FPS ou plus (mesure webcam requise)
- [x] Données explorées, splits par sujet prêts
- [ ] Figure de comparaison du prétraitement faite
- [ ] Tout est poussé sur GitHub, le README démarre sur une autre machine

---

## 📅 Semaines 3-4 : Jalon 2 (somnolence complète : CNN, classifieur, alerte)

### CNN (B)
- [x] 🔴 Charger MRL en niveaux de gris, redimensionner à 32×32, normaliser
- [x] 🔴 `cnn_model.py` : blocs Conv + MaxPool, Dropout, Dense sigmoïde
- [x] 🔴 `train_cnn.py` : entraînement avec early stopping, sauvegarde du meilleur modèle
- [x] 🔴 Tracer les courbes **loss et accuracy** (train/validation)
- [x] 🟡 Augmentation de données (rotation, luminosité, contraste) et comparer avec/sans
- [ ] 🟡 Tester 2 ou 3 variantes (taille d'entrée, nombre de filtres, dropout) et consigner les résultats
- [ ] 🟢 Comparer avec un transfert d'apprentissage léger (MobileNet) si le temps le permet

### Évaluation du classifieur (B)
- [x] 🔴 `evaluate.py` : accuracy, précision, rappel, F1 sur le jeu de **test** ; seuil calibré sur validation
- [x] 🔴 Matrice de confusion du CNN
- [x] 🔴 Courbe ROC et AUC du CNN
- [x] 🔴 Mesurer le temps d'inférence par image (ne constitue pas le FPS du pipeline complet)

### EAR comme classifieur (A + B)
- [ ] EAR sur MRL : non applicable, ces données sont des yeux recadrés sans visage/landmarks ; comparer sur les mêmes vidéos maison
- [ ] 🔴 **A** : balayer et choisir le seuil EAR sur des vidéos de validation annotées uniquement (vidéos à tourner)
- [ ] 🔴 **B** : évaluer le seuil EAR sur les vidéos de test et produire les métriques/ROC (vidéos à tourner)
- [ ] 🔴 **A + B** : **tableau comparatif EAR contre CNN** sur les vidéos (à faire après tournage)

### Analyse des échecs (A + B)
- [ ] 🔴 **A** : sauvegarder et analyser 10 à 20 faux positifs et faux négatifs de l'EAR (vidéos à tourner)
- [x] 🔴 **B** : sauvegarder 10 à 20 faux positifs et faux négatifs du CNN sur MRL
- [ ] 🔴 **A** : identifier les causes d'erreur EAR sur vidéos ; causes d'erreurs CNN sur MRL documentées dans `docs/methodologie_cnn.md`
- [ ] 🟡 **A** : rédiger l'analyse EAR après les vidéos ; **B** : compléter l'analyse CNN à partir des figures MRL

### Somnolence temporelle et alerte (C, avec A pour les seuils)
- [x] 🔴 **C** : `state_machine.py` : lissage, hystérésis et durées minimales
- [x] 🔴 **C** : chronomètre de fermeture continue, alerte somnolence à 2 s (tests synthétiques)
- [x] 🔴 **C + A** : séquences synthétiques vérifiant qu'un clignement bref ne déclenche pas l'alerte
- [x] 🔴 **C** : tests de machine à états (fermeture prolongée, distraction, visage perdu)
- [ ] 🔴 **A + C** : mesurer et afficher fréquence/durée des clignements
- [ ] 🔴 **A + C** : ajouter le compteur de bâillements par minute et fixer le seuil MAR sur vidéos ; détection MAR/durée implémentée
- [x] 🔴 **C** : `alarm.py` : son non bloquant avec `pygame.mixer` ; écoute et validation sur poste réel à faire
- [x] 🔴 **C** : `ui.py` : état, couleurs, EAR, MAR, pose, PERCLOS et FPS ; lisibilité webcam à vérifier

### Intégration CNN (B + C)
- [x] 🔴 **B** : recadrage des yeux et prédiction CNN implémentés
- [x] 🔴 **C** : modes `ear`, `cnn` et `both` intégrés au pipeline et à `main.py`
- [ ] 🟡 **C** : comparer les FPS end-to-end en modes EAR et CNN (webcam/vidéos requises)

### Poursuite du travail (Tous)
- [ ] 🔴 **Tous** : filmer les vidéos maison définitives et les annoter au format CSV commun ; **à faire en dernier**, après les tâches indépendantes des vidéos
- [ ] 🟡 **Tous** : filmer aussi avec lunettes et en faible lumière (au moins un membre qui porte des lunettes)
- [ ] 🟡 **Tous** : filmer dès maintenant les scénarios de distraction (tête de côté, regard vers le bas, rétroviseur) pour que A règle la pose de la tête au jalon 3

### Rapport au fil de l'eau (Tous)
- [x] 🟡 Rédiger la première version de la méthodologie CNN et des définitions d'évaluation ; compléter la méthodologie système après validation vidéo

### ✔ Critère de sortie du jalon 2
- [x] Modèle CNN sauvegardé dans `models/`
- [ ] Tableau comparatif EAR/CNN chiffré
- [x] Matrices de confusion, ROC et courbes d'apprentissage CNN exportées dans `reports/figures/`
- [ ] Alerte de somnolence à 2 s fonctionnelle en direct, avec son et état affiché
- [ ] Vidéos maison annotées

---

## 📅 Semaines 5-6 : Jalon 3 (distraction, fusion temporelle, démo, rapport)

### Pose de la tête et distraction (A + C)
- [x] 🔴 **A** : `features.py` : `head_pose` avec `solvePnP`, angles yaw/pitch/roll et convention de signe documentée
- [ ] 🔴 **A** : vérifier les angles en bougeant réellement la tête face à la caméra
- [ ] 🔴 **A** : tracer yaw et pitch dans le temps sur les vidéos maison, **choisir les seuils** (points de départ : |yaw| ≈ 30°, pitch ≈ -20°) et les mettre dans `config.yaml`
- [x] 🔴 **C** : état **distraction suspectée** si yaw ou pitch dépasse le seuil plus de 2 s (tests synthétiques)
- [x] 🔴 **C + A** : test synthétique qu'un coup d'œil bref (moins de 1 s) ne déclenche pas d'alerte
- [x] 🟡 **C** : ne pas évaluer l'EAR quand |yaw| dépasse le seuil de validité configuré
- [ ] 🟡 **A + C** : **hochements de tête** (chute du pitch) comme indice de somnolence
- [ ] 🟢 **A** : direction du regard à partir de l'iris (points 468 à 477)
- [ ] 🟢 **B** : option **téléphone** : CNN sur State Farm (split par conducteur via `driver_imgs_list.csv`, classes regroupées), intégré seulement si les résultats sont convaincants (notebook `04_distraction_statefarm`)

### Fusion temporelle (C, avec A pour les seuils)
- [x] 🔴 **C** : fusion des indicateurs en états avec **priorité à la somnolence**
- [x] 🔴 **C** : fermeture prolongée prioritaire sur la distraction de tête baissée
- [x] 🔴 **C** : gérer `VISAGE_PERDU` après une durée configurée (tests synthétiques)
- [x] 🟡 **C** : calcul du **PERCLOS** pondéré par le temps sur 60 s ; validation expérimentale à faire
- [ ] 🟡 **A** : calibration EAR de 10 s et intégration à la touche `c` (pas encore implémentée)

### Interface et alarme (C)
- [x] 🔴 `ui.py` : boîtes verte/rouge/orange/grise et contours des landmarks
- [x] 🔴 Affichage EAR, MAR, yaw, pitch, PERCLOS, durée de fermeture, FPS
- [x] 🔴 Bandeau clignotant et sons distincts pour les états
- [x] 🔴 Mention « Prototype d'aide à la prévention » visible dans l'interface
- [x] 🔴 Touches : `q` quitter et `m` changer de mode ; `c` recalibrer reste à implémenter
- [x] 🟢 Journal CSV horodaté optionnel (`--event-log`)
- [ ] 🟢 Version Streamlit avec graphiques

### Évaluation du système complet (C pilote, A + B contribuent)
- [x] 🔴 **C** : `evaluate_events.py` calcule les métriques événementielles ; export et résultat synthétiques vérifiés
- [ ] 🔴 **C** : mesurer les FPS moyens du système complet sur des vidéos réelles
- [x] 🔴 **C** : définir événement détecté, fausse alerte et délai avant les mesures (`docs/definitions_evaluation.md`)
- [ ] 🔴 **A** : mesurer la robustesse réelle (éclairage, lunettes, mouvements, CLAHE) sur vidéos ; dégradations synthétiques sont implémentées
- [ ] 🔴 **B** : comparer EAR et CNN **dans le système complet** (alertes manquées et fausses alarmes selon le mode)
- [ ] 🟡 **B** : évaluer un sous-ensemble de **NTHU-DDD** si l'accès est obtenu
- [ ] 🔴 **A + B + C** : compiler les résultats réels dans un tableau par scénario après tournage

### Qualité du code (Tous, chacun sur ses modules)
- [ ] 🔴 Passer `black` / `flake8` (outils absents du venv lors de la dernière vérification)
- [ ] 🔴 Docstrings et commentaires sur chaque fonction publique
- [ ] 🔴 **C** : vérifier et figer `requirements.txt` (`pip freeze`)
- [ ] 🔴 **A** : tester l'installation sur une machine propre
- [ ] 🔴 **B** : vérifier que `python main.py --source 0` marche depuis un clone neuf (essai webcam réel requis)
- [ ] 🟡 **B** : nettoyer les notebooks (ordre d'exécution, sorties conservées)

### Rapport (C assemble, chacun rédige sa partie, tous relisent)
- [ ] 🔴 **C** : introduction (contexte, choix du sujet, objectifs, **avertissement prototype**) et schéma du pipeline
- [ ] 🔴 **A** : compléter la méthodologie du prétraitement, EAR/MAR, clignements, pose et PERCLOS ; ajouter résultats réels CLAHE/robustesse
- [x] 🔴 **B** : première méthodologie des données et du CNN avec résultats, courbes, matrices de confusion et ROC (`docs/methodologie_cnn.md`)
- [ ] 🔴 **C** : rédiger la méthodologie de fusion temporelle (états, priorités, seuils)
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