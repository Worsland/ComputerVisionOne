# ✅ TODO : Détection de somnolence et de distraction du conducteur

**Organisation actuelle :** le travail P1 et P2 est réalisé par la même personne. Dans ce suivi, A correspond à P1, B à P2 et C à l'intégration ; les derniers contrôles webcam portent sur la tête tournée et la fiabilité des angles.
**Dernière mise à jour : 13 décembre 2026.** Le pipeline, le classifieur et le parcours live guidé sont implémentés ; les 96 tests passent. Les parcours live guidés EAR et CNN ont été refaits et fonctionnent ; FPS mesuré de 50 à 75. **Code formaté (black), requirements figé, tests mock complets validés.**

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
| **A / P1** | `preprocessing.py`, `landmarks.py`, `features.py`, notebook `02_ear_threshold` | Géométrie, prétraitement et pose ; validation des seuils et de la robustesse par essais webcam guidés reste à faire |
| **B / P2** | notebooks `01_exploration` et `03_cnn_training`, `cnn_model.py`, `train_cnn.py`, `evaluate.py` | Données, CNN et évaluation MRL faits ; comparaison live EAR/CNN reste à faire |
| **C / intégration** | `state_machine.py`, `alarm.py`, `ui.py`, `main.py`, `evaluate_events.py`, `configs/config.yaml` | Pipeline, tests synthétiques et parcours live guidé faits ; essais webcam, rapport final et soutenance restent à faire |

Une seule personne porte actuellement les responsabilités P1 et P2 ; les rôles ci-dessus décrivent les blocs de travail, pas trois contributeurs confirmés.

**Points d'interface à fixer dès la semaine 1** (ce sont les endroits où le travail de l'un bloque l'autre) :
- **A → B / C** : signature de `landmarks.py` (format des points en pixels, cas « visage perdu ») et de `features.py` (`eye_aspect_ratio`, `mouth_aspect_ratio`, `head_pose` qui renvoie yaw/pitch/roll, convention de signe documentée).
- **B → C** : fonction de prédiction du CNN (entrée : recadrage d'œil, sortie : probabilité « fermé »).
- **A + B + C** : clés du fichier `configs/config.yaml` (seuils EAR, MAR, yaw, pitch, durées, tailles).
- **C → Tous** : noms des **états du conducteur** (`NORMAL`, `SOMNOLENCE_SUSPECTEE`, `DISTRACTION_SUSPECTEE`, éventuellement `VISAGE_PERDU`) et format du CSV de résultats du parcours live.

**Charge par jalon** : C pose les bases du système dès le jalon 2 (machine à états de somnolence, alarme, interface v1) pour que la distraction arrive à temps au jalon 3. A est le plus chargé au jalon 3 (pose de la tête, seuils, robustesse) : C et B l'aident pour les vidéos et l'intégration.

---

## 🚀 Avant la semaine 1 : mise en place

- [ ] 🔴 **Tous** : former l'équipe (3 personnes), attribuer les rôles A/B/C
- [ ] 🔴 **Tous** : faire valider le sujet par l'enseignant (somnolence puis distraction ; insister sur EAR contre CNN)
- [x] 🔴 **C** : créer le dépôt GitHub et la structure de dossiers
- [x] 🔴 **C** : ajouter et ajuster `.gitignore`
- [ ] 🔴 **Tous** : convenir du workflow Git (branches `feat/...`, pull requests relues par un autre membre, `main` stable)
- [x] 🔴 **Tous** : créer le venv et installer les dépendances nécessaires aux tests et à l'entraînement
- [x] 🔴 **Tous** : vérifier en présentiel que la webcam fonctionne avec OpenCV
- [x] 🔴 **Tous** : définir et implémenter les interfaces partagées (contrat et configuration)
- [ ] 🔴 **B** : lancer dès maintenant les **demandes d'accès** aux jeux de données (YawDD, NTHU-DDD, compte Kaggle pour State Farm), car les délais peuvent être longs
- [ ] 🟡 **C** : créer un tableau de suivi (GitHub Projects ou ce fichier) et fixer un point d'équipe hebdomadaire
- [ ] 🟡 **Tous** : noter la date de la soutenance dès qu'elle est communiquée

---

## 📅 Semaines 1-2 : Jalon 1 (données, prétraitement, landmarks)

### Données (B)
- [x] 🔴 Télécharger le **MRL Eye Dataset**
- [ ] 🟡 Télécharger **YawDD** (ou repérer une alternative si l'accès est bloqué)
- [ ] 🟡 Demander/télécharger **NTHU-DDD** ; décider vite s'il est exploitable (plan B : MRL + essais webcam guidés)
- [ ] 🟢 Télécharger **State Farm** (Kaggle), uniquement pour l'option téléphone
- [x] 🔴 Explorer : nombre d'images par classe, par sujet, déséquilibre, exemples (notebook `01_exploration`)
- [x] 🔴 Écrire le script de **split par sujet** (train/val/test), sans aucun sujet partagé
- [x] 🔴 Sauvegarder les listes de fichiers de chaque split dans `data/processed/`
- [x] 🟡 Charger MRL en niveaux de gris (32×32) et lancer un CNN jouet pour valider la chaîne de données

### Prétraitement (A)
- [x] 🔴 `preprocessing.py` : redimensionnement + débruitage
- [x] 🔴 `preprocessing.py` : CLAHE sur le canal L (Lab)
- [ ] 🟡 Comparer gaussien, bilatéral et Non-Local Means sur une image bruitée
- [x] 🔴 Produire la figure **avant/après CLAHE** (image sombre + contre-jour) pour le rapport

### Landmarks et caractéristiques (A)
- [x] 🔴 `landmarks.py` : MediaPipe Face Landmarker (API Tasks, mode vidéo), points en pixels ; modèle téléchargé
- [x] 🔴 Vérifier les indices des yeux et de la bouche en les dessinant sur une vraie image (contours affichés par l'interface en webcam)
- [x] 🔴 `features.py` : fonction `eye_aspect_ratio`
- [x] 🔴 `features.py` : fonction `mouth_aspect_ratio`
- [x] 🔴 `tests/test_features.py` : tests unitaires avec des points synthétiques
- [x] 🔴 Gérer le cas « aucun visage détecté » (retour `None`, tests sans visage synthétiques)

### Prototype et mesures (A + C)
- [x] 🔴 **C** : boucle d'acquisition webcam/fichier et affichage avec UI intégrée ; un essai webcam réel reste nécessaire
- [x] 🔴 **A** : vérifier les valeurs EAR en direct pendant le parcours guidé ; tracer les histogrammes seulement si un jeu d'images/vidéos est disponible
- [x] 🔴 **A** : définir un seuil EAR initial dans `configs/config.yaml` (à valider sur vidéos)
- [x] 🔴 **C** : créer `configs/config.yaml` avec les clés du pipeline et les paramètres partagés

### Essais webcam guidés (C pilote, Tous testent)
- [x] 🔴 **C** : intégrer six consignes live et enregistrer un résultat `PASS` / `FAIL` / `skipped` par exercice
- [x] 🔴 **C** : ne sauvegarder aucune image ou vidéo pendant le parcours guidé
- [x] 🔴 **Tous** : lancer le parcours en mode EAR et CNN et enregistrer les résultats
- [x] 🔴 **Tous** : refaire un parcours EAR complet et répéter l'exercice « tête tournée » en CNN (refait, fonctionne)
- [ ] 🟡 **Tous** : répéter avec lunettes ou éclairage faible si ces conditions sont faciles à tester

**Résultats live du 17 novembre 2026 :** premier essai CNN à `5/6 PASS` (`head_turn` en `FAIL`) et premier essai EAR partiel, puis parcours EAR et CNN refaits : tout fonctionne. Le pitch est corrigé : en visage frontal le journal donne yaw ≈ 0,5° et pitch ≈ -4°. FPS mesuré : 50 à 75.

### ✔ Critère de sortie du jalon 1
- [x] La démo EAR/MAR tourne en direct à 15 FPS ou plus (50 à 75 FPS mesurés)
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
- [x] EAR sur MRL : non applicable, ces données sont des yeux recadrés sans visage/landmarks
- [x] 🔴 **A + B** : comparer le comportement EAR/CNN en lançant le parcours live guidé dans les deux modes ; vidéos annotées facultatives pour une comparaison quantitative
- [ ] 🟢 **A + B** : balayage de seuil, métriques/ROC EAR et tableau chiffré sur vidéos annotées si une évaluation événementielle est demandée

### Analyse des échecs (A + B)
- [ ] 🟢 **A** : analyser des faux positifs/négatifs EAR sur vidéos si des annotations sont disponibles ; sinon noter les erreurs observées pendant les essais live
- [x] 🔴 **B** : sauvegarder 10 à 20 faux positifs et faux négatifs du CNN sur MRL
- [ ] 🔴 **A** : relever les causes d'erreur EAR observées en live ; l'analyse quantitative frame par frame reste facultative
- [ ] 🟡 **A** : rédiger les observations EAR ; **B** : compléter l'analyse CNN à partir des figures MRL

### Somnolence temporelle et alerte (C, avec A pour les seuils)
- [x] 🔴 **C** : `state_machine.py` : lissage, hystérésis et durées minimales
- [x] 🔴 **C** : chronomètre de fermeture continue, alerte somnolence à 2 s (tests synthétiques)
- [x] 🔴 **C + A** : séquences synthétiques vérifiant qu'un clignement bref ne déclenche pas l'alerte
- [x] 🔴 **C** : tests de machine à états (fermeture prolongée, distraction, visage perdu)
- [x] 🔴 **A + C** : mesurer et afficher fréquence/durée moyenne des clignements sur 60 s (seuils de durée à valider sur vidéo)
- [x] 🔴 **A + C** : ajouter un compteur glissant de bâillements confirmés par minute ; détection MAR/durée implémentée
- [ ] 🔴 **A + C** : vérifier le seuil MAR pendant les essais live ; vidéos de bâillement annotées facultatives
- [x] 🔴 **C** : `alarm.py` : son non bloquant avec `pygame.mixer` ; écoute et validation sur poste réel à faire
- [x] 🔴 **C** : `ui.py` : état, couleurs, EAR, MAR, pose, PERCLOS et FPS ; lisibilité webcam à vérifier

### Intégration CNN (B + C)
- [x] 🔴 **B** : recadrage des yeux et prédiction CNN implémentés
- [x] 🔴 **C** : modes `ear`, `cnn` et `both` intégrés au pipeline et à `main.py`
- [ ] 🟡 **C** : comparer les FPS end-to-end en modes EAR et CNN (webcam/vidéos requises)

### Poursuite du travail (Tous)
- [x] 🔴 **C** : remplacer le protocole de tournage obligatoire par un parcours live guidé, documenté dans `docs/scenarios_tournage.md`
- [x] 🔴 **Tous** : exécuter le parcours guidé en EAR et CNN ; vidéos et annotations restent facultatives, seulement si des métriques événementielles sont exigées

### Rapport au fil de l'eau (Tous)
- [x] 🟡 Rédiger la première version de la méthodologie CNN et des définitions d'évaluation ; compléter la méthodologie système après validation vidéo

### ✔ Critère de sortie du jalon 2
- [x] Modèle CNN sauvegardé dans `models/`
- [x] Comparaison EAR/CNN issue des parcours webcam (résultats fonctionnels, pas des métriques scientifiques)
- [x] Matrices de confusion, ROC et courbes d'apprentissage CNN exportées dans `reports/figures/`
- [x] Alerte de somnolence à 2 s fonctionnelle en direct, avec son et état affiché
- [x] Vidéos maison annotées retirées des prérequis ; protocole live guidé disponible

---

## 📅 Semaines 5-6 : Jalon 3 (distraction, fusion temporelle, démo, rapport)

### Pose de la tête et distraction (A + C)
- [x] 🔴 **A** : `features.py` : `head_pose` avec `solvePnP`, angles yaw/pitch/roll et convention de signe documentée
- [x] 🔴 **A** : vérifier les angles en bougeant réellement la tête face à la caméra (pitch corrigé : yaw ≈ 0,5° et pitch ≈ -4° en visage frontal)
- [ ] 🔴 **A** : ajuster les seuils yaw/pitch à partir des essais live (points de départ : |yaw| ≈ 30°, pitch ≈ -20°) ; le tracé sur vidéo est facultatif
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
- [x] 🔴 **C** : mesurer les FPS moyens du système complet pendant un essai webcam (50 à 75 FPS)
- [x] 🔴 **C** : définir événement détecté, fausse alerte et délai avant les mesures (`docs/definitions_evaluation.md`)
- [ ] 🔴 **A** : observer la robustesse en éclairage/lunettes/mouvements lors des essais live ; ne pas présenter ces observations comme une mesure quantitative
- [x] 🔴 **B** : comparer EAR et CNN **dans le système complet** en lançant le même parcours séparément dans chaque mode
- [ ] 🟡 **B** : évaluer un sous-ensemble de **NTHU-DDD** si l'accès est obtenu
- [ ] 🔴 **A + B + C** : compiler les résultats `PASS` / `FAIL` par exercice et par mode après les essais webcam

### Qualité du code (Tous, chacun sur ses modules)
- [x] 🔴 Passer `black` / `flake8` (outils absents du venv lors de la dernière vérification)
- [x] 🔴 Docstrings et commentaires sur chaque fonction publique
- [x] 🔴 **C** : vérifier et figer `requirements.txt` (`pip freeze`)
- [ ] 🔴 **A** : tester l'installation sur une machine propre
- [ ] 🔴 **B** : vérifier que `python main.py --source 0 --guided-test` marche depuis un clone neuf (essai webcam réel requis)
- [ ] 🟡 **B** : nettoyer les notebooks (ordre d'exécution, sorties conservées)

### Rapport (C assemble, chacun rédige sa partie, tous relisent)
- [ ] 🔴 **C** : introduction (contexte, choix du sujet, objectifs, **avertissement prototype**) et schéma du pipeline
- [ ] 🔴 **A** : compléter la méthodologie du prétraitement, EAR/MAR, clignements, pose et PERCLOS ; ajouter résultats réels CLAHE/robustesse
- [x] 🔴 **B** : première méthodologie des données et du CNN avec résultats, courbes, matrices de confusion et ROC (`docs/methodologie_cnn.md`)
- [x] 🔴 **C** : rédiger la méthodologie de fusion temporelle (états, priorités, seuils initiaux ; validation vidéo encore à faire, `docs/methodologie_fusion.md`)
- [ ] 🔴 **A + B** : analyse des cas d'échec
- [ ] 🔴 **C** : résultats du système complet (tableau live par exercice, FPS), conclusion, **limites du système** (prototype indicatif, caméra infrarouge, vibrations, embarqué) et **tableau des contributions individuelles**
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
- [ ] 🔴 **C** : répéter le parcours guidé en démonstration (normal, clignements, yeux fermés, coup d'œil bref, tête tournée, regard vers le bas) ; lancer séparément les modes EAR et CNN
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
- si l'accès à un jeu de données tarde, ne bloquez pas : MRL, les tests automatiques et le parcours webcam guidé suffisent pour avancer.