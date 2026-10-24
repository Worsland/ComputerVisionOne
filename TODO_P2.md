# ✅ TODO P2 : données, deep learning, interface et évaluation

**Nom : ____________** · Voir `README_P2.md` pour le détail, le contrat d'interface et les règles Git.

**Priorité :** 🔴 indispensable · 🟡 important · 🟢 bonus · **🔀 = point de fusion** avec l'autre personne (voir le README, section 6).
Cochez au fur et à mesure (`- [x]`).

> ⚠️ Prototype d'aide à la prévention : ne remplace pas un dispositif de sécurité automobile certifié.

**Vos fichiers :** `config.yaml` (sections cnn, ui, alarm), `cnn_model.py`, `train_cnn.py`, `eye_classifier.py`, `evaluate.py`, `export_frame_scores.py`, `evaluate_events.py`, `ui.py`, `alarm.py`, `tools/mock_results.py`, notebooks `01` et `03`.
**Pas les fichiers de P1** (`contract.py`, preprocessing, landmarks, features, state_machine, pipeline, main).

---

## 📌 Suivi d'avancement (mis à jour au fil de la conversation)

**Dernière mise à jour : 24 octobre 2026 (interface P2 écrite : eye_classifier, ui, alarm, mocks)**

- **Fait :** MRL téléchargé (84 898 images, 37 sujets). Split par sujet refait avec tirage optimisé : 25 / 7 / 5 sujets (train / val / test), 69 / 16 / 15 % des images, lunettes à 28 % dans les trois, fermés à 46 / 61 / 50 %.
- **Constats sur les images :** yeux **recadrés**, niveaux de gris, carrés de 67 à 88 px de côté ; `closed = 1` correspond bien à l'œil fermé (`CLOSED_VALUE = 0` confirmé). Conséquence : l'EAR ne peut pas être calculé sur les images MRL (MediaPipe veut un visage entier), la comparaison EAR/CNN se fait sur les vidéos maison.
- **CNN jouet :** 39 809 paramètres, 5 000 images train / 2 000 val, 3 époques : val_accuracy 85,7 % (ligne de base « toujours fermé » : environ 61 %). Chaîne de données validée, ce n'est pas un résultat pour le rapport.
- **Capteurs vérifiés :** capteur 3 dans le train (1 643 images), absent de la validation, 1 121 images en test ; lunettes à 28,1 / 28,3 / 28,3 %. Split validé.
- **CNN entraîné (`train_cnn.py`) :** 20 à 21 époques avec early stopping. Avec augmentation : meilleure époque 15, val_accuracy 95,9 %, AUC 0,993, précision 97,0 %, rappel 96,3 %, val_loss 0,105. Sans augmentation (lecture des courbes) : val_loss ≈ 0,13, val_accuracy ≈ 95,5 % (chiffres exacts dans `reports/data/history.csv`). L'augmentation aide un peu, surtout sur la loss ; le modèle de référence est la variante `_aug`.
- **Test MRL (5 sujets, 12 499 images, seuil 0,5) :** avec augmentation (`eye_cnn.keras`) accuracy 94,0 %, précision 97,9 %, rappel 90,0 %, F1 93,8 %, AUC 0,993, 12,5 ms/image ; sans augmentation accuracy 92,6 %, rappel 88,1 %, F1 92,3 %, AUC 0,986, 15,1 ms/image. L'augmentation améliore tous les chiffres. Les écarts de temps entre les deux modèles sont du bruit de mesure (même architecture).
- **Où sont les erreurs :** lunettes = 82 % des erreurs (accuracy 82,5 % avec, 98,5 % sans ; rappel 80,1 % avec) ; capteur 1 = accuracy 92,3 %, capteurs 2 et 3 = 99,8 %. Erreurs sûres d'elles concentrées sur 3 sujets (s0030, s0014, s0006).
- **Fichiers écrits (24 oct.) :** `src/contract.py` et `configs/config.yaml` (propositions pour P1), `src/eye_classifier.py` (version réelle, pas de stub), `src/ui.py`, `src/alarm.py`, `tools/mock_results.py` (8 scénarios), `tests/test_p2.py` (4 tests pytest qui passent). Rendu de `ui.py` vérifié sur images factices ; `crop_eyes` vérifié sur landmarks synthétiques.
- **En cours :** copier `splits.csv` dans `reports/data/mrl_splits.csv` ; relancer `evaluate.py` (détail par sujet) ; lancer `python src/eye_classifier.py` et `python tools/mock_results.py` chez vous ; faire valider `contract.py` et `config.yaml` par P1.
- **Ensuite :** `tools/check_annotations.py`, script des 11 scénarios, `export_frame_scores.py`, première version de `evaluate_events.py` ; M0 avec P1 (`python main.py --source 0` avec `ui.draw`).
- **À me communiquer pour mettre à jour :** le tableau « par sujet » de `evaluate.py`, la sortie de `python src/eye_classifier.py` (P(fermé) moyenne ouverts / fermés), et la réponse de P1 sur le contrat.

---

## 🚀 Avant la semaine 1

- [ ] 🔴 Python 3.10+, venv, dépendances (dont `tensorflow`, `pygame`), webcam OpenCV vérifiée
- [ ] 🔴 Lire avec P1 la section 3 du README (contrat) et la valider ensemble (proposition prête : `src/contract.py` + `configs/config.yaml`, à faire valider par P1)
- [ ] 🔴 **Lancer les demandes d'accès** : YawDD, NTHU-DDD, compte Kaggle (State Farm)
- [ ] 🟡 Noter la date de la soutenance dès qu'elle est communiquée

---

## 📅 Semaine 1 : vers 🔀 M0 (contrat figé)

### Données
- [x] 🔴 Télécharger **MRL Eye Dataset** (dans `data/raw/mrl/mrlEyes_2018_01/sXXXX/`, un dossier par sujet)
- [x] 🔴 `src/make_splits.py` : parcourt `data/raw/mrl`, sujet = nom du dossier, lit l'état de l'œil dans le nom de fichier, écrit `data/processed/splits.csv`
- [x] 🔴 **Vérifier à l'œil le sens de `closed`** : confirmé, 5e champ à 0 = fermé, `CLOSED_VALUE = 0` conservé
- [x] 🔴 **Vérifier si les images sont des yeux recadrés ou des visages** : yeux recadrés, gris, 1 canal, 67 à 88 px ; l'EAR n'est donc pas calculable sur MRL
- [x] 🔴 Script de **split par sujet** 70/15/15, sans sujet partagé (garde-fou `assert` dans le script) : 84 898 images, 37 sujets, répartis en 25 (train), 7 (val) et 5 (test), soit 69 / 16 / 15 % des images
- [x] 🔴 Sauvegarder les listes de fichiers dans `data/processed/` (`train_files.txt`, `val_files.txt`, `test_files.txt`) : vérifier leur présence avec `dir data\processed`
- [ ] 🟡 Noter pour le rapport : validation à 7 sujets et test à 5 seulement, validation à 61 % de fermés (46 % en train, 50 % en test) ; les chiffres auront de la variance, privilégier F1, AUC et rappel plutôt que l'accuracy seule
- [ ] 🟡 Copier `splits.csv` dans `reports/data/mrl_splits.csv` (suivi par Git, split reproductible)
- [x] 🔴 Explorer (notebook `01`), partie chiffrée : classes équilibrées (50,6 % ouverts / 49,4 % fermés), 382 à 10 257 images par sujet, répartition lunettes / éclairage / capteur
- [x] 🔴 Explorer (notebook `01`), partie visuelle : figure `reports/figures/mrl_exemples.png` (ouvert/fermé) et tailles d'image
- [x] 🔴 **Refaire le split avec un tirage optimisé** (train passé de 50 à 69 % des images, lunettes à 28 % partout), listes réexportées
- [x] 🔴 **Vérifier les capteurs** : capteur 3 présent dans le train (1 643 images), absent de la validation, 1 121 images en test ; lunettes à 28 % dans les trois splits. Split validé, pas de pénalité à ajouter
- [x] 🟡 Noter pour le rapport : capteur 3 = 2,8 % du train mais 9 % du test, absent de la validation ; métriques du test par capteur : le capteur 3 est parfaitement géré (accuracy 99,8 %, rappel 100 %), mais il ne représente sans doute qu'un ou deux sujets : ne pas sur-interpréter
- [ ] 🟡 Noter pour le rapport : le test (94,0 %, rappel 90,0 %) est moins bon que la validation (95,9 %, rappel 96,3 %) ; avec 5 sujets de test, les chiffres dépendent beaucoup des personnes (erreurs concentrées sur s0030, s0014, s0006). Les erreurs sont **systématiques par personne** (même visage, mêmes lunettes, p proche de 0 ou 1 sur des images consécutives) : le lissage temporel ne les corrigera pas
- [ ] 🟡 Noter pour le rapport : MRL = yeux recadrés (capteurs proches de l'infrarouge), webcam = lumière visible ; écart de domaine à mesurer sur les frames des vidéos maison (question 7 du jury)
- [ ] 🟡 Noter pour le rapport : la proportion de fermés varie énormément d'un sujet à l'autre (de 2 % à 100 %) ; le split par sujet évite que le CNN en profite
- [ ] 🟡 Télécharger YawDD ; 🟡 NTHU-DDD (plan B : MRL + vidéos maison) ; 🟢 State Farm
- [x] 🟡 Premier CNN jouet sur un sous-ensemble : 39 809 paramètres, val_accuracy 85,7 % après 3 époques (`src/toy_cnn.py`)

### Stubs et interface
- [x] 🔴 `eye_classifier.py` avec les bonnes signatures, poussé avant M0 (version réelle déjà écrite, donc pas de stub constant ; P1 doit l'importer seulement en mode `cnn`/`both`)
- [x] 🔴 `tools/mock_results.py` : séquences factices (clignement, 3 s fermés, bâillement, |yaw| 40° pendant 3 s, coup d'œil de 0,8 s, + regard bas et visage perdu) ; `python tools/mock_results.py --check` vérifie les états attendus
- [x] 🔴 `ui.py` v0 : `draw(frame, result)` affiche l'état, EAR, MAR, FPS
- [x] 🔴 `alarm.py` : sons générés avec `numpy` + `pygame.mixer`, non bloquant, `min_gap_s` respecté (muet sans carte son, sans planter)
- [ ] 🔴 Écouter les deux sons (`python src/alarm.py`) et régler `alarm.volume` ; valider `ui.py` et `alarm.py` avec P1 sur la vraie démo (lisibilité, panneau qui peut masquer le visage)

### Vidéos maison
- [ ] 🔴 Écrire le script des **11 scénarios** (README principal, section 5)
- [ ] 🔴 `tools/check_annotations.py` : vérifie le format du CSV (`debut_s,fin_s,type`, types autorisés)
- [ ] 🔀 **M0** : `python main.py --source 0` affiche la fenêtre avec votre `ui.draw`, `pytest` passe

---

## 📅 Semaine 2 : vers 🔀 M1

- [x] 🔴 `ui.py` v1 : boîte verte/rouge, contours yeux et bouche, jauges EAR/MAR, durée de fermeture, FPS (déjà dans `ui.py`)
- [x] 🔴 Bandeau d'alerte clignotant + mention « Prototype d'aide à la prévention » (accents retirés à l'affichage : les polices OpenCV ne les gèrent pas)
- [x] 🔴 Tester `ui.draw` et `Alarm.update` avec `mock_results` (`pytest tests/test_p2.py` : 4 tests)
- [ ] 🟡 `evaluate_events.py` : première version avec tests sur séquences synthétiques
- [ ] 🔴 Premières vidéos de test (3 vidéos d'environ 1 min) avec P1
- [ ] 🔀 **M1** : démo à 15 FPS ou plus, alerte à 2 s avec son

---

## 📅 Semaines 3-4 : vers 🔀 M2

### CNN
- [x] 🔴 MRL en niveaux de gris, 32×32, normalisé (`preprocess` dans `cnn_model.py`, partagé avec la démo)
- [x] 🔴 `cnn_model.py` : 3 blocs Conv + MaxPool, Dropout, Dense sigmoïde ; 39 809 paramètres
- [x] 🔴 `train_cnn.py` : Adam, early stopping (patience 5), class_weight, meilleur modèle sauvegardé dans `models/`
- [x] 🔴 Courbes loss et accuracy (train/validation) : `reports/figures/cnn_curves.png` et `cnn_curves_aug.png`
- [x] 🟡 Augmentation (rotation, luminosité, contraste ; pas de flou) avec/sans : 2 variantes consignées dans `reports/data/history*.csv` ; une 3e (avec flou) possible si le temps le permet
- [ ] 🟢 Transfert d'apprentissage léger (MobileNet)

### Évaluation du classifieur
- [x] 🔴 `evaluate.py` : accuracy, précision, rappel, F1 sur le **test MRL** (94,0 % / 97,9 % / 90,0 % / 93,8 %)
- [x] 🔴 Matrice de confusion et ROC/AUC du CNN, temps d'inférence par image (AUC 0,993 ; 12,5 ms/image, une image à la fois)
- [ ] 🔴 `eye_classifier.py` réel : `crop_eyes` (depuis les landmarks) et `EyeCNN.closed_prob`, poussé dès qu'il fonctionne (écrit ; reste à valider sur de vrais landmarks et à régler `cnn.crop_scale` en comparant les recadrages avec `mrl_exemples.png`)

### Vidéos et comparaison EAR / CNN
- [ ] 🔴 Filmer les vidéos définitives avec P1 et les **annoter** (CSV commun) ; valider avec `check_annotations.py`
- [ ] 🔴 `export_frame_scores.py` : `Pipeline(mode="both")` sur chaque vidéo, écrit `frame_scores.csv`
- [ ] 🔴 Balayage du seuil EAR sur la **validation (vidéos de p1)**, métriques sur le **test (vidéos de p2)**, puis **inversion** ; ajouter les volontaires extérieurs si possible
- [ ] 🔴 Matrices de confusion et ROC superposées EAR / CNN, **tableau comparatif** (accuracy, rappel, F1, ms/image)
- [ ] 🔴 Évaluer aussi le CNN sur les frames de visages et expliquer l'écart éventuel avec le test MRL
- [x] 🔴 Analyse des échecs CNN, partie MRL : grille `reports/figures/erreurs_eye_cnn_test.png` (10 FP et 10 FN les plus confiants) ; causes : cadres de lunettes sur la paupière, reflets infrarouges sombres, yeux très étroits
- [ ] 🔴 **Analyse des échecs CNN**, partie vidéos maison : 10 à 20 faux positifs et faux négatifs sur les frames, causes, 1 paragraphe
- [ ] 🟡 Comparer les FPS en modes `ear` et `cnn`
- [ ] 🟡 Rédiger la méthodologie de votre bloc (données, CNN)
- [ ] 🔀 **M2** : `--mode cnn` fonctionne, l'export tourne sur une vidéo annotée

---

## 📅 Semaines 5-6 : vers 🔀 M3 puis 🔀 M4

### Interface complète
- [x] 🔴 `ui.py` : boîte verte (normal), rouge (somnolence), orange (distraction), grise (visage perdu)
- [x] 🔴 Affichage yaw, pitch, PERCLOS, EAR, MAR, durée de fermeture, FPS
- [x] 🔴 Bandeau clignotant selon l'état ; son distinct pour la distraction (grave, un bip, contre aigu, deux bips)
- [ ] 🔴 Touches `q`, `m`, `c` : convenir avec P1 de qui lit les touches (proposé : `main.py`, voir `contract.KEYS`)
- [ ] 🟢 Journal des événements (CSV horodaté) ; 🟢 version Streamlit

### Évaluation du système complet
- [ ] 🔴 `evaluate_events.py` terminé : rappel, précision, **F1 événementiel**, **fausses alertes par minute**, **délai de détection**, FPS, par scénario et par type
- [ ] 🔴 Écrire dans le rapport les définitions (événement détecté, fausse alerte, délai) **avant** de calculer
- [ ] 🔴 Évaluer en modes `ear` et `cnn` : alertes manquées et fausses alarmes selon le mode
- [ ] 🔴 **Robustesse** : lunettes, faible luminosité, mouvements de tête, **avec et sans CLAHE**, flou/assombrissement artificiels (`degrade()` de P1)
- [ ] 🟡 Sous-ensemble **NTHU-DDD** si accessible
- [ ] 🟢 CNN **State Farm** (split par conducteur via `driver_imgs_list.csv`), seulement si les résultats sont convaincants
- [ ] 🔴 Tableau de résultats par scénario compilé avec P1
- [ ] 🔀 **M3** : scénarios 6, 7, 8 comme prévu, tableau d'événements produit

### Qualité et gel
- [ ] 🔴 `black` / `flake8`, docstrings sur chaque fonction publique
- [ ] 🟡 Notebooks nettoyés (ordre d'exécution, sorties conservées)
- [ ] 🔴 Vérifier que le modèle `eye_cnn.keras` est inclus ou téléchargeable
- [ ] 🔀 **M4** : gel du code

### Rapport (vous fournissez à P1)
- [ ] 🔴 Données : MRL, vidéos maison, split par sujet, **limite des 2 sujets**
- [ ] 🔴 CNN : architecture, entraînement, courbes, matrices de confusion, ROC
- [ ] 🔴 Comparaison EAR/CNN avec le protocole expliqué, analyse des échecs CNN
- [ ] 🔴 Système complet : définitions, tableau par scénario, FPS ; robustesse
- [ ] 🔴 Figures exportées dans `reports/figures/`

### Soutenance (vous assemblez les diapositives)
- [ ] 🔴 Vos diapositives : CNN (2), résultats et comparaison (2), démo et limites (2) = **6 min**
- [ ] 🔴 Assembler le PDF final avec les diapositives de P1
- [ ] 🔴 Maîtriser aussi la géométrie et la machine à états (questions individuelles)
- [ ] 🔴 **Script de démo de 5 min** : normal, clignement, yeux fermés, bâillement, tête baissée, tête tournée, regard vers le bas, rétroviseur sans alerte, bascule EAR/CNN
- [ ] 🔴 **Vidéo de secours** de la démo
- [ ] 🔴 Deux répétitions chronométrées avec P1 (20 min)
- [ ] 🔴 Démo : vous jouez le conducteur, P1 pilote
- [ ] 🟡 Tester sur l'ordinateur de présentation

---

## ❓ Questions du jury que vous devez savoir traiter

1. Pourquoi l'EAR et pas seulement le CNN (et inversement) ?
2. Comment avez-vous évité la fuite de données entre train et test ?
3. Comment avez-vous comparé EAR et CNN sur un même jeu, et avec combien de sujets ?
4. Pourquoi le rappel est-il plus important que la précision ici ? Pourquoi les fausses alertes comptent-elles quand même ?
5. Comment avez-vous mesuré le délai de détection et le taux de fausses alertes ?
6. Que se passe-t-il avec des lunettes de soleil ? Dans le noir total ?
7. Pourquoi votre CNN, entraîné sur MRL, marche-t-il (ou non) sur une webcam ?
8. Limites pour un vrai véhicule ? Pourquoi le système n'est-il pas certifié ?

---

## 🧭 Si vous prenez du retard (à 2, soyez réalistes)

Ordre de sacrifice, commun aux deux :

1. 🟢 Tout ce qui est bonus : Streamlit, journal CSV, transfert d'apprentissage, CNN téléphone (State Farm), regard par l'iris.
2. 🟡 Calibration, PERCLOS, hochements de tête, comparaison de filtres de prétraitement.
3. 🟡 Évaluation sur NTHU-DDD (si l'accès est compliqué).
4. **Ne jamais sacrifier :** EAR + CNN entraîné + comparaison chiffrée + machine à états à 2 s + distraction par pose de la tête (version simple yaw/pitch) + trois états + interface + rapport.

Si l'un des deux est bloqué, **prévenez l'autre tout de suite** : c'est lui qui peut absorber une tâche (voir la section « Si un troisième membre revient » pour les tâches les plus faciles à transférer).

**Goulot propre à P2 :** P1 attend `eye_classifier.py` (même stub) dès M0, puis une version réelle à M2 pour `--mode cnn`. Les vidéos annotées sont indispensables aux deux : ne les repoussez pas.