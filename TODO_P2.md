# ✅ TODO P2 : données, deep learning, interface et évaluation

**Nom : ____________** · Voir `README_P2.md` pour le détail, le contrat d'interface et les règles Git.

**Priorité :** 🔴 indispensable · 🟡 important · 🟢 bonus · **🔀 = point de fusion** avec l'autre personne (voir le README, section 6).
Cochez au fur et à mesure (`- [x]`).

> ⚠️ Prototype d'aide à la prévention : ne remplace pas un dispositif de sécurité automobile certifié.

**Vos fichiers :** `config.yaml` (sections cnn, ui, alarm), `cnn_model.py`, `train_cnn.py`, `eye_classifier.py`, `evaluate.py`, `export_frame_scores.py`, `evaluate_events.py`, `ui.py`, `alarm.py`, `tools/mock_results.py`, notebooks `01` et `03`.
**Pas les fichiers de P1** (`contract.py`, preprocessing, landmarks, features, state_machine, pipeline, main).

---

## 📌 Suivi d'avancement (mis à jour au fil de la conversation)

**Dernière mise à jour : 13 décembre 2026 (code formaté black, requirements figé, 96 tests passent, pipeline mock complet validé)**

- **Fait :** MRL téléchargé (84 898 images, 37 sujets). Split par sujet refait avec tirage optimisé : 25 / 7 / 5 sujets (train / val / test), 69 / 16 / 15 % des images, lunettes à 28 % dans les trois, fermés à 46 / 61 / 50 %.
- **Constats sur les images :** yeux **recadrés**, niveaux de gris, carrés de 67 à 88 px de côté ; `closed = 1` correspond bien à l'œil fermé (`CLOSED_VALUE = 0` confirmé). Conséquence : l'EAR ne peut pas être calculé sur les images MRL (MediaPipe veut un visage entier) ; une comparaison fonctionnelle EAR/CNN peut se faire avec le parcours webcam guidé.
- **CNN jouet :** 39 809 paramètres, 5 000 images train / 2 000 val, 3 époques : val_accuracy 85,7 % (ligne de base « toujours fermé » : environ 61 %). Chaîne de données validée, ce n'est pas un résultat pour le rapport.
- **Capteurs vérifiés :** capteur 3 dans le train (1 643 images), absent de la validation, 1 121 images en test ; lunettes à 28,1 / 28,3 / 28,3 %. Split validé.
- **CNN entraîné (`train_cnn.py`) :** 20 à 21 époques avec early stopping. Avec augmentation : meilleure époque 15, val_accuracy 95,9 %, AUC 0,993, précision 97,0 %, rappel 96,3 %, val_loss 0,105. Le seuil 0,37784636 a été sélectionné sur la validation pour viser 97 % de rappel ; aucune sélection n'a été faite sur le test.
- **Test MRL calibré (5 sujets, 12 499 images, seuil 0,37784636) :** accuracy 94,46 %, précision 97,21 %, rappel 91,64 %, F1 94,34 %, AUC 0,9929 ; TN=6028, FP=166, FN=527, TP=5778. À seuil 0,5, le rappel de test était 89,96 %. Les métriques sont enregistrées dans `reports/data/eval_eye_cnn_test.json`.
- **Validation MRL au seuil 0,5 :** accuracy 95,93 %, précision 97,04 %, rappel 96,30 %, F1 96,67 %, AUC 0,9938. Au seuil calibré, le rappel validation est 97,00 % et la précision 96,32 %. La sélection du seuil a été faite uniquement sur la validation.
- **Où sont les erreurs :** les erreurs MRL restent variables selon le sujet et les lunettes ; l'analyse visuelle des exemples d'échecs est dans `reports/figures/erreurs_eye_cnn_test.png`. Ne pas extrapoler ces résultats à une webcam : MRL contient des yeux recadrés, l'essai webcam reste à faire.
- **Fichiers écrits :** modèle `models/eye_cnn.keras`, détecteur MediaPipe et téléchargement, pipeline, boucle principale, parcours live guidé, machine à états, journal CSV optionnel, exports et évaluation événementielle. `docs/definitions_evaluation.md` documente les métriques et `docs/scenarios_tournage.md` le protocole live.
- **Confirmé :** `tools/mock_results.py --check` (8 scénarios OK) ; export des scores factices (8 séquences, 564 frames) et évaluation événementielle `--mock` (rappel/precision/F1=1, 0 fausse alerte, délais conformes aux scénarios) ; suite complète pytest : 96 tests passés. Le détecteur MediaPipe renvoie `None` sur une frame noire synthétique.
- **Essais live du 17 novembre :** premier essai CNN à 5/6 `PASS` (`head_turn` en `FAIL`) et premier essai EAR partiel ; parcours EAR et CNN ensuite refaits, tout fonctionne. Pitch corrigé (yaw ≈ 0,5° et pitch ≈ -4° en visage frontal). FPS mesuré : 50 à 75. Fichiers : `reports/data/test_live_cnn.csv`, `test_live_ear.csv`, `events_live_cnn.csv`, `events_live_ear.csv`.
- **Encore à vérifier en live :** alarme (écoute des sons) et lisibilité de l'interface sur l'ordinateur de présentation. Les vidéos annotées restent facultatives, utiles uniquement pour les métriques événementielles quantitatives. La touche `c` n'active pas encore la calibration interactive.
- **Fait sans vidéo :** compteur glissant des bâillements confirmés ajouté à l'interface ; méthodologie de fusion temporelle documentée dans `docs/methodologie_fusion.md`.
- **Mesure des clignements :** fréquence sur 60 s et durée moyenne des fermetures brèves ajoutées à l'interface ; limites temporelles et précision liée au FPS/lissage restent à valider sur vidéo.
- **À faire sans vidéo :** revue croisée des définitions, contrat et configuration ; finir les vérifications de qualité/docstrings. Les accès YawDD/NTHU-DDD/Kaggle dépendent de démarches utilisateur.

---

## 🚀 Avant la semaine 1

- [x] 🔴 Python 3.10+, venv, dépendances installées ; webcam OpenCV vérifiée
- [x] 🔴 Contrat et configuration partagés présents dans `src/contract.py` et `configs/config.yaml` (tests automatiques passés)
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
- [x] 🟡 Noter pour le rapport : validation à 7 sujets et test à 5 seulement, validation à 61 % de fermés (46 % en train, 50 % en test) ; les chiffres auront de la variance, privilégier F1, AUC et rappel plutôt que l'accuracy seule
- [x] 🟡 Copier `splits.csv` dans `reports/data/mrl_splits.csv` (copie présente ; non ajoutée à l'index Git)
- [x] 🔴 Explorer (notebook `01`), partie chiffrée : classes équilibrées (50,6 % ouverts / 49,4 % fermés), 382 à 10 257 images par sujet, répartition lunettes / éclairage / capteur
- [x] 🔴 Explorer (notebook `01`), partie visuelle : figure `reports/figures/mrl_exemples.png` (ouvert/fermé) et tailles d'image
- [x] 🔴 **Refaire le split avec un tirage optimisé** (train passé de 50 à 69 % des images, lunettes à 28 % partout), listes réexportées
- [x] 🔴 **Vérifier les capteurs** : capteur 3 présent dans le train (1 643 images), absent de la validation, 1 121 images en test ; lunettes à 28 % dans les trois splits. Split validé, pas de pénalité à ajouter
- [x] 🟡 Noter pour le rapport : capteur 3 = 2,8 % du train mais 9 % du test, absent de la validation ; métriques du test par capteur : le capteur 3 est parfaitement géré (accuracy 99,8 %, rappel 100 %), mais il ne représente sans doute qu'un ou deux sujets : ne pas sur-interpréter
- [x] 🟡 Noter pour le rapport : au seuil calibré, le test (94,46 %, rappel 91,64 %) est moins bon que la validation (95,89 %, rappel 97,00 %) ; avec 5 sujets de test, les chiffres dépendent beaucoup des personnes. Les erreurs peuvent être systématiques par personne et le lissage temporel ne les corrigera pas nécessairement.
- [x] 🟡 Noter pour le rapport : MRL = yeux recadrés (capteurs proches de l'infrarouge), webcam = lumière visible ; l'écart de domaine reste à observer lors des essais live (question 7 du jury)
- [x] 🟡 Noter pour le rapport : la proportion de fermés varie énormément d'un sujet à l'autre (de 2 % à 100 %) ; le split par sujet évite que le CNN en profite
- [ ] 🟡 Télécharger YawDD ; 🟡 NTHU-DDD (plan B : MRL + parcours live) ; 🟢 State Farm
- [x] 🟡 Premier CNN jouet sur un sous-ensemble : 39 809 paramètres, val_accuracy 85,7 % après 3 époques (`src/toy_cnn.py`)

### Stubs et interface
- [x] 🔴 `eye_classifier.py` avec les bonnes signatures, poussé avant M0 (version réelle déjà écrite, donc pas de stub constant ; P1 doit l'importer seulement en mode `cnn`/`both`)
- [x] 🔴 `tools/mock_results.py` : séquences factices (clignement, 3 s fermés, bâillement, |yaw| 40° pendant 3 s, coup d'œil de 0,8 s, + regard bas et visage perdu) ; `python tools/mock_results.py --check` vérifie les états attendus
- [x] 🔴 `ui.py` v0 : `draw(frame, result)` affiche l'état, EAR, MAR, FPS
- [x] 🔴 `alarm.py` : sons générés avec `numpy` + `pygame.mixer`, non bloquant, `min_gap_s` respecté (muet sans carte son, sans planter)
- [ ] 🔴 Écouter les deux sons (`python src/alarm.py`) et régler `alarm.volume` ; valider `ui.py` et `alarm.py` avec P1 sur la vraie démo (lisibilité, panneau qui peut masquer le visage)

### Vidéos maison
- [x] 🔴 Intégrer le parcours live guidé de **six exercices**, sans enregistrement vidéo : `docs/scenarios_tournage.md`
- [x] 🔴 `tools/check_annotations.py` : vérifie le format du CSV (`debut_s,fin_s,type`, types autorisés, chevauchements, durées, séparateur « ; » d'Excel, CSV manquants)
- [ ] 🔀 **M0** : `python main.py --source 0 --guided-test` affiche la fenêtre avec `ui.draw`, `pytest` passe

---

## 📅 Semaine 2 : vers 🔀 M1

- [x] 🔴 `ui.py` v1 : boîte verte/rouge, contours yeux et bouche, jauges EAR/MAR, durée de fermeture, FPS (déjà dans `ui.py`)
- [x] 🔴 Bandeau d'alerte clignotant + mention « Prototype d'aide à la prévention » (accents retirés à l'affichage : les polices OpenCV ne les gèrent pas)
- [x] 🔴 Tester `ui.draw` et `Alarm.update` avec `mock_results` (`pytest tests/test_p2.py` : 4 tests)
- [x] 🟡 `evaluate_events.py` : première version avec tests sur séquences synthétiques (`--mock` : rappel 1,0, 0 fausse alerte, délai 2,0 s ; 3 tests pytest)
- [x] 🔴 Premiers essais webcam guidés en mode EAR et CNN avec P1
- [x] 🔀 **M1** : démo à 15 FPS ou plus (50 à 75 mesurés), alerte à 2 s avec son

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
- [x] 🔴 `evaluate.py` : accuracy, précision, rappel, F1 sur le **test MRL** au seuil calibré (94,46 % / 97,21 % / 91,64 % / 94,34 %)
- [x] 🔴 Matrice de confusion et ROC/AUC du CNN, temps d'inférence par image (AUC 0,9929 ; le temps est une mesure image par image, pas le FPS du pipeline complet)
- [x] 🔴 `eye_classifier.py` réel : `crop_eyes` et `EyeCNN.closed_prob` implémentés et testés sur MRL ; restent la validation sur des landmarks webcam et le réglage de `cnn.crop_scale`

### Parcours live et comparaison EAR / CNN
- [x] 🔴 Exécuter un parcours webcam guidé en modes EAR et CNN (premiers essais partiels, puis refaits : fonctionnent)
- [x] 🔴 Refaire le parcours EAR complet et répéter l'exercice « tête tournée » en CNN (fait) ; vidéos annotées facultatives pour une évaluation quantitative
- [ ] 🟢 `export_frame_scores.py` : l'export `--mock` est testé ; l'export réel sur vidéos annotées est facultatif pour une évaluation quantitative
- [ ] 🟢 Balayage du seuil EAR sur des vidéos annotées, uniquement si ce protocole quantitatif est demandé
- [x] 🟡 Comparer les résultats `PASS` / `FAIL` du parcours guidé entre EAR et CNN ; cela reste une comparaison fonctionnelle, pas des métriques de classification
- [ ] 🟢 Évaluer le CNN sur des frames de visages annotées et expliquer l'écart éventuel avec le test MRL
- [x] 🔴 Analyse des échecs CNN, partie MRL : grille `reports/figures/erreurs_eye_cnn_test.png` (10 FP et 10 FN les plus confiants) ; causes : cadres de lunettes sur la paupière, reflets infrarouges sombres, yeux très étroits
- [ ] 🟢 **Analyse des échecs CNN sur vidéos** : 10 à 20 faux positifs et faux négatifs, seulement si des vidéos annotées sont produites
- [ ] 🟡 Comparer les FPS en modes `ear` et `cnn`
- [ ] 🟡 Rédiger la méthodologie de votre bloc (données, CNN)
- [x] 🔀 **M2** : `--mode cnn` fonctionne et les essais guidés sont exécutés dans les deux modes

---

## 📅 Semaines 5-6 : vers 🔀 M3 puis 🔀 M4

### Interface complète
- [x] 🔴 `ui.py` : boîte verte (normal), rouge (somnolence), orange (distraction), grise (visage perdu)
- [x] 🔴 Affichage yaw, pitch, PERCLOS, EAR, MAR, durée de fermeture, FPS
- [x] 🔴 Bandeau clignotant selon l'état ; son distinct pour la distraction (grave, un bip, contre aigu, deux bips)
- [ ] 🔴 Touches `q`, `m`, `c` : `q` et `m` sont câblées dans `main.py` ; `c` reste à implémenter avec la calibration
- [x] 🟢 Journal des transitions et débuts de bâillement en CSV horodaté, option `--event-log` ; Streamlit reste bonus non réalisé

### Évaluation du système complet
- [x] 🔴 `evaluate_events.py` : rappel, précision, F1 événementiel, fausses alertes/minute et délai ; export et évaluation `--mock` vérifiés. Évaluation quantitative sur vidéos facultative.
- [x] 🔴 Définir événement détecté, fausse alerte, délai et métriques (`docs/definitions_evaluation.md`, calcul factice vérifié) ; recopier ces définitions dans le rapport final si l'évaluation vidéo est menée
- [ ] 🔴 Évaluer en modes `ear` et `cnn` : alertes manquées et fausses alarmes selon le mode
- [ ] 🔴 **Robustesse** : lunettes, faible luminosité, mouvements de tête, **avec et sans CLAHE**, flou/assombrissement artificiels (`degrade()` de P1)
- [ ] 🟡 Sous-ensemble **NTHU-DDD** si accessible
- [ ] 🟢 CNN **State Farm** (split par conducteur via `driver_imgs_list.csv`), seulement si les résultats sont convaincants
- [ ] 🔴 Tableau des résultats du parcours live par exercice compilé avec P1
- [x] 🔀 **M3** : tête tournée et regard vers le bas testés sur webcam ; tableau des événements vidéo facultatif

### Qualité et gel
- [x] 🔴 `black` / `flake8`, docstrings sur chaque fonction publique
- [ ] 🟡 Notebooks nettoyés (ordre d'exécution, sorties conservées)
- [ ] 🔴 Vérifier que le modèle `eye_cnn.keras` est inclus ou téléchargeable
- [ ] 🔀 **M4** : gel du code

### Rapport (vous fournissez à P1)
- [ ] 🔴 Données : MRL, split par sujet et limites documentés dans `docs/methodologie_cnn.md` ; ajouter les observations live après les essais
- [x] 🔴 CNN : architecture, entraînement, résultats, matrices de confusion et ROC documentés dans `docs/methodologie_cnn.md`
- [ ] 🔴 Comparaison fonctionnelle EAR/CNN avec les résultats du parcours guidé et ses limites
- [ ] 🔴 Système complet : définitions, tableau des résultats live par exercice, FPS ; observations de robustesse
- [x] 🔴 Figures CNN exportées dans `reports/figures/` ; figure CLAHE sur vraies images à produire ultérieurement

### Soutenance (vous assemblez les diapositives)
- [ ] 🔴 Vos diapositives : CNN (2), résultats et comparaison (2), démo et limites (2) = **6 min**
- [ ] 🔴 Assembler le PDF final avec les diapositives de P1
- [ ] 🔴 Maîtriser aussi la géométrie et la machine à états (questions individuelles)
- [ ] 🔴 **Démo guidée** : normal, clignements, yeux fermés, coup d'œil bref, tête tournée, regard vers le bas ; lancer EAR et CNN séparément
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

**Goulot propre à P2 :** P1 attend `eye_classifier.py` (même stub) dès M0, puis une version réelle à M2 pour `--mode cnn`. Les vidéos annotées ne sont pas un prérequis ; les essais live guidés restent à effectuer.