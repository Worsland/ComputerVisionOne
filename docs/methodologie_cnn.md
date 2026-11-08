# Méthodologie et résultats du CNN œil ouvert/fermé

## Données et protocole

L'entraînement utilise MRL Eye Dataset. Les images du dépôt sont des yeux recadrés en niveaux de gris (environ 67 à 88 pixels de côté), pas des visages complets. L'étiquette `closed = 1` désigne un œil fermé. Les images sont ramenées à 32 × 32 puis normalisées dans [0, 1].

Le découpage est réalisé par sujet, sans sujet partagé entre les sous-ensembles :

| Sous-ensemble | Sujets | Images | Part des images fermées | Part avec lunettes |
|---|---:|---:|---:|---:|
| Entraînement | 25 | 58 952 | 46,5 % | 28,3 % |
| Validation | 7 | 13 447 | 61,2 % | 28,3 % |
| Test | 5 | 12 499 | 50,4 % | 28,1 % |

Le test ne sert ni à choisir l'architecture ni à régler le seuil. Le nombre limité de sujets, particulièrement en validation et en test, rend les métriques sensibles aux personnes incluses.

## Modèle et apprentissage

Le CNN de référence comporte trois blocs convolutionnels (16, 32 et 64 filtres), suivis d'un aplatissement, d'un dropout, d'une couche dense de 64 neurones et d'une sortie sigmoïde. Il comporte 39 809 paramètres. L'entrée est une image monochrome 32 × 32 ; la sortie estime la probabilité « œil fermé ».

L'apprentissage utilise Adam (taux initial 0,001), l'entropie croisée binaire, des poids de classes, une graine fixée à 42 et un arrêt anticipé sur la perte de validation (patience 5), avec restauration des meilleurs poids. La variante augmentée applique rotations, variations de luminosité et de contraste pendant l'entraînement. Elle atteint sa meilleure perte de validation à l'époque 15 sur 20 (val_loss 0,1053) ; la variante sans augmentation atteint la sienne à l'époque 16 sur 21 (val_loss 0,1290).

## Choix du seuil et résultats

Le seuil opérationnel est choisi sur la validation uniquement : on prend le seuil le plus élevé permettant un rappel cible de 97 % pour la classe « fermé ». Sur la validation de la variante augmentée, le seuil est 0,37784636. Le prédicat utilisé est `P(fermé) > seuil`. Le seuil de 0,5 reste reporté comme référence.

| Modèle / seuil | Jeu | Accuracy | Précision fermé | Rappel fermé | F1 | AUC |
|---|---|---:|---:|---:|---:|---:|
| Avec augmentation, 0,5 | Validation | 95,93 % | 97,04 % | 96,30 % | 96,67 % | 0,9938 |
| Avec augmentation, 0,37784636 | Validation | 95,89 % | 96,32 % | 97,00 % | 96,66 % | 0,9938 |
| Avec augmentation, 0,5 | Test | 93,97 % | 97,91 % | 89,96 % | 93,77 % | 0,9929 |
| Avec augmentation, 0,37784636 | Test | 94,46 % | 97,21 % | 91,64 % | 94,34 % | 0,9929 |
| Sans augmentation, 0,5 | Test | 92,60 % | 96,98 % | 88,07 % | 92,31 % | 0,9859 |

Avec le seuil réglé sur la validation, le test donne TN=6 028, FP=166, FN=527 et TP=5 778. Le rappel dépasse 90 % sur MRL, mais ce résultat ne vaut que pour ces images et ces sujets : il ne prédit pas les performances sur une webcam.

Les temps mesurés image par image sur CPU sont de l'ordre de 11 à 15 ms selon l'exécution et le lot évalué. Ils excluent l'acquisition vidéo, MediaPipe et l'interface ; ils ne démontrent donc pas à eux seuls l'objectif de 15 FPS du système complet.

## Analyse des erreurs et limites

Sur le test de la variante augmentée au seuil 0,37784636, la précision est de 98,3 % sans lunettes contre 84,6 % avec lunettes ; le rappel est de 98,6 % contre 83,3 %. Les résultats par personne sont hétérogènes : par exemple, le rappel est de 62,8 % pour `s0006` (1 012 images), contre 98,7 % pour `s0014` (8 884 images). Le grand nombre d'images d'un même sujet ne remplace pas un plus grand nombre de sujets indépendants.

L'EAR n'est pas calculable sur les images MRL parce qu'elles ne contiennent pas le visage et les landmarks. La comparaison EAR/CNN doit donc être menée séparément sur les mêmes vidéos maison annotées. Tant que ces vidéos ne sont pas tournées et traitées par le pipeline, les résultats webcam, l'analyse des erreurs sur visages et les mesures de robustesse restent à faire.

## Artefacts reproductibles

- Split complet : `reports/data/mrl_splits.csv`.
- Historique d'entraînement : `reports/data/history.csv` et `reports/data/history_aug.csv`.
- Évaluation test : `reports/data/eval_eye_cnn_test.json` et `reports/data/eval_eye_cnn_test_par_capteur.csv`.
- Calibration sur validation : `reports/data/threshold_eye_cnn_val.csv`.
- Figures : courbes d'apprentissage, matrices de confusion, ROC et grilles d'erreurs dans `reports/figures/`.
- Modèle retenu : `models/eye_cnn.keras`.

Reproduire la calibration puis l'évaluation :

```powershell
python src/calibrate_threshold.py --target-recall 0.97
python src/evaluate.py
```
