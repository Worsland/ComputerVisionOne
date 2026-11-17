# Protocole d'essai live simplifié

Le tournage de vidéos et leur annotation manuelle ne sont plus un prérequis. Le
projet propose un parcours guidé depuis la fenêtre OpenCV : l'application affiche
une action, observe l'état détecté, puis enregistre un résultat synthétique par
étape. **La vidéo n'est ni enregistrée ni transmise.**

## Lancer le parcours

Depuis la racine du dépôt, après installation des dépendances et vérification de
la webcam :

```powershell
python main.py --source 0 --mode ear --guided-test
```

Le mode `cnn` peut être essayé séparément :

```powershell
python main.py --source 0 --mode cnn --guided-test
```

Appuyez sur `Espace` pour commencer, sur `n` pour passer l'étape affichée, ou sur
`q` pour quitter. Chaque exercice dure environ huit secondes, dont trois secondes
de préparation ; l'ensemble prend environ une minute. Gardez le visage dans le
cadre. Les résultats s'ajoutent à `reports/data/live_test_results.csv` ; un autre
chemin peut être donné avec `--live-test-results`.

## Exercices demandés

| Étape | Action | Résultat attendu |
|---|---|---|
| Visage au repos | Rester face caméra, yeux ouverts | Aucun état d'alerte |
| Clignements | Cligner naturellement | Aucun état d'alerte |
| Yeux fermés | Garder les yeux fermés au moins 3 secondes | Somnolence suspectée |
| Coup d'œil bref | Regarder brièvement sur le côté puis revenir | Aucune alerte de distraction |
| Tête tournée | Tourner et maintenir la tête sur le côté | Distraction suspectée |
| Regard vers le bas | Baisser le regard ou la tête et maintenir | Distraction suspectée |

Une étape est réussie si le visage est détecté et si l'état attendu est observé.
Pour les exercices sans alerte, une étape est réussie si le visage est détecté et
qu'aucune alerte de somnolence ou de distraction n'apparaît. Le CSV contient le
mode, l'exercice, les états observés, la présence du visage et le résultat
`PASS` / `FAIL` / `skipped`.

## Limites et sécurité

Ce parcours est une vérification fonctionnelle indicative, pas une évaluation
scientifique : l'action effectuée n'est pas vérifiée indépendamment, et un
`PASS` ne prouve pas une performance générale. Il ne permet pas de calculer
précisément le F1, le rappel, le taux de fausses alertes ou le délai de détection.
Les seuils restent à confirmer selon la webcam, l'éclairage et la personne.

Les vidéos annotées peuvent être ajoutées plus tard si une évaluation
événementielle quantitative est exigée. Si elles sont utilisées, le format
historique reste `debut_s,fin_s,type` ; le vérificateur est
`python tools/check_annotations.py reports/data/annotations --videos data/videos`.

**Tous les essais doivent être faits assis, à l'arrêt et sans conduire.** Le
système est un prototype d'aide à la prévention, pas un dispositif de sécurité
certifié.
