# 📏 Définitions de l'évaluation du système complet

**Définitions convenues pour l'évaluation (7 novembre 2026).** Elles sont fixées avant l'évaluation des vidéos réelles. Les paramètres sont dans `configs/config.yaml`, section `evaluation`. Le calcul est fait par `src/evaluate_events.py`.

## 1. Ce que l'on compare

- **La vérité terrain** : les événements annotés à la main (`debut_s,fin_s,type`) dans `reports/data/annotations/`.
- **Le système** : la colonne `state` (et `yawning`) de `frame_scores_<mode>.csv`, une valeur par frame, produite par `export_frame_scores.py` avec le mode choisi (`ear` ou `cnn`).

Un fichier de scores par mode : la même vidéo peut donc être évaluée avec l'EAR puis avec le CNN, ce qui donne le tableau comparatif.

## 2. Définitions

| Terme | Définition |
|---|---|
| **Alerte** | Suite de frames consécutives où le système est dans un même état d'alerte : `SOMNOLENCE_SUSPECTEE`, `DISTRACTION_SUSPECTEE`, ou bâillement détecté. Deux alertes séparées de moins de **0,5 s** sont fusionnées en une seule (un état qui sautille une frame ne compte pas pour plusieurs alertes). `VISAGE_PERDU` n'est **pas** une alerte : on le rapporte à part (part de frames sans visage). |
| **Événement à détecter** | Un événement annoté dont le type attend une alerte : `yeux_fermes` et `hochement` → somnolence ; `tete_cote` et `regard_bas` → distraction ; `baillement` → bâillement. |
| **Événement détecté** | Il existe une alerte **du bon type** qui chevauche l'intervalle `[debut_s, fin_s + 1 s]`. La seconde de tolérance absorbe le décalage entre la fin de l'événement et la réaction du système. |
| **Alerte manquée** | Événement non détecté. |
| **Vraie alerte** | Alerte du type attendu qui chevauche au moins un événement de ce type (avec la même tolérance). |
| **Fausse alerte** | Alerte qui ne correspond à aucun événement. Une alerte du mauvais type (somnolence pendant une tête tournée) est une fausse alerte de somnolence, et l'événement de distraction est manqué. |
| **Délai de détection** | `max(début de l'alerte, debut_s) − debut_s` pour le premier chevauchement admissible. Il ne peut donc pas être négatif. Mesuré depuis le début **annoté**, il inclut le délai de la machine à états ; 2 s est le minimum attendu pour les alertes qui ont ce seuil. |

## 3. Métriques

Calculées par type d'alerte (somnolence, distraction, bâillement) et par scénario, personne ou vidéo (`--by`).

- **Rappel** = événements détectés / événements annotés.
- **Précision** = vraies alertes / alertes.
- **F1** = 2 · précision · rappel / (précision + rappel). Conventions : 0 si des événements existent mais qu'aucun n'est détecté correctement ; non défini (vide) s'il n'y a rien à mesurer.
- **Fausses alertes par minute** = fausses alertes / durée totale des vidéos concernées, en minutes (durée = dernière frame − première frame + une frame).
- **Délai** : moyenne, médiane et maximum, en secondes.
- **FPS** : frames traitées / secondes de calcul, lu dans `frame_scores_<mode>_fps.csv`.
- **Part de visage perdu** : pourcentage de frames où aucun visage n'est trouvé (utile pour les lunettes et la faible lumière).

## 4. Exemple chiffré

Vidéo de 60 s, trois fermetures annotées `[10,13.5]`, `[30,33.5]`, `[50,53.5]`. Le système lève trois alertes de somnolence : `[12.1,13.8]`, `[32.0,33.6]` et `[44.0,45.2]`.

- La 1re alerte chevauche `[10,14.5]` : événement détecté, délai 2,1 s. La 2e : détecté, délai 2,0 s.
- Rien ne chevauche `[50,54.5]` : événement manqué.
- La 3e alerte ne correspond à aucun événement : fausse alerte.
- Résultat : rappel 2/3, précision 2/3, F1 0,67, fausses alertes 1 par minute, délai moyen 2,05 s.

## 5. Paramètres retenus

1. **Tolérance d'une seconde** après la fin d'un événement et **fusion à 0,5 s**, paramétrables dans `configs/config.yaml`.
2. **Le délai inclut la latence de la machine à états.** Le seuil actuel est de 2 s pour les yeux fermés et la distraction.
3. **`VISAGE_PERDU` n'est pas une alerte** dans ces métriques ; sa fréquence est rapportée à part. Cela ne signifie pas qu'une application réelle ne devrait jamais avertir en cas de perte du visage.
4. **Les fausses alertes par minute** sont rapportées sur toute la durée annotée. Pour une mesure représentative du fonctionnement normal, interpréter en priorité les scénarios sans événement.
5. **Une vidéo sans annotation est ignorée avec un avertissement**, jamais considérée silencieusement comme une vidéo sans événement.
6. **Le bâillement** suit la même logique, à partir de la colonne `yawning`.
   Le compteur de l'interface indique les bâillements confirmés dans la fenêtre
   glissante des 60 dernières secondes ; il repart à zéro à la réinitialisation
   de la machine d'état (notamment lors du changement de mode).

## 6. Limites à citer

- Les annotations sont manuelles, à environ 0,2 s près.
- Peu de personnes filmées (2, plus d'éventuels volontaires) : les résultats ne se généralisent pas à une population.
- Les événements sont joués devant une webcam, à l'arrêt : ce n'est pas de la conduite réelle.
- Le système n'est pas certifié et ne remplace pas un dispositif de sécurité automobile.

## 7. Lancer

```powershell
python src/export_frame_scores.py --videos data/videos --mode ear --out reports/data/frame_scores_ear.csv
python src/evaluate_events.py --scores reports/data/frame_scores_ear.csv
python src/evaluate_events.py --scores reports/data/frame_scores_ear.csv --by person    # p1, p2, ext
python src/evaluate_events.py --mock --scores reports/data/frame_scores_mock.csv         # essai sans vidéos
```