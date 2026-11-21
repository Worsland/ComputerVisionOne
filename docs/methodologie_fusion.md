# Méthodologie de fusion temporelle

## Objectif et portée

La machine à états transforme les mesures calculées sur chaque frame en un état
unique : `NORMAL`, `SOMNOLENCE_SUSPECTEE`, `DISTRACTION_SUSPECTEE` ou
`VISAGE_PERDU`. Les règles décrites ici correspondent à l'implémentation dans
`src/state_machine.py`. Les seuils de vision sont des valeurs initiales de
`configs/config.yaml` ; ils n'ont pas encore été validés sur des vidéos maison.

## Décision sur l'état des yeux

En mode EAR, l'EAR est comparé au seuil \(T_{EAR}=0{,}21\). Une valeur inférieure
indique des yeux fermés ; une valeur supérieure à \(T_{EAR}+h\), avec
\(h=0{,}02\), indique des yeux ouverts. Dans la zone intermédiaire, la décision
précédente est conservée (hystérésis). En mode CNN, l'œil est considéré fermé
si la probabilité prédite est strictement supérieure au seuil configuré
(\(0{,}37784636\), calibré sur la validation MRL). Le mode `both` calcule les
deux mesures, mais prend la décision temporelle à partir de l'EAR.

Les décisions disponibles sont lissées par un vote majoritaire sur les cinq
dernières frames. La fermeture continue est chronométrée. À partir de 2 s
consécutives, l'état devient `SOMNOLENCE_SUSPECTEE`. Lorsque l'œil n'est pas
évaluable, la durée de fermeture est interrompue ; une fermeture observée avant
cette période inconnue n'est donc pas prolongée artificiellement.

En mode `ear`, l'EAR est indisponible lorsque \(|yaw|>35°\), pour éviter
d'interpréter comme une fermeture une mesure géométrique peu fiable de profil.
Cette règle de validité n'est actuellement appliquée qu'en mode `ear`.

## Distraction et priorité des états

La distraction est considérée présente si \(|yaw|>30°\) ou si \(pitch<-20°\).
La condition doit rester vraie pendant au moins 2 s consécutives ; son
chronomètre repart à zéro dès qu'elle cesse. Un regard bref ne suffit donc pas
à déclencher l'état de distraction. Le repère canonique du modèle 3D présente
un décalage frontal de 180° par rapport à l'axe vertical des pixels OpenCV ;
`head_pose` retire cette rotation de référence avant de calculer yaw, pitch et
roll. Les valeurs restent à vérifier en bougeant la tête devant la caméra.

La règle de sélection donne la priorité à la somnolence : si la fermeture
prolongée et la distraction sont simultanément détectées, l'état retourné est
`SOMNOLENCE_SUSPECTEE`. À défaut, l'état est
`DISTRACTION_SUSPECTEE` si son critère temporel est atteint, sinon
`NORMAL`.

Si le visage est absent, les mesures et les durées de fermeture/distraction en
cours sont interrompues. L'état reste `NORMAL` pendant les deux premières
secondes d'absence, puis devient `VISAGE_PERDU`. Au retour du visage, la
détection reprend sans prolonger les durées d'avant la perte.

## Indicateurs complémentaires

Le MAR supérieur à 0,6 pendant au moins 1,5 s produit un indicateur
`yawning`. Chaque début de bâillement confirmé est compté une fois ; l'interface
affiche le nombre de confirmations dans les 60 dernières secondes. Le
bâillement est un indicateur séparé : il ne remplace pas l'état global
`FrameResult.state`.

Le PERCLOS est calculé par intégration temporelle sur les intervalles entre
frames, en maintenant l'état observé jusqu'à la frame suivante :

\[
\mathrm{PERCLOS} =
\frac{\text{durée observée avec les yeux fermés}}
     {\text{durée totale où l'état des yeux est connu}}
\]

La fenêtre est de 60 s. Les intervalles où l'état des yeux est indisponible
sont exclus du numérateur et du dénominateur ; au démarrage, le calcul porte
uniquement sur la durée déjà observée. La valeur `perclos_threshold: 0.15`
figure dans la configuration, mais n'est pas utilisée actuellement pour
modifier l'état du conducteur.

Un clignement est une fermeture lissée suivie d'une réouverture dont la durée
est comprise entre 0,1 et 0,4 s. Les fermetures plus longues ne sont pas
comptées comme clignements. L'interface affiche le nombre de clignements
confirmés dans les 60 dernières secondes et leur durée moyenne. Une période
où l'état des yeux est indisponible interrompt la fermeture en cours sans
compter de clignement. Ces limites de durée sont des valeurs initiales et
doivent être vérifiées sur les vidéos. Les durées sont estimées à partir des
transitions après lissage, pas des instants physiologiques exacts ; leur
précision dépend donc du FPS et du paramètre de lissage.

## Paramètres et validation

| Paramètre | Valeur initiale | Rôle |
|---|---:|---|
| EAR / hystérésis | 0,21 / 0,02 | Fermeture et zone de stabilité |
| Lissage de l'œil | 5 frames | Vote majoritaire |
| CNN | 0,37784636 | Seuil de probabilité de fermeture, choisi sur validation MRL |
| Yaw / pitch | 30° / -20° | Déclencheurs de distraction |
| Yaw maximal pour l'EAR | 35° | Rend l'EAR indisponible en mode `ear` |
| Fermeture / distraction | 2 s / 2 s | Durées continues minimales |
| MAR / durée de bâillement | 0,6 / 1,5 s | Confirmation du bâillement |
| Durée du clignement | 0,1 à 0,4 s | Classe une fermeture brève comme clignement |
| Fenêtres PERCLOS / bâillements | 60 s / 60 s | Fenêtres temporelles glissantes |
| Perte du visage | 2 s | Délai avant `VISAGE_PERDU` |

Les tests synthétiques vérifient également qu'une pose frontale est proche de
(0°, 0°, 0°) après correction du repère, et que les rotations autour des axes
restent correctement associées à yaw, pitch et roll. Les tests vérifient les
durées, l'hystérésis, la priorité des états,
la perte de visage, le PERCLOS et le comptage des bâillements. Ils vérifient la
logique logicielle, pas la justesse des seuils ni les performances sur webcam.
La validation des angles, des seuils EAR/MAR, du PERCLOS et des alarmes en
conditions réelles reste à faire par essai webcam guidé. Les vidéos annotées
sont facultatives et ne sont nécessaires que pour des métriques événementielles
quantitatives.
