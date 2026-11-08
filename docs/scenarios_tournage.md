# 🎬 Fiche de tournage : les 11 scénarios

Prototype d'aide à la prévention : on filme **à l'arrêt**, jamais en conduisant. Cette fiche reprend le tableau du README principal (section 5) en y ajoutant le minutage, les noms de fichiers et les annotations attendues.

## Règles communes

- **Qui filme quoi** : chaque personne filme les 11 scénarios (environ 20 min de vidéo chacun). Les vidéos de P1 servent à **choisir** les seuils (validation), celles de P2 à **mesurer** (test), puis on inverse. Des volontaires extérieurs (préfixe `ext1`, `ext2`...) ajoutent des sujets si possible, avec leur accord.
- **Matériel** : la webcam utilisée pour la démo, fixée à hauteur des yeux à 50-70 cm, visage entier visible, résolution et fréquence identiques d'une vidéo à l'autre (par exemple 640×480 ou 1280×720, 30 FPS). Le recadrage des yeux dépend de la résolution : ne la changez pas en cours de route.
- **Lumière** : normale (fenêtre ou lampe devant soi) sauf scénario 11. Pas de contre-jour.
- **Une prise = un fichier**, de 60 s environ (80 s pour les scénarios 10 et 11). Laissez 5 s de calme au début.
- **Minutage** : les temps ci-dessous sont des **cibles** pour vous guider (chronomètre de téléphone, ou l'autre personne qui annonce « go » et « stop »). La vérité terrain se prend en **regardant la vidéo**, pas en se fiant aux cibles.

## Noms et dossiers

| Quoi | Où | Suivi par Git ? |
|---|---|---|
| Vidéos | `data/videos/p2_03_yeux_fermes.mp4` | Non (trop lourd : partagez par Drive) |
| Annotations | `reports/data/annotations/p2_03_yeux_fermes.csv` | **Oui** |

Nom : `<p1 ou p2 ou extN>_<numéro à 2 chiffres>_<mot-clé>`, le **même nom** pour la vidéo et son CSV. Le préfixe sert à séparer validation et test plus tard.

## Les 11 scénarios

| # | Fichier (mot-clé) | Durée | À faire | Résultat attendu | CSV |
|---|---|---|---|---|---|
| 1 | `01_normal` | 60 s | Regard devant, posture de conduite, quelques mouvements naturels | Aucune alerte | en-tête seul |
| 2 | `02_clignements` | 60 s | Regard devant, clignements naturels (environ 15 par minute) | Aucune alerte | en-tête seul |
| 3 | `03_yeux_fermes` | 60 s | Fermer les yeux **3,5 s**, à t ≈ 10 s, 30 s et 50 s | Somnolence, alarme | 3 × `yeux_fermes` |
| 4 | `04_baillement` | 60 s | 3 bâillements amples (2-3 s) à t ≈ 10 s, 30 s, 50 s | Bâillement détecté | 3 × `baillement` |
| 5 | `05_tete_tombe` | 60 s | Tête qui tombe vers l'avant, yeux fermés ~3,5 s, puis redressement, à t ≈ 10 s, 30 s, 50 s | Somnolence | 3 × `hochement` |
| 6 | `06_retroviseur` | 60 s | 5 coups d'œil de 0,5 à 0,8 s vers le côté, tête qui suit le regard | **Aucune alerte** | en-tête seul |
| 7 | `07_tete_cote` | 60 s | Tête tournée de plus de 30° (gauche, droite, gauche) **3,5 s**, à t ≈ 10 s, 30 s, 50 s | Distraction | 3 × `tete_cote` |
| 8 | `08_regard_bas` | 60 s | Regard vers le bas (téléphone simulé) **3,5 s**, à t ≈ 10 s, 30 s, 50 s | Distraction | 3 × `regard_bas` |
| 9 | `09_mouvements` | 60 s | Hochements « oui/non » modérés (moins de 20°), parler, yeux ouverts | Aucune fausse alerte de somnolence | en-tête seul |
| 10 | `10_lunettes` | 80 s | **Avec lunettes** : séquence combinée ci-dessous | Comme 1, 2, 3, 7, 8 | voir ci-dessous |
| 11 | `11_faible_lumiere` | 80 s | **Lumière faible** : séquence combinée ci-dessous | Comme 1, 2, 3, 7, 8 | voir ci-dessous |

Pourquoi 3,5 s et pas 3 s : l'alerte se déclenche à 2 s, et il faut de la marge pour mesurer le délai de détection sans que l'événement s'arrête juste après.

### Séquence combinée des scénarios 10 et 11 (80 s)

| Temps cible | Action | Équivalent |
|---|---|---|
| 0-10 s | Regard devant | scénario 1 |
| 10-20 s | Clignements naturels | scénario 2 |
| 20 s et 30 s | Yeux fermés 3,5 s (deux fois) | scénario 3 |
| 40 s et 50 s | Tête tournée 3,5 s (une fois à droite, une fois à gauche) | scénario 7 |
| 60 s et 70 s | Regard vers le bas 3,5 s (deux fois) | scénario 8 |

CSV attendu, à corriger en regardant la vidéo :

```
debut_s,fin_s,type
20.0,23.5,yeux_fermes
30.0,33.5,yeux_fermes
40.0,43.5,tete_cote
50.0,53.5,tete_cote
60.0,63.5,regard_bas
70.0,73.5,regard_bas
```

## Annoter

1. Ouvrir la vidéo dans un lecteur qui affiche le temps (VLC : touches `E` pour avancer image par image).
2. **Début** = l'instant où l'œil est complètement fermé (ou la tête atteint sa position) ; **fin** = l'instant où il se rouvre. Précision de 0,1 s suffisante.
3. Un type par ligne ; **points décimaux** (`12.5`, pas `12,5`) ; virgule comme séparateur.
4. N'annotez comme `yeux_fermes`, `tete_cote` ou `regard_bas` que ce qui dure **plus de 2 s** : en dessous, le système ne doit pas alerter. Le coup d'œil de 0,8 s (scénario 6) **n'est pas annoté** : il doit simplement ne rien déclencher.
5. Scénario 5 : annotez **une seule ligne `hochement`** par chute (de la chute au redressement), sans doubler avec `yeux_fermes`, pour qu'un événement ne compte qu'une fois.
6. Un scénario sans événement (1, 2, 6, 9) a un CSV avec **l'en-tête seul** : les passages sans événement servent à compter les fausses alarmes.
7. Enregistrer en **CSV UTF-8 séparé par des virgules** (Excel en français met des « ; » par défaut : utilisez plutôt un éditeur de texte), puis vérifier :

```powershell
python tools/check_annotations.py reports/data/annotations --videos data/videos
```

## Ordre conseillé

- **Pour M1** (démo à 15 FPS, alerte à 2 s) : filmez d'abord `01_normal`, `02_clignements` et `03_yeux_fermes`, chacun d'environ 1 min, avec P1.
- Ensuite les scénarios 7 et 8 (distraction, M3), puis 4, 5, 6, 9, et enfin 10 et 11.

## Avant de lancer l'enregistrement

- [ ] Visage entièrement dans l'image, yeux bien visibles
- [ ] Même webcam, même résolution que d'habitude
- [ ] Le nom de fichier respecte `p2_03_yeux_fermes`
- [ ] Chronomètre ou deuxième personne prêt
- [ ] Pour un volontaire extérieur : accord pour utiliser ses vidéos dans le projet