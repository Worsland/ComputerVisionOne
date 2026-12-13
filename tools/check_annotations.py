"""Vérifie les CSV d'annotation des vidéos maison (format commun : debut_s,fin_s,type).

    python tools/check_annotations.py reports/data/annotations
    python tools/check_annotations.py reports/data/annotations --videos data/videos
    python tools/check_annotations.py reports/data/annotations/p2_03_yeux_fermes.csv

Convention : une vidéo `p2_03_yeux_fermes.mp4` a son CSV `p2_03_yeux_fermes.csv` (même nom).
Une vidéo SANS événement (scénarios 1, 2, 6, 9) a quand même un CSV : l'en-tête seul.
Code de sortie 1 s'il y a au moins une erreur (les avertissements ne comptent pas).
"""

import argparse
import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from contract import ANNOTATION_COLUMNS, EVENT_TYPES  # noqa: E402

# p1 / p2 / ext1, ext2... + numéro de scénario 01..11 + libellé, ex. p2_03_yeux_fermes
NOM_ATTENDU = re.compile(r"^(p1|p2|ext\d+)_(0[1-9]|1[01])_[a-z0-9_]+$")
EXTENSIONS_VIDEO = (".mp4", ".avi", ".mov", ".mkv")
# Durée minimale (README) en dessous de laquelle le système ne doit PAS alerter :
# annoter un événement plus court ferait compter une « alerte manquée » à tort.
DUREE_MIN_ALERTE_S = 2.0
TYPES_A_ALERTE = {"yeux_fermes", "tete_cote", "regard_bas"}


def trouver_video(csv_path, dossier_videos):
    """Cherche la vidéo qui porte le même nom que le CSV."""
    for ext in EXTENSIONS_VIDEO:
        v = Path(dossier_videos) / (csv_path.stem + ext)
        if v.exists():
            return v
    return None


def duree_video(chemin):
    """Durée en secondes (nombre de frames / fps), ou None si illisible."""
    import cv2

    cap = cv2.VideoCapture(str(chemin))
    fps, n = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    return n / fps if fps and n else None


def verifier(csv_path, duree_s=None):
    """Renvoie (erreurs, avertissements) pour un fichier CSV."""
    erreurs, avert = [], []
    if not NOM_ATTENDU.match(csv_path.stem):
        avert.append(
            "nom inhabituel : attendu p1_03_xxx / p2_03_xxx / ext1_03_xxx (le préfixe sert à séparer validation et test)"
        )
    # utf-8-sig : Excel ajoute parfois un caractère invisible (BOM) en tête de fichier
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        lignes = [
            ligne for ligne in csv.reader(f) if ligne
        ]  # on ignore les lignes vides
    if not lignes:
        return [
            "fichier vide : il faut au moins l'en-tête " + ",".join(ANNOTATION_COLUMNS)
        ], avert
    if tuple(c.strip() for c in lignes[0]) != ANNOTATION_COLUMNS:
        piege = ""
        if ";" in lignes[0][0]:  # Excel en français écrit des « ; »
            piege = " (séparateur « ; » : Excel français ; enregistrez en « CSV UTF-8 (séparateur : virgule) » ou utilisez un éditeur de texte)"
        return [
            f"en-tête {lignes[0]} au lieu de {list(ANNOTATION_COLUMNS)}{piege}"
        ], avert

    evenements = []  # (début, fin, type, numéro de ligne)
    for n, l in enumerate(
        lignes[1:], start=2
    ):  # numéro de ligne du fichier (l'en-tête est la ligne 1)
        if len(l) != 3:
            erreurs.append(f"ligne {n} : 3 colonnes attendues, {len(l)} trouvées")
            continue
        try:
            debut, fin = float(l[0]), float(l[1])
        except ValueError:
            erreurs.append(
                f"ligne {n} : debut_s et fin_s doivent être des nombres avec un POINT décimal ({l[0]!r}, {l[1]!r})"
            )
            continue
        typ = l[2].strip()
        if typ not in EVENT_TYPES:
            erreurs.append(
                f"ligne {n} : type {typ!r} inconnu (autorisés : {', '.join(EVENT_TYPES)})"
            )
            continue
        if debut < 0 or fin <= debut:
            erreurs.append(
                f"ligne {n} : il faut 0 <= debut_s < fin_s ({debut} / {fin})"
            )
            continue
        if duree_s is not None and fin > duree_s + 0.5:
            erreurs.append(
                f"ligne {n} : fin_s = {fin} dépasse la durée de la vidéo ({duree_s:.1f} s)"
            )
        if typ in TYPES_A_ALERTE and fin - debut < DUREE_MIN_ALERTE_S:
            avert.append(
                f"ligne {n} : {typ} dure {fin - debut:.1f} s (< {DUREE_MIN_ALERTE_S:.0f} s) : le système ne doit pas alerter, "
                "est-ce vraiment un événement à détecter ?"
            )
        evenements.append((debut, fin, typ, n))

    if [e[0] for e in evenements] != sorted(e[0] for e in evenements):
        avert.append("événements non triés par debut_s (sans gravité)")
    # Deux événements du même type ne peuvent pas se chevaucher (ceux de types différents, si : scénario 5)
    derniere_fin = {}
    for debut, fin, typ, n in sorted(evenements):
        if typ in derniere_fin and debut < derniere_fin[typ][0]:
            erreurs.append(
                f"ligne {n} : {typ} chevauche l'événement de la ligne {derniere_fin[typ][1]}"
            )
        derniere_fin[typ] = (max(fin, derniere_fin.get(typ, (0, 0))[0]), n)
    return erreurs, avert


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("chemin", help="un fichier .csv ou un dossier de .csv")
    ap.add_argument(
        "--videos",
        help="dossier des vidéos : vérifie aussi les durées et les CSV manquants",
    )
    args = ap.parse_args(argv)

    cible = Path(args.chemin)
    if not cible.exists():  # ex. dossier pas encore créé
        print(
            f"{cible} n'existe pas. Créez le dossier (mkdir) et placez-y les CSV d'annotation."
        )
        return 1
    fichiers = sorted(cible.glob("*.csv")) if cible.is_dir() else [cible]
    if not fichiers:
        print(f"aucun fichier .csv dans {cible}")
        return 1
    total_erreurs = 0
    for f in fichiers:
        duree = None
        extra_avert = []
        if args.videos:
            v = trouver_video(f, args.videos)
            if v is None:
                extra_avert.append(f"aucune vidéo nommée {f.stem}.* dans {args.videos}")
            else:
                duree = duree_video(v)
        erreurs, avert = verifier(f, duree)
        avert = extra_avert + avert
        print(("OK     " if not erreurs else "ERREUR ") + f.name)
        for e in erreurs:
            print("   x", e)
        for a in avert:
            print("   !", a)
        total_erreurs += len(erreurs)

    if args.videos:  # vidéos sans CSV
        stems = {f.stem for f in fichiers}
        for v in sorted(Path(args.videos).iterdir()):
            if v.suffix.lower() in EXTENSIONS_VIDEO and v.stem not in stems:
                print(
                    f"ERREUR {v.name} : pas de CSV (même sans événement, il faut l'en-tête seul)"
                )
                total_erreurs += 1
    print(f"\n{len(fichiers)} fichier(s), {total_erreurs} erreur(s)")
    return 1 if total_erreurs else 0


if __name__ == "__main__":
    sys.exit(main())
