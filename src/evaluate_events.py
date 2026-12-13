"""Évalue le SYSTÈME COMPLET sur les vidéos maison : alertes manquées, fausses alertes, délai.

    python src/evaluate_events.py --scores reports/data/frame_scores_ear.csv
    python src/evaluate_events.py --scores reports/data/frame_scores_cnn.csv --by person
    python src/evaluate_events.py --mock --scores reports/data/frame_scores_mock.csv   # test sans vraies vidéos

Entrées : un frame_scores_<mode>.csv (voir export_frame_scores.py) et les CSV d'annotation.
Les définitions (événement détecté, fausse alerte, délai) sont dans docs/definitions_evaluation.md :
elles doivent être relues et figées AVANT de calculer sur les vraies vidéos.
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "src"))
sys.path.insert(0, str(RACINE / "tools"))
from contract import DISTRACTION, EVENT_TO_STATE, SOMNOLENCE  # noqa: E402

# Trois « sources d'alerte » : quels types d'événements annotés chacune doit détecter.
# somnolence : yeux_fermes, hochement ; distraction : tete_cote, regard_bas ; baillement : baillement.
TYPES_PAR_ALERTE = {
    "somnolence": {t for t, e in EVENT_TO_STATE.items() if e == SOMNOLENCE},
    "distraction": {t for t, e in EVENT_TO_STATE.items() if e == DISTRACTION},
    "baillement": {t for t, e in EVENT_TO_STATE.items() if e is None},
}
NOM_VIDEO = re.compile(r"^(p1|p2|ext\d+)_(\d{2})_")  # ex. p2_03_yeux_fermes


def groupe(video, by):
    """Clé de regroupement d'une vidéo : par scénario (S03), par personne (p1), par vidéo ou tout."""
    m = NOM_VIDEO.match(video)
    if by == "all":
        return "TOUS"
    if by == "person":
        return m.group(1) if m else video
    if by == "scenario":
        return "S" + m.group(2) if m else video
    return video


def episodes(t, drapeau, dt, ecart_fusion_s):
    """Transforme un drapeau par frame en « alertes » : liste de (début, fin) en secondes.

    Une alerte = suite de frames consécutives où le drapeau est vrai. Deux alertes
    séparées de moins de `ecart_fusion_s` sont fusionnées : sans cela, un état qui
    sautille une frame compterait pour plusieurs fausses alertes.
    """
    idx = np.flatnonzero(drapeau)  # numéros des frames « en alerte »
    if idx.size == 0:
        return []
    coupures = np.flatnonzero(np.diff(idx) > 1)  # là où la suite est interrompue
    debuts = idx[np.r_[0, coupures + 1]]
    fins = idx[np.r_[coupures, idx.size - 1]]
    runs = [(t[a], t[b] + dt) for a, b in zip(debuts, fins)]
    fusion = [list(runs[0])]
    for a, b in runs[1:]:
        if a - fusion[-1][1] < ecart_fusion_s:
            fusion[-1][1] = b  # trop proche de la précédente : on prolonge
        else:
            fusion.append([a, b])
    return [tuple(x) for x in fusion]


def f1(rappel, precision, n_ev, n_al, detectes, vraies):
    """F1 avec les conventions : 0 si des événements existent mais rien n'est détecté juste."""
    if n_ev > 0 and (n_al == 0 or detectes == 0 or vraies == 0):
        return 0.0
    if n_ev > 0 and n_al > 0 and rappel + precision > 0:
        return 2 * rappel * precision / (rappel + precision)
    return float("nan")  # rien à mesurer


def evaluer(
    scores,
    annotations,
    tolerance_s=1.0,
    ecart_fusion_s=0.5,
    by="scenario",
    fps_table=None,
):
    """Calcule les trois tableaux (résumé, par type d'alerte, par type d'événement).

    scores      : DataFrame de frame_scores (colonnes video, t_s, face_found, state, yawning)
    annotations : dict video -> liste de (debut_s, fin_s, type)
    """
    ev_rows, ep_rows, vid_rows = [], [], []
    for video, g in scores.groupby("video", sort=True):
        if video not in annotations:
            print(
                f"  ! {video} : pas d'annotation, vidéo ignorée"
            )  # jamais « 0 événement » par défaut
            continue
        g = g.sort_values("t_s")
        t = g["t_s"].to_numpy(float)
        dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
        grp = groupe(video, by)
        vid_rows.append(
            dict(
                groupe=grp,
                video=video,
                minutes=(t[-1] - t[0] + dt) / 60,
                frames=len(g),
                visage_perdu=float((g["face_found"] == 0).mean()),
            )
        )
        drapeaux = {
            "somnolence": (g["state"] == SOMNOLENCE).to_numpy(),
            "distraction": (g["state"] == DISTRACTION).to_numpy(),
            "baillement": (g["yawning"] == 1).to_numpy(),
        }
        for kind, types in TYPES_PAR_ALERTE.items():
            eps = episodes(t, drapeaux[kind], dt, ecart_fusion_s)
            utilisees = set()  # alertes qui correspondent à un événement
            for d, f, typ in (e for e in annotations[video] if e[2] in types):
                # une alerte correspond à l'événement si elle chevauche [début, fin + tolérance]
                hits = [
                    (i, a)
                    for i, (a, b) in enumerate(eps)
                    if a <= f + tolerance_s and b > d
                ]
                utilisees.update(i for i, _ in hits)
                delai = max(hits[0][1], d) - d if hits else float("nan")
                ev_rows.append(
                    dict(
                        groupe=grp,
                        video=video,
                        kind=kind,
                        type=typ,
                        detecte=bool(hits),
                        delai=delai,
                    )
                )
            for i in range(len(eps)):
                ep_rows.append(
                    dict(groupe=grp, video=video, kind=kind, vraie=i in utilisees)
                )

    ev = pd.DataFrame(
        ev_rows, columns=["groupe", "video", "kind", "type", "detecte", "delai"]
    )
    ep = pd.DataFrame(ep_rows, columns=["groupe", "video", "kind", "vraie"])
    vid = pd.DataFrame(
        vid_rows, columns=["groupe", "video", "minutes", "frames", "visage_perdu"]
    )

    resume, alertes, evenements = [], [], []
    for grp in sorted(vid["groupe"].unique()):
        v = vid[vid["groupe"] == grp]
        minutes = v["minutes"].sum()
        fps = float("nan")
        if fps_table is not None:  # FPS de traitement = frames / secondes de calcul
            h = fps_table[fps_table["video"].isin(v["video"])]
            if h["secondes_calcul"].sum() > 0:
                fps = h["frames"].sum() / h["secondes_calcul"].sum()
        resume.append(
            dict(
                groupe=grp,
                videos=len(v),
                minutes=minutes,
                visage_perdu_pct=100
                * np.average(v["visage_perdu"], weights=v["frames"]),
                fps=fps,
            )
        )
        for kind in TYPES_PAR_ALERTE:
            e = ev[(ev["groupe"] == grp) & (ev["kind"] == kind)]
            p = ep[(ep["groupe"] == grp) & (ep["kind"] == kind)]
            n_ev, det, n_al, vraies = (
                len(e),
                int(e["detecte"].sum()),
                len(p),
                int(p["vraie"].sum()),
            )
            rappel = det / n_ev if n_ev else float("nan")
            prec = vraies / n_al if n_al else float("nan")
            alertes.append(
                dict(
                    groupe=grp,
                    alerte=kind,
                    evenements=n_ev,
                    detectes=det,
                    manques=n_ev - det,
                    alertes=n_al,
                    fausses=n_al - vraies,
                    rappel=rappel,
                    precision=prec,
                    f1=f1(rappel, prec, n_ev, n_al, det, vraies),
                    fausses_par_min=(
                        (n_al - vraies) / minutes if minutes else float("nan")
                    ),
                    delai_moyen_s=e["delai"].mean(),
                    delai_median_s=e["delai"].median(),
                    delai_max_s=e["delai"].max(),
                )
            )
        for typ in sorted(ev[ev["groupe"] == grp]["type"].unique()):
            e = ev[(ev["groupe"] == grp) & (ev["type"] == typ)]
            evenements.append(
                dict(
                    groupe=grp,
                    type=typ,
                    evenements=len(e),
                    detectes=int(e["detecte"].sum()),
                    rappel=e["detecte"].mean(),
                    delai_moyen_s=e["delai"].mean(),
                    delai_max_s=e["delai"].max(),
                )
            )
    return pd.DataFrame(resume), pd.DataFrame(alertes), pd.DataFrame(evenements)


def charger_annotations(dossier):
    """Lit tous les CSV d'un dossier : dict nom de vidéo -> liste de (debut_s, fin_s, type)."""
    res = {}
    for f in sorted(Path(dossier).glob("*.csv")):
        d = pd.read_csv(f, encoding="utf-8-sig")
        res[f.stem] = [
            (float(r.debut_s), float(r.fin_s), str(r.type).strip())
            for r in d.itertuples()
        ]
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True, help="frame_scores_<mode>.csv")
    ap.add_argument("--annotations", default="reports/data/annotations")
    ap.add_argument(
        "--by", default="scenario", choices=["scenario", "person", "video", "all"]
    )
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--tolerance", type=float, help="remplace evaluation.tolerance_s")
    ap.add_argument("--merge-gap", type=float, help="remplace evaluation.merge_gap_s")
    ap.add_argument(
        "--mock",
        action="store_true",
        help="utilise la vérité terrain de mock_results.py",
    )
    args = ap.parse_args(argv)

    cfg = {}
    if Path(args.config).exists():
        cfg = yaml.safe_load(open(args.config, encoding="utf-8")).get("evaluation", {})
    tol = args.tolerance if args.tolerance is not None else cfg.get("tolerance_s", 1.0)
    gap = args.merge_gap if args.merge_gap is not None else cfg.get("merge_gap_s", 0.5)

    scores = pd.read_csv(args.scores)
    if args.mock:
        import mock_results as mock

        annotations = {
            "mock_" + n: mock.ANNOTATIONS_MOCK.get(n, []) for n in mock.SCENARIOS
        }
    else:
        if not Path(args.annotations).is_dir():
            sys.exit(f"dossier d'annotations introuvable : {args.annotations}")
        annotations = charger_annotations(args.annotations)
    fps_path = Path(args.scores).with_name(Path(args.scores).stem + "_fps.csv")
    fps_table = pd.read_csv(fps_path) if fps_path.exists() else None

    resume, alertes, evenements = evaluer(
        scores, annotations, tol, gap, args.by, fps_table
    )

    print(
        f"\n=== {Path(args.scores).name} | tolérance {tol} s | fusion {gap} s | regroupement : {args.by} ==="
    )
    for titre, table in (
        ("Résumé", resume),
        ("Par type d'alerte", alertes),
        ("Par type d'événement", evenements),
    ):
        print(f"\n{titre}")
        print(table.round(3).to_string(index=False))
    base = Path("reports/data") / f"events_{Path(args.scores).stem}_{args.by}"
    base.parent.mkdir(parents=True, exist_ok=True)
    for nom, table in (
        ("resume", resume),
        ("alertes", alertes),
        ("evenements", evenements),
    ):
        table.to_csv(f"{base}_{nom}.csv", index=False)
    print(f"\nécrit : {base}_resume.csv, _alertes.csv, _evenements.csv")


if __name__ == "__main__":
    main()
