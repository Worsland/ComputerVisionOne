"""Fait passer les vidéos dans le pipeline de P1 et écrit les scores de CHAQUE frame dans un CSV.

    python src/export_frame_scores.py --videos data/videos --mode both --out reports/data/frame_scores_both.csv
    python src/export_frame_scores.py --videos data/videos --mode cnn  --out reports/data/frame_scores_cnn.csv
    python src/export_frame_scores.py --videos data/videos --mode ear --no-clahe --out reports/data/frame_scores_ear_noclahe.csv
    python src/export_frame_scores.py --mock --out reports/data/frame_scores_mock.csv   # sans le pipeline de P1

Un fichier par mode : la colonne `state` dépend du mode (EAR ou CNN) qui décide.
Le fichier `<out>_fps.csv` donne la vitesse de traitement de chaque vidéo (pour comparer les FPS).
Le temps `t_s` vient du numéro de frame / fps de la vidéo, pas de l'horloge : le résultat est reproductible.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import yaml

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "src"))
sys.path.insert(0, str(RACINE / "tools"))
from contract import FRAME_SCORES_COLUMNS, frame_scores_row  # noqa: E402

EXTENSIONS_VIDEO = (".mp4", ".avi", ".mov", ".mkv")


def frames_video(chemin, cfg, mode):
    """Génère (numéro de frame, FrameResult, secondes de calcul) pour une vidéo réelle."""
    try:
        from pipeline import Pipeline  # écrit par P1
    except ImportError as e:
        sys.exit(
            f"src/pipeline.py (P1) introuvable ou en erreur : {e}\nUtilisez --mock pour tester sans lui."
        )
    # Un NOUVEAU pipeline par vidéo : sinon la machine à états et le suivi du visage
    # garderaient la mémoire de la vidéo précédente.
    pipe = Pipeline(cfg, mode=mode)
    cap = cv2.VideoCapture(str(chemin))
    fps = (
        cap.get(cv2.CAP_PROP_FPS) or 30.0
    )  # certaines webcams n'indiquent pas leur fps
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        r = pipe.process(frame, i / fps)
        yield i, r, time.perf_counter() - t0
        i += 1
    cap.release()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="data/videos")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="both", choices=["ear", "cnn", "both"])
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument(
        "--no-clahe",
        action="store_true",
        help="désactive le CLAHE (étude de robustesse)",
    )
    ap.add_argument(
        "--mock",
        action="store_true",
        help="utilise tools/mock_results.py au lieu de vraies vidéos",
    )
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fps_path = out.with_name(out.stem + "_fps.csv")

    # Liste de (nom de la source, générateur de frames)
    if args.mock:
        import mock_results as mock

        sources = [
            (
                "mock_" + nom,
                (
                    (i, r, 0.0)
                    for i, r in enumerate(mock.make_sequence(nom, mode=args.mode))
                ),
            )
            for nom in mock.SCENARIOS
        ]
    else:
        cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
        if args.no_clahe:
            cfg.setdefault("preprocessing", {})["clahe"] = False
        videos = sorted(
            v
            for v in Path(args.videos).iterdir()
            if v.suffix.lower() in EXTENSIONS_VIDEO
        )
        if not videos:
            sys.exit(f"aucune vidéo dans {args.videos}")
        sources = [(v.stem, frames_video(v, cfg, args.mode)) for v in videos]

    with open(out, "w", newline="", encoding="utf-8") as f, open(
        fps_path, "w", newline="", encoding="utf-8"
    ) as g:
        w = csv.DictWriter(
            f, fieldnames=FRAME_SCORES_COLUMNS
        )  # None s'écrit comme une case vide
        w.writeheader()
        wf = csv.writer(g)
        wf.writerow(["video", "frames", "secondes_calcul", "fps_traitement"])
        for nom, gen in sources:
            n, calcul = 0, 0.0
            for i, r, dt in gen:
                w.writerow(frame_scores_row(nom, i, r))
                n, calcul = n + 1, calcul + dt
            fps_t = n / calcul if calcul else float("nan")
            wf.writerow([nom, n, round(calcul, 2), round(fps_t, 1)])
            print(
                f"{nom:35s} {n:6d} frames"
                + (f"  {fps_t:5.1f} FPS de traitement" if calcul else "")
            )
    print("écrit :", out, "et", fps_path)


if __name__ == "__main__":
    main()
