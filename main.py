"""Démonstration OpenCV du système sur une webcam ou une vidéo."""

import argparse
import time
from pathlib import Path

import cv2
import yaml

from src.alarm import Alarm
from src.event_logger import EventLogger
from src.live_test import TEST_STEPS, LiveTestSession
from src.pipeline import Pipeline
from src.ui import draw, draw_guided_overlay


def _source_value(source):
    """Interprète les sources numériques comme des indices de caméra."""
    return int(source) if source.isdecimal() else source


def _video_time(cap, frame_index, fps, last_time):
    """Lit l'horodatage du fichier ou en fabrique un monotone si absent."""
    timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
    if timestamp <= last_time:
        timestamp = max(frame_index / fps, last_time + 1.0 / fps)
    return timestamp


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="0", help="index webcam ou chemin de fichier vidéo")
    parser.add_argument("--mode", default="ear", choices=("ear", "cnn", "both"))
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--no-clahe", action="store_true", help="désactive CLAHE")
    parser.add_argument("--event-log", help="CSV optionnel pour journaliser les transitions")
    parser.add_argument(
        "--guided-test",
        action="store_true",
        help="lance un parcours webcam guidé sans enregistrer la vidéo",
    )
    parser.add_argument(
        "--live-test-results",
        default="reports/data/live_test_results.csv",
        help="CSV de résultats du parcours guidé",
    )
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    if not config_path.is_file():
        raise FileNotFoundError(f"configuration introuvable : {config_path}")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"configuration YAML invalide : {config_path}")
    if args.no_clahe:
        config.setdefault("preprocessing", {})["clahe"] = False

    source = _source_value(args.source)
    if args.guided_test and not isinstance(source, int):
        raise ValueError("le parcours guidé nécessite une webcam (ex. --source 0)")
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"impossible d'ouvrir la source vidéo : {args.source}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    fps = fps if fps > 0 else 30.0
    camera_source = isinstance(source, int)
    started = time.perf_counter()
    frame_index = 0
    previous_video_time = -1.0
    pipeline = None
    alarm = None
    try:
        pipeline = Pipeline(config, mode=args.mode)
        alarm = Alarm(config)
        event_logger = EventLogger(args.event_log) if args.event_log else None
        live_test = LiveTestSession(args.mode, args.live_test_results) if args.guided_test else None
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if camera_source:
                t_s = time.perf_counter() - started
            else:
                t_s = _video_time(capture, frame_index, fps, previous_video_time)
                previous_video_time = t_s

            result = pipeline.process(frame, t_s)
            alarm.update(result.state, result.t_s)
            if event_logger is not None:
                event_logger.record(result)
            display_frame = draw(frame, result, config)
            if live_test is not None:
                if live_test.started and not live_test.finished:
                    live_test.update(result)
                display_frame = draw_guided_overlay(display_frame, _guided_test_lines(live_test, t_s))
            cv2.imshow("Surveillance du conducteur (q pour quitter)", display_frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if live_test is not None and key == ord(" ") and not live_test.started:
                live_test.start(t_s)
                print(f"[test live] résultats : {live_test.results_path}")
            elif live_test is not None and key == ord("n"):
                live_test.skip(t_s)
            elif live_test is None and key == ord("m"):
                next_mode = "cnn" if pipeline.mode == "ear" else "ear"
                pipeline.set_mode(next_mode)
                print(f"mode actif : {next_mode}")
            elif live_test is None and key == ord("c"):
                print("[main] calibration automatique à implémenter avant de l'utiliser.")
            frame_index += 1
    finally:
        capture.release()
        cv2.destroyAllWindows()
        if alarm is not None:
            alarm.close()
        if pipeline is not None:
            pipeline.close()


def _guided_test_lines(session, t_s):
    if not session.started:
        return [
            "TEST LIVE GUIDE - aucune video n'est enregistree",
            "6 exercices courts, environ une minute.",
            f"Mode detecteur : {session.mode.upper()}",
            "Espace : commencer | n : passer une etape | q : quitter",
        ]
    if session.finished:
        return [
            "TEST LIVE TERMINE",
            f"Etapes reussies : {session.passed_count}/{len(session.results)}",
            f"Resultats : {session.results_path}",
            "Ces observations ne remplacent pas une evaluation annotee.",
            "q : quitter",
        ]

    step = session.current_step
    preparation = session.preparation_remaining_s(t_s)
    action_line = (
        f"Action dans {preparation:.0f} s"
        if preparation > 0
        else f"Action maintenant - fin dans {session.remaining_s(t_s):.0f} s"
    )
    return [
        f"TEST {len(session.results) + 1}/{len(TEST_STEPS)} - {step.title}",
        step.instruction,
        action_line,
        "n : passer | q : quitter",
    ]


if __name__ == "__main__":
    main()