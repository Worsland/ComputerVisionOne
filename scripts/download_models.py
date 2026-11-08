"""Télécharge le modèle officiel MediaPipe Face Landmarker."""

import argparse
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


def download_model(output: Path, force: bool = False) -> Path:
    """Télécharge le modèle dans un fichier temporaire puis le remplace atomiquement."""
    output = Path(output)
    if output.exists() and not force:
        raise FileExistsError(f"{output} existe déjà ; utilisez --force pour le remplacer")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as temp:
            temp_path = Path(temp.name)
            with urlopen(MODEL_URL, timeout=60) as response:
                while chunk := response.read(1024 * 1024):
                    temp.write(chunk)
            temp.flush()
            os.fsync(temp.fileno())
        if temp_path.stat().st_size == 0:
            raise OSError("le téléchargement du modèle est vide")
        temp_path.replace(output)
    except Exception:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="models/face_landmarker.task")
    parser.add_argument("--force", action="store_true", help="remplace un modèle déjà présent")
    args = parser.parse_args(argv)
    destination = download_model(Path(args.output), force=args.force)
    print(f"Modèle MediaPipe téléchargé : {destination}")
    return destination


if __name__ == "__main__":
    main()
