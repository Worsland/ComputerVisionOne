"""Calibre le seuil du CNN sur la validation MRL, sans consulter le test.

Exemple :
    python src/calibrate_threshold.py --target-recall 0.97
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from tensorflow import keras

try:
    from .cnn_model import preprocess
    from .thresholds import select_threshold_for_recall
except ImportError:
    from cnn_model import preprocess
    from thresholds import select_threshold_for_recall


def main(argv=None):
    """Calibre un seuil au rappel cible depuis les exemples `val` du split."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/eye_cnn.keras")
    parser.add_argument("--splits", default="data/processed/splits.csv")
    parser.add_argument("--target-recall", type=float, default=0.97)
    parser.add_argument("--out", default="reports/data/threshold_eye_cnn_val.csv")
    args = parser.parse_args(argv)

    split_table = pd.read_csv(args.splits)
    validation = split_table[split_table["split"] == "val"]
    if validation.empty:
        raise ValueError("le fichier de split ne contient aucune image de validation")

    images = []
    for path in validation["path"]:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"image MRL illisible : {path}")
        images.append(preprocess(image))
    inputs = np.stack(images)
    labels = validation["closed"].to_numpy(dtype=np.int32)

    model = keras.models.load_model(args.model)
    probabilities = model.predict(inputs, batch_size=256, verbose=0).reshape(-1)
    threshold = select_threshold_for_recall(labels, probabilities, args.target_recall)
    rows = []
    for name, value in (("seuil_0.5", 0.5), ("seuil_rappel_cible", threshold)):
        predictions = probabilities > value
        rows.append(
            {
                "modele": Path(args.model).name,
                "split": "val",
                "objectif_rappel": args.target_recall,
                "choix": name,
                "seuil": value,
                "n": len(labels),
                "accuracy": accuracy_score(labels, predictions),
                "precision": precision_score(labels, predictions, zero_division=0),
                "rappel": recall_score(labels, predictions, zero_division=0),
                "f1": f1_score(labels, predictions, zero_division=0),
            }
        )

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print("seuil à recopier dans configs/config.yaml :", format(threshold, ".8f"))
    print("écrit :", output)
    return threshold


if __name__ == "__main__":
    main()
