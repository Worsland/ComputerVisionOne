"""Définition du CNN œil ouvert / fermé et prétraitement partagé.

Ce fichier est utilisé à deux endroits :
  - train_cnn.py (entraînement) ;
  - eye_classifier.py (démo en direct).
Le prétraitement `preprocess` est volontairement défini ICI, une seule fois :
si l'entraînement et la démo ne préparaient pas les images exactement de la
même façon, le CNN serait bon en test et mauvais en direct.
"""
import cv2
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

SIZE = 32  # côté des images d'entrée (32x32 pixels, niveaux de gris)


def preprocess(img, size=SIZE):
    """Transforme une image d'œil (BGR ou gris) en tableau (size, size, 1) entre 0 et 1."""
    # Si l'image a 3 canaux (webcam), on la passe en niveaux de gris comme MRL.
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # INTER_AREA est l'interpolation recommandée pour RÉDUIRE une image
    # (les images MRL font 67 à 88 px, on les ramène à 32).
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    # float32 + division par 255 : les pixels passent de 0-255 à 0-1.
    # [..., None] ajoute le canal final attendu par Keras : (size, size, 1).
    return img.astype("float32")[..., None] / 255.0


def build_model(size=SIZE, dropout=0.4, augment=False):
    """Construit le CNN (non compilé).

    augment=True ajoute des couches d'augmentation de données EN TÊTE du modèle.
    Ces couches ne font quelque chose que pendant l'entraînement : à la
    prédiction (démo, évaluation) elles laissent l'image intacte.
    """
    blocs = [layers.Input((size, size, 1))]

    if augment:
        blocs += [
            layers.RandomRotation(0.04),  # rotation aléatoire d'environ +/- 14 degrés
            layers.RandomBrightness(0.2, value_range=(0.0, 1.0)),  # luminosité +/- 20 %
            layers.RandomContrast(0.2),   # contraste aléatoire
        ]

    blocs += [
        # --- 3 blocs Conv + MaxPool : de plus en plus de filtres, image de plus en plus petite
        layers.Conv2D(16, 3, activation="relu"),  # 16 filtres 3x3 : bords, courbe de la paupière
        layers.MaxPooling2D(),                    # divise la taille par 2
        layers.Conv2D(32, 3, activation="relu"),  # motifs plus complexes
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),
        # --- tête de classification
        layers.Flatten(),                         # aplatit la carte 2x2x64 en 256 nombres
        layers.Dropout(dropout),                  # éteint 40 % des neurones (anti-surapprentissage)
        layers.Dense(64, activation="relu"),
        # Sortie : probabilité que l'œil soit FERMÉ (étiquette closed = 1)
        layers.Dense(1, activation="sigmoid"),
    ]
    return keras.Sequential(blocs, name="eye_cnn")


if __name__ == "__main__":
    # `python src/cnn_model.py` affiche juste le résumé (nombre de paramètres).
    build_model().summary()