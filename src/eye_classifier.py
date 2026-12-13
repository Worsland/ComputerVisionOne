"""Classifieur d'œil pour la démo : recadre les yeux et prédit « fermé » avec le CNN.

Contrat (voir contract.py) :
    crop_eyes(frame_bgr, landmarks) -> [œil droit, œil gauche]   (liste vide si impossible)
    EyeCNN(model_path).closed_prob(eye_img)  -> float entre 0 et 1  (1 = fermé)
    EyeCNN(model_path).closed_prob_many(eye_imgs) -> list[float]

NB pour P1 : importer ce module SEULEMENT quand le mode est « cnn » ou « both ».
Il charge TensorFlow, ce qui prend plusieurs secondes : en mode « ear », il ne
faut pas payer ce coût au démarrage.

Test rapide : `python src/eye_classifier.py`
"""

import cv2
import numpy as np

try:  # importé comme src.eye_classifier (depuis main.py) ou lancé depuis src/
    from .cnn_model import preprocess
    from .contract import LEFT_EYE, RIGHT_EYE
except ImportError:
    from cnn_model import preprocess
    from contract import LEFT_EYE, RIGHT_EYE


def crop_eyes(frame_bgr, landmarks, scale=1.8):
    """Recadre les deux yeux : renvoie [œil droit, œil gauche] en niveaux de gris.

    scale : côté du carré = scale x largeur de l'œil (distance entre ses deux coins).
    Les images MRL montrent l'œil entier avec le sourcil en haut ; si le recadrage
    est trop serré ou trop large, le CNN perd en précision. Valeur par défaut :
    cnn.crop_scale dans config.yaml (à ajuster en comparant avec mrl_exemples.png).
    Renvoie une liste vide si l'un des yeux ne peut pas être recadré.
    """
    if landmarks is None:
        return []
    # Une seule conversion en gris pour les deux yeux (le CNN travaille en gris)
    gris = (
        cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if frame_bgr.ndim == 3
        else frame_bgr
    )
    h, w = gris.shape
    crops = []
    for indices in (RIGHT_EYE, LEFT_EYE):
        pts = landmarks[indices]  # les 6 points de l'œil, (6, 2)
        largeur = float(
            np.linalg.norm(pts[0] - pts[3])
        )  # p1 -> p4 : coin extérieur -> coin intérieur
        cx, cy = pts.mean(axis=0)  # centre de l'œil
        cote = int(round(scale * largeur))
        # Impossible si l'œil est minuscule (visage très loin) ou si son centre sort de l'image
        if cote < 12 or not (0 <= cx < w and 0 <= cy < h):
            return []
        # getRectSubPix découpe un carré centré sur (cx, cy) ; hors de l'image,
        # il recopie le bord au lieu de planter : le carré garde toujours sa forme.
        crops.append(cv2.getRectSubPix(gris, (cote, cote), (float(cx), float(cy))))
    return crops


class EyeCNN:
    def __init__(self, model_path="models/eye_cnn.keras"):
        from tensorflow import keras  # import ici : voir la note en tête de fichier

        self.model = keras.models.load_model(model_path)
        # La toute première prédiction est lente (construction du graphe) :
        # on la fait une fois maintenant pour ne pas figer la démo plus tard.
        self.model(np.zeros((1, 32, 32, 1), "float32"), training=False)

    def closed_prob(self, eye_img):
        """Probabilité (0..1) que CET œil soit fermé. eye_img : image de l'œil, gris ou BGR."""
        x = preprocess(eye_img)[None]  # (32, 32, 1) -> (1, 32, 32, 1)
        # Appel direct du modèle (et non .predict) : bien plus rapide pour une petite entrée
        return float(self.model(x, training=False).numpy()[0, 0])

    def closed_prob_many(self, eye_imgs):
        """Même chose pour plusieurs yeux en UN appel (≈ 2x plus rapide que deux appels)."""
        if len(eye_imgs) == 0:
            return []
        x = np.stack([preprocess(im) for im in eye_imgs])
        return [float(v) for v in self.model(x, training=False).numpy().ravel()]


if __name__ == "__main__":
    # ---- Test 1 : recadrage sur des landmarks synthétiques (sans modèle)
    frame = np.random.randint(0, 255, (480, 640, 3), np.uint8)
    lm = np.zeros((478, 2), "float32")
    for indices, cx in ((RIGHT_EYE, 250.0), (LEFT_EYE, 390.0)):
        # p1..p6 d'un œil large de 60 px, centré en (cx, 200)
        lm[indices] = [
            [cx - 30, 200],
            [cx - 10, 190],
            [cx + 10, 190],
            [cx + 30, 200],
            [cx + 10, 210],
            [cx - 10, 210],
        ]
    crops = crop_eyes(frame, lm)
    assert len(crops) == 2 and crops[0].shape == (108, 108), [c.shape for c in crops]
    assert crop_eyes(frame, None) == []
    print("crop_eyes OK :", [c.shape for c in crops])

    # ---- Test 2 : le CNN sur de vraies images du jeu de test MRL (ouvert, puis fermé)
    import os
    import pandas as pd

    if os.path.exists("models/eye_cnn.keras") and os.path.exists(
        "data/processed/splits.csv"
    ):
        df = pd.read_csv("data/processed/splits.csv")
        df = df[df.split == "test"]
        cnn = EyeCNN("models/eye_cnn.keras")
        for etat, nom in ((0, "ouverts"), (1, "fermés")):
            imgs = [
                cv2.imread(p, cv2.IMREAD_GRAYSCALE)
                for p in df[df.closed == etat].sample(50, random_state=0).path
            ]
            probs = cnn.closed_prob_many(imgs)
            print(
                f"yeux {nom} : P(fermé) moyenne = {np.mean(probs):.2f}  (attendu : "
                f"{'proche de 0' if etat == 0 else 'proche de 1'})"
            )
    else:
        print("models/eye_cnn.keras ou splits.csv introuvable : test du CNN ignoré")
