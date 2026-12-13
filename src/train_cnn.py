"""Entraîne le CNN œil ouvert / fermé sur MRL (split par sujet).

Exemples :
    python src/train_cnn.py                          # sans augmentation
    python src/train_cnn.py --augment --name _aug    # avec augmentation
Chaque variante écrit ses propres fichiers (suffixe --name), pour pouvoir
les comparer dans le rapport.
"""

import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # trace les figures dans des fichiers, sans fenêtre
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tensorflow import keras

from cnn_model import SIZE, build_model, preprocess

# ---------------------------------------------------------------- arguments
ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=30, help="nombre MAXIMUM d'époques")
ap.add_argument("--batch", type=int, default=64)
ap.add_argument(
    "--augment", action="store_true", help="active l'augmentation de données"
)
ap.add_argument("--name", default="", help="suffixe des fichiers de sortie, ex. _aug")
args = ap.parse_args()

keras.utils.set_random_seed(42)  # graines fixées : résultats reproductibles

# Dossiers de sortie (créés s'ils n'existent pas)
MODELS, FIG, DATA = Path("models"), Path("reports/figures"), Path("reports/data")
for d in (MODELS, FIG, DATA):
    d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- données
def load(df, split):
    """Charge toutes les images d'un split, prétraitées, avec leurs étiquettes."""
    sub = df[df.split == split]
    X = np.stack([preprocess(cv2.imread(p, cv2.IMREAD_GRAYSCALE)) for p in sub.path])
    return X, sub.closed.to_numpy().astype("float32")


# Lire 70 000 images prend environ une minute : on garde le résultat dans un
# fichier cache pour que les relances (autre variante) démarrent tout de suite.
cache = Path(f"data/processed/mrl_{SIZE}.npz")
if cache.exists():
    d = np.load(cache)
    Xtr, ytr, Xva, yva = d["Xtr"], d["ytr"], d["Xva"], d["yva"]
else:
    df = pd.read_csv("data/processed/splits.csv")
    Xtr, ytr = load(df, "train")
    Xva, yva = load(df, "val")
    np.savez_compressed(cache, Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva)
# Le jeu de TEST n'est volontairement pas chargé ici : il ne sert qu'à
# evaluate.py, une fois le modèle figé, pour ne jamais être utilisé à choisir
# quoi que ce soit.
print(
    f"train {Xtr.shape}  val {Xva.shape}  fermés train {ytr.mean():.1%}  val {yva.mean():.1%}"
)

# Poids de classes : le train a environ 46 % de fermés, donc la classe « fermé »
# est un peu rare. Un poids > 1 la fait compter davantage dans l'erreur.
# Formule classique : total / (2 x effectif de la classe).
n1 = ytr.sum()
n0 = len(ytr) - n1
class_weight = {0: len(ytr) / (2 * n0), 1: len(ytr) / (2 * n1)}
print("class_weight :", class_weight)

# ---------------------------------------------------------------- modèle
model = build_model(augment=args.augment)
model.compile(
    optimizer=keras.optimizers.Adam(1e-3),  # Adam, pas d'apprentissage 0,001
    loss="binary_crossentropy",  # erreur adaptée à une sortie oui/non
    metrics=[
        "accuracy",
        keras.metrics.AUC(name="auc"),  # indépendante du seuil
        keras.metrics.Precision(name="precision"),
        keras.metrics.Recall(name="recall"),  # part des yeux fermés retrouvés
    ],
)
model.summary()  # affiche le nombre de paramètres (à noter pour le rapport)

# ---------------------------------------------------------------- entraînement
modele_path = MODELS / f"eye_cnn{args.name}.keras"
callbacks = [
    # Arrête quand val_loss ne baisse plus pendant 5 époques, et RESTAURE les
    # poids de la meilleure époque (pas ceux de la dernière).
    keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True
    ),
    # Sauvegarde sur disque le meilleur modèle vu jusqu'ici.
    keras.callbacks.ModelCheckpoint(
        modele_path, monitor="val_loss", save_best_only=True
    ),
]
hist = model.fit(
    Xtr,
    ytr,
    validation_data=(Xva, yva),
    epochs=args.epochs,
    batch_size=args.batch,
    class_weight=class_weight,
    callbacks=callbacks,
)

# ---------------------------------------------------------------- sorties
h = pd.DataFrame(hist.history)
h.index.name = "epoch"
h.to_csv(DATA / f"history{args.name}.csv")  # chiffres bruts, suivis par Git

# Courbes loss et accuracy (train et validation) pour le rapport
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for a, m in zip(ax, ["loss", "accuracy"]):
    a.plot(h[m], label="train")
    a.plot(h["val_" + m], label="validation")
    a.set_xlabel("époque")
    a.set_title(m)
    a.legend()
plt.tight_layout()
plt.savefig(FIG / f"cnn_curves{args.name}.png", dpi=150)

# Résumé : la ligne de la meilleure époque (val_loss minimale)
best = h["val_loss"].idxmin()
print(f"\nMeilleure époque : {best + 1}  (sur {len(h)} effectuées)")
print(
    h.loc[
        best, ["val_loss", "val_accuracy", "val_auc", "val_precision", "val_recall"]
    ].round(4)
)
print("Modèle sauvegardé :", modele_path)
