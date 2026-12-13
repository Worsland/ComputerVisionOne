"""Évalue le CNN sur le jeu de TEST MRL (sujets jamais vus à l'entraînement).

Exemples :
    python src/evaluate.py                                  # models/eye_cnn.keras sur le test
    python src/evaluate.py --model models/eye_cnn_noaug.keras
    python src/evaluate.py --split val                      # pour comparer avec l'entraînement

Sorties (le nom du modèle et du split est repris dans chaque fichier) :
    reports/data/eval_<modele>_<split>.json     métriques globales + ms/image
    reports/data/eval_<modele>_<split>_par_capteur.csv
    reports/figures/confusion_<...>.png, roc_<...>.png, erreurs_<...>.png
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # figures écrites dans des fichiers, sans fenêtre
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from tensorflow import keras

from cnn_model import preprocess

# ---------------------------------------------------------------- arguments
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/eye_cnn.keras")
ap.add_argument("--split", default="test", choices=["train", "val", "test"])
ap.add_argument(
    "--threshold",
    type=float,
    default=None,
    help="seuil de décision (par défaut : cnn.threshold dans configs/config.yaml)",
)
ap.add_argument("--config", default="configs/config.yaml")
args = ap.parse_args()
cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
threshold = (
    args.threshold
    if args.threshold is not None
    else cfg.get("cnn", {}).get("threshold", 0.5)
)

tag = f"{Path(args.model).stem}_{args.split}"  # ex. eye_cnn_test
FIG, DATA = Path("reports/figures"), Path("reports/data")
FIG.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- données
df = pd.read_csv("data/processed/splits.csv")
sub = df[df.split == args.split].reset_index(drop=True)  # reset : positions 0..n-1
# Même prétraitement que pendant l'entraînement (fonction partagée de cnn_model.py)
X = np.stack([preprocess(cv2.imread(p, cv2.IMREAD_GRAYSCALE)) for p in sub.path])
y = sub.closed.to_numpy()  # 0 = ouvert, 1 = fermé

# ---------------------------------------------------------------- prédictions
model = keras.models.load_model(args.model)
p = model.predict(
    X, batch_size=256, verbose=0
).ravel()  # probabilité « fermé » de chaque image
pred = (p > threshold).astype(int)  # décision finale 0 / 1


def metrics(y, pred, p):
    """Les métriques du TODO pour un sous-ensemble d'images."""
    return dict(
        n=int(len(y)),
        accuracy=accuracy_score(y, pred),
        precision=precision_score(
            y, pred, zero_division=0
        ),  # parmi les « fermé » annoncés, combien le sont
        recall=recall_score(
            y, pred, zero_division=0
        ),  # parmi les vrais fermés, combien retrouvés
        f1=f1_score(y, pred, zero_division=0),  # compromis précision / rappel
        # AUC : définie seulement s'il y a les deux classes dans le sous-ensemble
        auc=roc_auc_score(y, p) if len(np.unique(y)) > 1 else float("nan"),
    )


res = metrics(y, pred, p)

# ---------------------------------------------------------------- temps d'inférence
# La démo prédit UNE image à la fois (un œil, puis l'autre) : on mesure cela,
# et non le débit en gros lots, qui serait trop flatteur.
for i in range(20):  # chauffe : la 1re prédiction est toujours lente
    model(X[i : i + 1], training=False)
t0 = time.perf_counter()
for i in range(200):
    model(X[i : i + 1], training=False).numpy()
res["ms_par_image"] = (time.perf_counter() - t0) / 200 * 1000

# ---------------------------------------------------------------- matrice de confusion
cm = confusion_matrix(y, pred, labels=[0, 1])  # lignes = vérité, colonnes = prédiction
tn, fp, fn, tp = cm.ravel()
res.update(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), seuil=threshold)

fig, ax = plt.subplots(figsize=(4.5, 4))
ax.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        ax.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center",
            fontsize=14,
            color="white" if cm[i, j] > cm.max() / 2 else "black",
        )
ax.set_xticks([0, 1], ["ouvert", "fermé"])
ax.set_yticks([0, 1], ["ouvert", "fermé"])
ax.set_xlabel("prédit")
ax.set_ylabel("réel")
ax.set_title(f"Matrice de confusion ({args.split})")
plt.tight_layout()
plt.savefig(FIG / f"confusion_{tag}.png", dpi=150)
plt.close()

# ---------------------------------------------------------------- courbe ROC
# Elle montre le compromis rappel / fausses alarmes pour TOUS les seuils possibles.
fpr, tpr, _ = roc_curve(y, p)
fig, ax = plt.subplots(figsize=(4.5, 4))
ax.plot(fpr, tpr, label=f"CNN (AUC = {res['auc']:.3f})")
ax.plot([0, 1], [0, 1], "--", color="gray", label="hasard")
ax.set_xlabel("taux de faux positifs")
ax.set_ylabel("rappel (taux de vrais positifs)")
ax.set_title(f"ROC ({args.split})")
ax.legend()
plt.tight_layout()
plt.savefig(FIG / f"roc_{tag}.png", dpi=150)
plt.close()

# ---------------------------------------------------------------- par capteur, lunettes et sujet
# Le capteur 3 est rare en train (2,8 %) mais fréquent en test (9 %) : on regarde.
# Le découpage par SUJET montre si les erreurs sont concentrées sur quelques personnes.
lignes = []
for col in ("sensor", "glasses", "subject"):
    for val in sorted(sub[col].unique()):
        m = (sub[col] == val).to_numpy()  # masque : les images de ce groupe
        lignes.append({"critere": col, "valeur": val, **metrics(y[m], pred[m], p[m])})
par_groupe = pd.DataFrame(lignes)
par_groupe.to_csv(DATA / f"eval_{tag}_par_capteur.csv", index=False)

# ---------------------------------------------------------------- erreurs les plus sûres d'elles
# Pour l'analyse des échecs : on prend les erreurs où le modèle était le PLUS confiant.
fp_idx = np.where((y == 0) & (pred == 1))[0]  # ouvert annoncé fermé (fausse alarme)
fn_idx = np.where((y == 1) & (pred == 0))[
    0
]  # fermé annoncé ouvert (alerte manquée, le plus grave)
fp_idx = fp_idx[np.argsort(-p[fp_idx])][:10]  # p la plus haute en premier
fn_idx = fn_idx[np.argsort(p[fn_idx])][:10]  # p la plus basse en premier

fig, axes = plt.subplots(2, 10, figsize=(20, 5))
for a in axes.ravel():
    a.axis("off")
for row, (idx, nom) in enumerate([(fp_idx, "faux positif"), (fn_idx, "faux négatif")]):
    for col, i in enumerate(idx):
        axes[row, col].imshow(
            cv2.imread(sub.path[i], cv2.IMREAD_GRAYSCALE), cmap="gray"
        )
        axes[row, col].set_title(
            f"{nom}\np={p[i]:.2f}\n{sub.subject[i]} cap{sub.sensor[i]}", fontsize=8
        )
plt.tight_layout()
plt.savefig(FIG / f"erreurs_{tag}.png", dpi=120)
plt.close()

# ---------------------------------------------------------------- affichage et sauvegarde
(DATA / f"eval_{tag}.json").write_text(json.dumps(res, indent=2))
print(f"\n=== {args.model} sur {args.split} (seuil {threshold}) ===")
for k, v in res.items():
    print(f"{k:14s} {v:.4f}" if isinstance(v, float) else f"{k:14s} {v}")
print("\nPar groupe :")
print(par_groupe.round(3).to_string(index=False))
