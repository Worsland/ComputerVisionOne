from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("data/raw/mrl")
OUT = Path("data/processed"); OUT.mkdir(parents=True, exist_ok=True)

files = sorted(p for p in ROOT.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
print(len(files), "images")
print("exemple :", files[0])

rows = []
for f in files:
    parts = f.stem.split("_")          # ex. s0001_00123_0_0_1_0_1_01
    rows.append(dict(
        path=str(f),
        subject=f.parent.name,         # le dossier = le sujet
        gender=int(parts[2]), glasses=int(parts[3]), eye_state=int(parts[4]),
        reflections=int(parts[5]), lighting=int(parts[6]), sensor=parts[7],
    ))
df = pd.DataFrame(rows)

# À CONFIRMER à l'œil (voir étape 2) : eye_state == 0 signifie-t-il "fermé" ?
CLOSED_VALUE = 0
df["closed"] = (df.eye_state == CLOSED_VALUE).astype(int)

# Split par sujet : on teste 20 000 répartitions aléatoires de SUJETS et on garde la plus équilibrée
g = df.assign(sensor_i=df.sensor.astype(int))
g["s1"], g["s2"], g["s3"] = g.sensor_i == 1, g.sensor_i == 2, g.sensor_i == 3
S = g.groupby("subject").agg(n=("path", "size"), closed=("closed", "sum"), glasses=("glasses", "sum"),
                             s1=("s1", "sum"), s2=("s2", "sum"), s3=("s3", "sum"))
names, F = list(S.index), S.to_numpy(dtype=float)       # F : sujets x [n, fermés, lunettes, s1, s2, s3]
tot = F.sum(0)
glob = tot[1:] / tot[0]                                  # proportions globales
target = [0.70, 0.15, 0.15]                              # part d'images visée

def cost(a):
    c = 0.0
    for k in range(3):
        m = a == k
        if m.sum() < 5:
            return 1e9                                   # au moins 5 sujets par split
        t = F[m].sum(0)
        c += 3 * abs(t[0] / tot[0] - target[k])          # taille du split
        c += np.abs(t[1:] / t[0] - glob).sum()           # fermés, lunettes, capteurs
    return c

rng = np.random.default_rng(42)
best, best_a = 1e18, None
for _ in range(20000):
    n_val, n_test = rng.integers(5, 8, size=2)
    perm = rng.permutation(len(names))
    a = np.zeros(len(names), dtype=int)
    a[perm[:n_val]] = 1
    a[perm[n_val:n_val + n_test]] = 2
    c = cost(a)
    if c < best:
        best, best_a = c, a.copy()

label = ["train", "val", "test"]
df["split"] = df.subject.map({s: label[k] for s, k in zip(names, best_a)})

# Garde-fou : aucun sujet partagé
sets = {k: set(df[df.split == k].subject) for k in ("train", "val", "test")}
assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"])

df.to_csv(OUT / "splits.csv", index=False)
for k in sets:
    df[df.split == k].path.to_csv(OUT / f"{k}_files.txt", index=False, header=False)

print(df.groupby("split").agg(images=("path", "size"), sujets=("subject", "nunique"),
                              part_fermes=("closed", "mean"), part_lunettes=("glasses", "mean")))