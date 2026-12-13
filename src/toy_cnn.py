# src/toy_cnn.py
import cv2
import numpy as np
import pandas as pd
from tensorflow import keras
from tensorflow.keras import layers

SIZE = 32
df = pd.read_csv("data/processed/splits.csv")


def load(sub):
    X = np.stack(
        [
            cv2.resize(cv2.imread(p, cv2.IMREAD_GRAYSCALE), (SIZE, SIZE))
            for p in sub.path
        ]
    )
    return X[..., None].astype("float32") / 255.0, sub.closed.to_numpy()


Xtr, ytr = load(df[df.split == "train"].sample(5000, random_state=0))
Xva, yva = load(df[df.split == "val"].sample(2000, random_state=0))

m = keras.Sequential(
    [
        layers.Input((SIZE, SIZE, 1)),
        layers.Conv2D(16, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dropout(0.4),
        layers.Dense(64, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ]
)
m.compile("adam", "binary_crossentropy", metrics=["accuracy"])
m.summary()
m.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=3, batch_size=64)
