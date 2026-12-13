"""Prétraitement des frames BGR avant détection des landmarks."""

import cv2
import numpy as np
from numpy.typing import NDArray


def _validate_frame(frame_bgr: NDArray[np.uint8]) -> None:
    if not isinstance(frame_bgr, np.ndarray):
        raise TypeError("frame_bgr doit être un tableau NumPy")
    if (
        frame_bgr.ndim != 3
        or frame_bgr.shape[2] != 3
        or not frame_bgr.shape[0]
        or not frame_bgr.shape[1]
    ):
        raise ValueError(
            "frame_bgr doit avoir la forme (hauteur, largeur, 3) et ne pas être vide"
        )
    if frame_bgr.dtype != np.uint8:
        raise TypeError("frame_bgr doit être de type uint8")


def preprocess(
    frame_bgr: NDArray[np.uint8],
    use_clahe: bool = True,
    width: int = 640,
    denoise: str = "gaussian",
    clahe_clip: float = 2.0,
    clahe_grid: int = 8,
) -> NDArray[np.uint8]:
    """Redimensionne, débruite et applique éventuellement le CLAHE en Lab.

    La hauteur est ajustée pour conserver le ratio de l'image. Le résultat
    reste une frame BGR `uint8`, adaptée au détecteur de landmarks.
    """
    _validate_frame(frame_bgr)
    if not isinstance(width, int) or isinstance(width, bool) or width <= 0:
        raise ValueError("width doit être un entier strictement positif")
    if denoise not in {"gaussian", "bilateral", "none"}:
        raise ValueError("denoise doit être 'gaussian', 'bilateral' ou 'none'")
    if not np.isfinite(clahe_clip) or clahe_clip <= 0:
        raise ValueError("clahe_clip doit être strictement positif")
    if (
        not isinstance(clahe_grid, int)
        or isinstance(clahe_grid, bool)
        or clahe_grid <= 0
    ):
        raise ValueError("clahe_grid doit être un entier strictement positif")

    height, source_width = frame_bgr.shape[:2]
    target_height = max(1, round(height * width / source_width))
    interpolation = cv2.INTER_AREA if width < source_width else cv2.INTER_LINEAR
    frame = cv2.resize(frame_bgr, (width, target_height), interpolation=interpolation)

    if denoise == "gaussian":
        frame = cv2.GaussianBlur(frame, (3, 3), 0)
    elif denoise == "bilateral":
        frame = cv2.bilateralFilter(frame, 5, 50, 50)

    if use_clahe:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lightness, a_channel, b_channel = cv2.split(lab)
        clahe = cv2.createCLAHE(
            clipLimit=float(clahe_clip),
            tileGridSize=(clahe_grid, clahe_grid),
        )
        lightness = clahe.apply(lightness)
        frame = cv2.cvtColor(
            cv2.merge((lightness, a_channel, b_channel)), cv2.COLOR_LAB2BGR
        )

    return frame


def degrade(
    frame_bgr: NDArray[np.uint8],
    kind: str,
    level: float,
    rng: np.random.Generator | None = None,
) -> NDArray[np.uint8]:
    """Dégrade une frame pour les essais de robustesse.

    `level` varie de 0 (aucune dégradation) à 1 (forte dégradation).
    Pour `noise`, fournir le même générateur `rng` rend une expérience
    reproductible tout en produisant des motifs différents d'un appel à l'autre.
    """
    _validate_frame(frame_bgr)
    if kind not in {"dark", "blur", "noise"}:
        raise ValueError("kind doit être 'dark', 'blur' ou 'noise'")
    if isinstance(level, bool) or not isinstance(
        level, (int, float, np.integer, np.floating)
    ):
        raise ValueError("level doit être un nombre compris entre 0 et 1")
    severity = float(level)
    if not np.isfinite(severity) or not 0 <= severity <= 1:
        raise ValueError("level doit être un nombre compris entre 0 et 1")
    if rng is not None and not isinstance(rng, np.random.Generator):
        raise TypeError("rng doit être un générateur numpy.random.Generator")
    if severity == 0:
        return frame_bgr.copy()

    if kind == "dark":
        return np.clip(frame_bgr.astype(np.float32) * (1.0 - severity), 0, 255).astype(
            np.uint8
        )
    if kind == "blur":
        kernel_size = 1 + 2 * int(np.ceil(severity * 15))
        return cv2.GaussianBlur(frame_bgr, (kernel_size, kernel_size), 0)

    generator = rng if rng is not None else np.random.default_rng()
    noise = generator.normal(0.0, 40.0 * severity, frame_bgr.shape)
    return np.clip(frame_bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
