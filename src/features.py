"""Indicateurs géométriques du visage : EAR et MAR."""

import cv2
import numpy as np
from numpy.typing import ArrayLike, NDArray


def _validated_points(
    points: ArrayLike, shape: tuple[int, ...], name: str
) -> NDArray[np.float64]:
    """Convertit et valide un groupe de points 2D."""
    array = np.asarray(points, dtype=np.float64)
    if array.shape != shape:
        raise ValueError(f"{name} doit avoir la forme {shape}, reçu {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} doit contenir uniquement des coordonnées finies")
    return array


def eye_aspect_ratio(pts: ArrayLike) -> float:
    """Calcule l'EAR de six points ordonnés p1..p6 autour d'un œil."""
    points = _validated_points(pts, (6, 2), "pts")
    horizontal = 2.0 * np.linalg.norm(points[0] - points[3])
    if horizontal == 0:
        raise ValueError("les coins de l'œil doivent être distincts")
    vertical = np.linalg.norm(points[1] - points[5]) + np.linalg.norm(
        points[2] - points[4]
    )
    return float(vertical / horizontal)


def mouth_aspect_ratio(
    top: ArrayLike, bottom: ArrayLike, left: ArrayLike, right: ArrayLike
) -> float:
    """Calcule le MAR à partir des lèvres internes et des coins de la bouche."""
    top_point = _validated_points(top, (2,), "top")
    bottom_point = _validated_points(bottom, (2,), "bottom")
    left_point = _validated_points(left, (2,), "left")
    right_point = _validated_points(right, (2,), "right")

    horizontal = np.linalg.norm(left_point - right_point)
    if horizontal == 0:
        raise ValueError("les coins de la bouche doivent être distincts")
    vertical = np.linalg.norm(top_point - bottom_point)
    return float(vertical / horizontal)


_POSE_LANDMARKS = np.array([1, 152, 33, 263, 61, 291])
_FRONTAL_ROTATION = np.diag([1.0, -1.0, -1.0])
_FACE_MODEL_3D = np.array(
    [
        (0.0, 0.0, 0.0),
        (0.0, -330.0, -65.0),
        (-225.0, 170.0, -135.0),
        (225.0, 170.0, -135.0),
        (-150.0, -150.0, -125.0),
        (150.0, -150.0, -125.0),
    ],
    dtype=np.float64,
)


def head_pose(
    landmarks: ArrayLike,
    frame_shape: tuple[int, ...],
) -> tuple[float, float, float] | None:
    """Estime yaw, pitch et roll en degrés avec six points et `solvePnP`.

    La convention est celle de la caméra OpenCV : x vers la droite, y vers le
    bas, z vers l'avant. Le yaw est la rotation autour de y, le pitch autour de
    x (négatif vers le bas) et le roll autour de z. Une pose frontale est proche
    de (0, 0, 0).
    Retourne `None` si solvePnP ne peut pas estimer une pose valide.
    """
    points = np.asarray(landmarks, dtype=np.float64)
    if (
        points.ndim != 2
        or points.shape[1] != 2
        or points.shape[0] <= int(_POSE_LANDMARKS.max())
    ):
        raise ValueError(
            "landmarks doit avoir la forme (N, 2) et contenir les indices de pose"
        )
    if not np.isfinite(points).all():
        raise ValueError("landmarks doit contenir uniquement des coordonnées finies")
    if len(frame_shape) < 2:
        raise ValueError("frame_shape doit contenir hauteur et largeur")
    height, width = frame_shape[:2]
    if height <= 0 or width <= 0:
        raise ValueError("frame_shape doit avoir une hauteur et une largeur positives")

    image_points = points[_POSE_LANDMARKS]
    if np.linalg.matrix_rank(image_points - image_points.mean(axis=0)) < 2:
        return None
    focal_length = float(width)
    camera_matrix = np.array(
        [
            [focal_length, 0.0, width / 2.0],
            [0.0, focal_length, height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    solved, rotation_vector, _ = cv2.solvePnP(
        _FACE_MODEL_3D,
        image_points,
        camera_matrix,
        np.zeros((4, 1), dtype=np.float64),
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not solved:
        return None

    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    # The canonical face model uses an up-facing y-axis; OpenCV camera pixels
    # use a down-facing y-axis. Remove the resulting 180-degree frontal offset.
    rotation_matrix = rotation_matrix @ _FRONTAL_ROTATION.T
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rotation_matrix)
    result = (float(angles[1]), float(angles[0]), float(angles[2]))
    return result if np.isfinite(result).all() else None
