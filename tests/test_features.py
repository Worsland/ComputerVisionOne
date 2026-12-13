"""Tests unitaires des ratios géométriques EAR et MAR."""

import sys
from pathlib import Path

import numpy as np
import pytest
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from features import (
    _FACE_MODEL_3D,
    _FRONTAL_ROTATION,
    _POSE_LANDMARKS,
    eye_aspect_ratio,
    head_pose,
    mouth_aspect_ratio,
)


def test_eye_aspect_ratio_known_value_and_scale_invariance():
    points = np.array([[0, 0], [1, 0.5], [3, 0.5], [4, 0], [3, -0.5], [1, -0.5]])

    assert eye_aspect_ratio(points) == pytest.approx(0.25)
    assert eye_aspect_ratio(points * 3 + [10, 20]) == pytest.approx(0.25)


def test_mouth_aspect_ratio_known_value():
    assert mouth_aspect_ratio([0, 0.6], [0, -0.6], [-1, 0], [1, 0]) == pytest.approx(
        0.6
    )


@pytest.mark.parametrize(
    ("points", "message"),
    [
        ([[0, 0]] * 5, "forme"),
        ([[0, 0], [1, 0], [1, 0], [0, 0], [1, 0], [1, 0]], "coins"),
        ([[0, 0], [1, 0], [1, 0], [np.nan, 0], [1, 0], [1, 0]], "finies"),
    ],
)
def test_eye_aspect_ratio_rejette_les_points_invalides(points, message):
    with pytest.raises(ValueError, match=message):
        eye_aspect_ratio(points)


def test_mouth_aspect_ratio_rejette_les_coins_confondus():
    with pytest.raises(ValueError, match="coins"):
        mouth_aspect_ratio([0, 1], [0, -1], [0, 0], [0, 0])


def test_head_pose_retourne_une_pose_frontale_proche_de_zero():
    width, height = 640, 480
    camera = np.array(
        [[640, 0, width / 2], [0, 640, height / 2], [0, 0, 1]], dtype=np.float64
    )
    frontal_rotation_vector, _ = cv2.Rodrigues(_FRONTAL_ROTATION)
    projected, _ = cv2.projectPoints(
        _FACE_MODEL_3D,
        frontal_rotation_vector,
        np.array([[0.0], [0.0], [1000.0]]),
        camera,
        np.zeros((4, 1), dtype=np.float64),
    )
    landmarks = np.zeros((478, 2), dtype=np.float64)
    landmarks[_POSE_LANDMARKS] = projected.reshape(-1, 2)

    pose = head_pose(landmarks, (height, width, 3))

    assert pose is not None
    assert pose == pytest.approx((0.0, 0.0, 0.0), abs=0.1)


@pytest.mark.parametrize(
    ("axis", "angle", "expected"),
    [
        (0, -0.2, (0.0, -np.degrees(0.2), 0.0)),
        (1, 0.2, (np.degrees(0.2), 0.0, 0.0)),
        (2, 0.2, (0.0, 0.0, np.degrees(0.2))),
    ],
)
def test_head_pose_associe_correctement_yaw_pitch_roll(axis, angle, expected):
    width, height = 640, 480
    camera = np.array(
        [[640, 0, width / 2], [0, 640, height / 2], [0, 0, 1]], dtype=np.float64
    )
    rotation = np.zeros(3, dtype=np.float64)
    rotation[axis] = angle
    head_rotation, _ = cv2.Rodrigues(rotation)
    camera_rotation = head_rotation @ _FRONTAL_ROTATION
    camera_rotation_vector, _ = cv2.Rodrigues(camera_rotation)
    projected, _ = cv2.projectPoints(
        _FACE_MODEL_3D,
        camera_rotation_vector,
        np.array([[0.0], [0.0], [1000.0]]),
        camera,
        np.zeros((4, 1), dtype=np.float64),
    )
    landmarks = np.zeros((478, 2), dtype=np.float64)
    landmarks[_POSE_LANDMARKS] = projected.reshape(-1, 2)

    pose = head_pose(landmarks, (height, width))

    assert pose == pytest.approx(expected, abs=0.1)


@pytest.mark.parametrize(
    ("landmarks", "shape", "message"),
    [
        (np.zeros((5, 2)), (480, 640), "landmarks"),
        (np.full((478, 2), np.nan), (480, 640), "finies"),
        (np.zeros((478, 2)), (0, 640), "hauteur"),
    ],
)
def test_head_pose_rejette_les_donnees_invalides(landmarks, shape, message):
    with pytest.raises(ValueError, match=message):
        head_pose(landmarks, shape)


def test_head_pose_renvoie_none_pour_des_points_collineaires():
    assert head_pose(np.zeros((478, 2)), (480, 640)) is None
