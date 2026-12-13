"""Tests unitaires du redimensionnement, du débruitage et du CLAHE."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from preprocessing import preprocess


@pytest.mark.parametrize("denoise", ["none", "gaussian", "bilateral"])
def test_preprocess_conserve_ratio_forme_type_et_entree(denoise):
    frame = np.full((120, 320, 3), 80, dtype=np.uint8)
    frame[30:90, 100:220] = 180
    original = frame.copy()

    result = preprocess(frame, use_clahe=False, width=160, denoise=denoise)

    assert result.shape == (60, 160, 3)
    assert result.dtype == np.uint8
    assert np.array_equal(frame, original)


def test_preprocess_applique_clahe_sur_une_frame_bgr():
    frame = np.tile(np.arange(32, dtype=np.uint8)[None, :, None], (32, 1, 3))

    result = preprocess(frame, use_clahe=True, width=32, denoise="none")

    assert result.shape == frame.shape
    assert result.dtype == np.uint8
    assert not np.array_equal(result, frame)


@pytest.mark.parametrize(
    ("frame", "kwargs", "error", "message"),
    [
        (np.zeros((10, 10), dtype=np.uint8), {}, ValueError, "forme"),
        (np.zeros((0, 10, 3), dtype=np.uint8), {}, ValueError, "vide"),
        (np.zeros((10, 10, 3), dtype=np.float32), {}, TypeError, "uint8"),
        (np.zeros((10, 10, 3), dtype=np.uint8), {"width": 0}, ValueError, "width"),
        (
            np.zeros((10, 10, 3), dtype=np.uint8),
            {"denoise": "median"},
            ValueError,
            "denoise",
        ),
        (
            np.zeros((10, 10, 3), dtype=np.uint8),
            {"clahe_clip": 0},
            ValueError,
            "clahe_clip",
        ),
        (
            np.zeros((10, 10, 3), dtype=np.uint8),
            {"clahe_grid": 0},
            ValueError,
            "clahe_grid",
        ),
    ],
)
def test_preprocess_rejette_les_entrees_invalides(frame, kwargs, error, message):
    with pytest.raises(error, match=message):
        preprocess(frame, **kwargs)
