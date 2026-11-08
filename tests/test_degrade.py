"""Tests de génération reproductible des dégradations de robustesse."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from preprocessing import degrade


@pytest.mark.parametrize("kind", ["dark", "blur", "noise"])
def test_degrade_level_zero_returns_an_independent_unchanged_frame(kind):
    frame = np.full((32, 32, 3), 127, dtype=np.uint8)

    result = degrade(frame, kind, 0)

    assert np.array_equal(result, frame)
    assert result is not frame


def test_degrade_dark_reduces_luminance_to_black_at_max_level():
    frame = np.full((32, 32, 3), 200, dtype=np.uint8)

    result = degrade(frame, "dark", 1)

    assert not result.any()


def test_degrade_blur_reduces_high_frequency_edges():
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    frame[:, 32:] = 255

    result = degrade(frame, "blur", 0.5)

    assert result.shape == frame.shape
    assert result.dtype == np.uint8
    assert np.count_nonzero(result[:, 30:34]) > 0


def test_degrade_noise_is_reproducible_with_seeded_generators():
    frame = np.full((32, 32, 3), 127, dtype=np.uint8)

    result_a = degrade(frame, "noise", 0.5, np.random.default_rng(42))
    result_b = degrade(frame, "noise", 0.5, np.random.default_rng(42))

    assert np.array_equal(result_a, result_b)
    assert not np.array_equal(result_a, frame)


@pytest.mark.parametrize(
    ("kind", "level", "error", "message"),
    [
        ("invalid", 0.5, ValueError, "kind"),
        ("dark", -0.1, ValueError, "level"),
        ("dark", 1.1, ValueError, "level"),
        ("dark", float("nan"), ValueError, "level"),
        ("dark", True, ValueError, "level"),
    ],
)
def test_degrade_rejects_invalid_parameters(kind, level, error, message):
    frame = np.zeros((10, 10, 3), dtype=np.uint8)

    with pytest.raises(error, match=message):
        degrade(frame, kind, level)
