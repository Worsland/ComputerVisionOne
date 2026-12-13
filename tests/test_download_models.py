"""Tests du téléchargement atomique du modèle sans accès réseau."""

import sys
from io import BytesIO
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import download_models


def test_download_model_ecrit_les_octets_recus(tmp_path, monkeypatch):
    monkeypatch.setattr(
        download_models, "urlopen", lambda *args, **kwargs: BytesIO(b"model data")
    )
    output = tmp_path / "models" / "face.task"

    result = download_models.download_model(output)

    assert result == output
    assert output.read_bytes() == b"model data"


def test_download_model_ne_remplace_pas_un_fichier_sans_force(tmp_path):
    output = tmp_path / "face.task"
    output.write_bytes(b"existing")

    with pytest.raises(FileExistsError, match="--force"):
        download_models.download_model(output)

    assert output.read_bytes() == b"existing"


def test_download_model_nettoie_le_fichier_temporaire_en_cas_d_erreur(
    tmp_path, monkeypatch
):
    def fail(*args, **kwargs):
        raise OSError("network unavailable")

    monkeypatch.setattr(download_models, "urlopen", fail)
    output = tmp_path / "face.task"

    with pytest.raises(OSError, match="network unavailable"):
        download_models.download_model(output)

    assert not output.exists()
    assert list(tmp_path.iterdir()) == []
