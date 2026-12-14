"""Tests du registre du modèle en production (src/models/registry.py)."""
from pathlib import Path

import pytest

from src.models import registry
from src.storage import minio_client


@pytest.fixture(autouse=True)
def no_minio(monkeypatch):
    sent = []
    monkeypatch.setattr(minio_client, "upload_file", lambda b, o, f, **k: sent.append((b, o)))
    return sent


def entry(sha):
    return {"pipeline_run_id": f"run-{sha[0]}", "model_run_id": f"m{sha[0]}", "model_sha256": sha}


def test_new_model_keeps_the_old_one_as_previous(tmp_path: Path, no_minio) -> None:
    registry.record_production(tmp_path, entry("a" * 64))
    record = registry.record_production(tmp_path, entry("b" * 64))
    assert record["previous"]["model_sha256"] == "a" * 64
    assert "previous" not in record["previous"]  # un seul niveau d'historique
    assert no_minio == [("models", "production.json")] * 2


def test_redeploying_the_same_model_keeps_the_real_previous(tmp_path: Path) -> None:
    registry.record_production(tmp_path, entry("a" * 64))
    registry.record_production(tmp_path, entry("b" * 64))
    record = registry.record_production(tmp_path, entry("b" * 64))
    assert record["previous"]["model_sha256"] == "a" * 64


def test_restore_previous(tmp_path: Path) -> None:
    registry.record_production(tmp_path, entry("a" * 64))
    registry.record_production(tmp_path, entry("b" * 64))
    restored = registry.restore_previous(tmp_path)
    assert restored["model_sha256"] == "a" * 64
    assert registry.load_production(tmp_path)["restored_from"] == "b" * 64
    with pytest.raises(ValueError, match="rien à rétablir"):
        registry.restore_previous(tmp_path)
