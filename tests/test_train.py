"""Tests de l'entraînement (données synthétiques, MLflow dans un dossier temporaire)."""

from pathlib import Path

import joblib
import pandas as pd
import pytest

from src.data.data_preparation import prepare_dataset
from src.data.data_versioning import compute_sha256
from src.models.train import evaluate, train_model
from tests.test_data_preparation import make_bank_df


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())
    raw = tmp_path / "bank-full.csv"
    make_bank_df(n=100, n_yes=30).to_csv(raw, sep=";", index=False)
    metadata = prepare_dataset(raw, output_dir=tmp_path / "data")
    return tmp_path / "data" / metadata["raw"]["sha256"]


def test_train_model_is_traceable_and_reproducible(data_dir: Path, tmp_path: Path) -> None:
    first = train_model(data_dir, output_dir=tmp_path / "models")
    second = train_model(data_dir, output_dir=tmp_path / "models")

    folder = tmp_path / "models" / first["mlflow_run_id"]
    assert (folder / "training_result.json").is_file()
    assert compute_sha256(folder / "model.joblib") == first["model_sha256"]
    assert first["dataset_sha256"] == data_dir.name

    # Deux entraînements donnent le même modèle et les mêmes scores
    assert first["model_name"] == second["model_name"]
    assert first["test_metrics"] == pytest.approx(second["test_metrics"])

    # Le modèle sauvegardé se recharge et redonne les mêmes scores
    reloaded = joblib.load(folder / "model.joblib")
    assert evaluate(reloaded, pd.read_csv(data_dir / "test.csv")) == pytest.approx(
        first["test_metrics"]
    )


def test_modified_data_is_rejected(data_dir: Path, tmp_path: Path) -> None:
    with open(data_dir / "train.csv", "a", encoding="utf-8") as f:
        f.write("ligne ajoutée\n")
    with pytest.raises(ValueError, match="SHA-256"):
        train_model(data_dir, output_dir=tmp_path / "models")
    assert not (tmp_path / "models").exists()

def test_model_card_records_code_and_author(data_dir: Path, tmp_path: Path,
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    """Registre : dataset, code (commit Git), métriques et auteur (cahier des charges §2.3)."""
    monkeypatch.setenv("PIPELINE_AUTHOR", "Équipe test")
    result = train_model(data_dir, output_dir=tmp_path / "models")

    assert result["author"] == "Équipe test"
    assert result["git_commit"] != ""
    assert isinstance(result["code_modified"], bool)
    assert result["trained_at"].endswith("Z")
    assert result["dataset_sha256"] and result["test_metrics"]
