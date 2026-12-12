"""Tests de l'entraînement (données synthétiques, MLflow dans un dossier temporaire)."""

from pathlib import Path

import joblib
import pandas as pd
import pytest

from src.data.data_preparation import prepare_dataset
from src.data.data_versioning import compute_sha256
from src.models.group_thresholds import GroupThresholdClassifier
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

def test_decision_policy_is_recorded_and_applied(data_dir: Path, tmp_path: Path) -> None:
    result = train_model(data_dir, output_dir=tmp_path / "models")
    policy = result["decision_policy"]
    model = joblib.load(tmp_path / "models" / result["mlflow_run_id"] / "model.joblib")

    assert policy["type"] in {"per_group_threshold", "single_threshold"}
    if policy["type"] == "per_group_threshold":
        assert isinstance(model, GroupThresholdClassifier)
        assert model.thresholds == policy["thresholds"]
        assert policy["cv_oof_metrics"]["selection_gap"] <= policy["constraints"]["max_selection_gap"]
    else:
        assert not isinstance(model, GroupThresholdClassifier)


def test_group_thresholds_can_be_disabled(data_dir: Path, tmp_path: Path) -> None:
    result = train_model(data_dir, output_dir=tmp_path / "models", group_thresholds=False)
    model = joblib.load(tmp_path / "models" / result["mlflow_run_id"] / "model.joblib")
    assert result["decision_policy"]["type"] == "single_threshold"
    assert not isinstance(model, GroupThresholdClassifier)
