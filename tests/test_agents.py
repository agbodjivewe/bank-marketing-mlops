"""Tests des agents Data et Training, sans serveur MinIO (envoi simulé)."""

from pathlib import Path
from typing import List, Tuple

import pytest

from src.agents.data_agent import run_data_agent
from src.agents.training_agent import run_training_agent
from src.data.data_versioning import compute_sha256
from src.storage import minio_client
from tests.test_data_preparation import make_bank_df


@pytest.fixture
def uploads(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> List[Tuple[str, str]]:
    """Remplace l'envoi vers MinIO par une liste des envois demandés."""
    sent: List[Tuple[str, str]] = []

    def fake_upload(bucket, object_name, file_path, content_type="application/octet-stream"):
        assert Path(file_path).is_file(), f"fichier absent : {file_path}"
        sent.append((bucket, object_name))

    monkeypatch.setattr(minio_client, "upload_file", fake_upload)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())
    return sent


@pytest.fixture
def state(tmp_path: Path) -> dict:
    raw = tmp_path / "bank-full.csv"
    make_bank_df(n=100, n_yes=30).to_csv(raw, sep=";", index=False)
    return {"raw_data_path": str(raw), "artifacts_dir": str(tmp_path / "artifacts")}


def test_data_agent_prepares_and_uploads(state: dict, uploads: list) -> None:
    update = run_data_agent(state)

    sha = compute_sha256(state["raw_data_path"])
    assert update["dataset_sha256"] == sha
    assert update["dataset_uri"] == f"s3://datasets/processed/{sha}/"
    assert "status" not in update and "errors" not in update
    assert ("datasets", f"raw/{sha}/bank-full.csv") in uploads
    assert ("datasets", f"processed/{sha}/metadata.json") in uploads
    assert len(uploads) == 5


def test_data_agent_reports_failure(state: dict, uploads: list) -> None:
    update = run_data_agent({**state, "raw_data_path": "introuvable.csv"})
    assert update["status"] == "failed"
    assert update["errors"][0].startswith("Agent Data")
    assert uploads == []


def test_training_agent_trains_and_uploads(state: dict, uploads: list) -> None:
    state.update(run_data_agent(state))
    update = run_training_agent(state)

    run_id = update["model_run_id"]
    assert "errors" not in update
    assert update["model_uri"] == f"s3://models/{run_id}/model.joblib"
    assert len(update["model_sha256"]) == 64
    assert set(update["metrics"]) >= {"f1", "precision", "recall", "pr_auc"}
    assert ("models", f"{run_id}/model.joblib") in uploads
    assert ("models", f"{run_id}/training_result.json") in uploads


def test_training_agent_requires_data_agent(uploads: list) -> None:
    update = run_training_agent({})
    assert update["status"] == "failed"
    assert "Agent Data" in update["errors"][0]
    assert uploads == []


def test_data_agent_reads_a_dataset_deposited_in_minio(state: dict, uploads: list,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    """Étape 1 du cahier des charges : nouveau jeu de données déposé dans MinIO."""
    downloaded = []

    def fake_download(bucket, object_name, destination_path):
        downloaded.append((bucket, object_name))
        Path(destination_path).parent.mkdir(parents=True, exist_ok=True)
        Path(destination_path).write_bytes(Path(state["raw_data_path"]).read_bytes())

    monkeypatch.setattr(minio_client, "download_file", fake_download)
    update = run_data_agent({**state, "raw_data_path": "s3://datasets/incoming/nouveau.csv"})

    assert downloaded == [("datasets", "incoming/nouveau.csv")]
    sha = compute_sha256(state["raw_data_path"])
    assert update["dataset_sha256"] == sha
    assert ("datasets", f"raw/{sha}/nouveau.csv") in uploads


@pytest.mark.parametrize("uri", [
    "s3://models/incoming/x.csv",          # autre bucket
    "s3://datasets/raw/x.csv",             # hors du dossier incoming/
    "s3://datasets/incoming/../x.csv",     # traversée
    "s3://datasets/incoming/x.exe",        # pas un CSV
])
def test_data_agent_refuses_other_minio_locations(state: dict, uploads: list, uri: str,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(minio_client, "download_file",
                        lambda *a, **k: pytest.fail("téléchargement non autorisé"))
    update = run_data_agent({**state, "raw_data_path": uri})
    assert update["status"] == "failed"
    assert "Dépôt MinIO refusé" in update["errors"][0]


def test_deposit_sends_the_csv_to_incoming(tmp_path: Path, uploads: list) -> None:
    from src.data.deposit import deposit

    csv = tmp_path / "bank.csv"
    csv.write_text("a;b\n1;2\n", encoding="utf-8")
    assert deposit(csv) == "s3://datasets/incoming/bank.csv"
    assert uploads == [("datasets", "incoming/bank.csv")]
    with pytest.raises(ValueError):
        deposit(tmp_path / "absent.csv")
