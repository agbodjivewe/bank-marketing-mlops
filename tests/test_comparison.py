"""Tests de la comparaison classique / agentique (données synthétiques, MinIO simulé)."""

from pathlib import Path
from typing import List, Tuple

import pytest

from src.comparison.agentic_pipeline import run_agentic
from src.comparison.benchmark import _tamper_train
from src.comparison.classic_pipeline import run_classic
from src.storage import minio_client
from tests.test_data_preparation import make_bank_df

RUN_ID = "20261213T100000Z-test01"


@pytest.fixture
def uploads(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> List[Tuple[str, str]]:
    sent: List[Tuple[str, str]] = []

    def fake_upload(bucket, object_name, file_path, content_type="application/octet-stream"):
        assert Path(file_path).is_file(), f"fichier absent : {file_path}"
        sent.append((bucket, object_name))

    monkeypatch.setattr(minio_client, "upload_file", fake_upload)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())
    return sent


@pytest.fixture
def raw(tmp_path: Path) -> Path:
    path = tmp_path / "bank-full.csv"
    make_bank_df(n=100, n_yes=30).to_csv(path, sep=";", index=False)
    return path


def test_both_approaches_reach_the_same_decision(raw: Path, tmp_path: Path, uploads: list) -> None:
    classic = run_classic(raw, tmp_path / "classic", RUN_ID)
    state = run_agentic(raw, tmp_path / "agentic", RUN_ID)

    assert state["status"] in {"gate_failed", "awaiting_approval"}
    assert state["gate_decision"] == classic["gate_decision"]
    assert state["dataset_sha256"] == classic["dataset_sha256"]
    assert state.get("errors", []) == []
    # Une ligne de trace par agent, puis la conclusion
    assert [line.split(" :")[0] for line in state["trace"][:3]] == [
        "Agent Data", "Agent Training", "Agent QA + Quality Gate"]
    assert ("reports", f"{RUN_ID}/gate_decision.json") in uploads


def test_missing_file_crashes_classic_but_stops_agentic_cleanly(
    tmp_path: Path, uploads: list
) -> None:
    absent = tmp_path / "absent.csv"
    with pytest.raises(FileNotFoundError):
        run_classic(absent, tmp_path / "classic", RUN_ID)

    state = run_agentic(absent, tmp_path / "agentic", RUN_ID)
    assert state["status"] == "failed"
    assert state["current_step"] == "data"
    assert len(state["errors"]) == 1 and state["errors"][0].startswith("Agent Data")
    assert "model_sha256" not in state  # Training n'a jamais tourné
    assert (tmp_path / "agentic" / "reports" / RUN_ID / "failure.json").is_file()
    assert uploads == []


def test_tampered_train_is_caught_by_the_training_agent(
    raw: Path, tmp_path: Path, uploads: list
) -> None:
    with pytest.raises(ValueError, match="SHA-256"):
        run_classic(raw, tmp_path / "classic", RUN_ID, after_data=_tamper_train)

    state = run_agentic(raw, tmp_path / "agentic", RUN_ID, after_data=_tamper_train)
    assert state["status"] == "failed"
    assert state["current_step"] == "training"
    assert "SHA-256" in state["errors"][0]
    assert state["trace"][0].startswith("Agent Data : OK")
