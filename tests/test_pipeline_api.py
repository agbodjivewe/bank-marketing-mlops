"""Tests des routes de pilotage du pipeline (graphes simulés : le vrai graphe est
testé dans tests/test_orchestration.py)."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api import pipeline_routes
from src.api.main import app

RUN_ID = "20261214T120000Z-abc123"


class FakeGraph:
    def __init__(self, result: dict):
        self.result = result
        self.received = None

    def invoke(self, state: dict) -> dict:
        self.received = state
        return {**state, **self.result}


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "bank.csv").write_text("age;y\n30;no\n", encoding="utf-8")
    (raw / "notes.txt").write_text("x", encoding="utf-8")
    (tmp_path / "secret.csv").write_text("x", encoding="utf-8")
    monkeypatch.setenv("RAW_DATA_DIR", str(raw))
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path / "artifacts"))

    graphs = {
        "pipeline": FakeGraph({"status": "gate_failed", "gate_decision": "FAIL",
                               "model_sha256": "f" * 64}),
        "release": FakeGraph({"status": "awaiting_approval", "approval_status": "PENDING"}),
    }
    monkeypatch.setattr(pipeline_routes, "build_pipeline_graph", lambda: graphs["pipeline"])
    monkeypatch.setattr(pipeline_routes, "build_release_graph", lambda: graphs["release"])
    return tmp_path, graphs


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def test_health(client) -> None:
    assert client.get("/api/health").json()["status"] == "healthy"


def test_pipeline_runs_phase1_on_a_csv_under_data_raw(client, env) -> None:
    tmp_path, graphs = env
    response = client.post("/api/pipeline",
                           json={"raw_data_path": str(tmp_path / "data" / "raw" / "bank.csv")})
    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "gate_failed"
    assert pipeline_routes.RUN_ID_PATTERN.fullmatch(body["pipeline_run_id"])
    assert graphs["pipeline"].received["status"] == "running"


@pytest.mark.parametrize("name, code", [
    ("../../secret.csv", 400),   # hors de data/raw
    ("notes.txt", 400),          # pas un CSV
    ("absent.csv", 404),
])
def test_pipeline_refuses_bad_dataset_paths(client, env, name, code) -> None:
    tmp_path, graphs = env
    path = tmp_path / "data" / "raw" / name
    assert client.post("/api/pipeline", json={"raw_data_path": str(path)}).status_code == code
    assert graphs["pipeline"].received is None


def test_run_state_and_release(client, env) -> None:
    tmp_path, graphs = env
    folder = tmp_path / "artifacts" / "reports" / RUN_ID
    folder.mkdir(parents=True)
    (folder / "pipeline_state.json").write_text(json.dumps({"status": "gate_failed"}),
                                                encoding="utf-8")

    assert client.get(f"/api/pipeline/{RUN_ID}").json()["state"]["status"] == "gate_failed"
    body = client.post(f"/api/release/{RUN_ID}").json()
    assert body["approval_status"] == "PENDING"
    assert graphs["release"].received["pipeline_run_id"] == RUN_ID


def test_unknown_or_invalid_run_ids_are_refused(client, env) -> None:
    _, graphs = env
    assert client.get(f"/api/pipeline/{RUN_ID}").status_code == 404
    assert client.post("/api/release/..%2F..%2Fetc").status_code in (400, 404)
    assert client.post("/api/release/pas-un-id").status_code == 400
    assert graphs["release"].received is None


def test_qa_routes_are_still_served(client, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("QA_REPORTS_DIR", str(tmp_path))
    assert client.get("/api/runs").status_code == 200


def _write_progress(tmp_path: Path, run_id: str, status: str) -> Path:
    folder = tmp_path / "artifacts" / "reports" / run_id
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "progress.json"
    path.write_text(json.dumps({"pipeline_run_id": run_id, "status": status, "steps": {}}),
                    encoding="utf-8")
    return path


def test_live_progress_returns_the_most_recent_run(client, env) -> None:
    import os

    tmp_path, _ = env
    assert client.get("/api/live").status_code == 404  # aucun run encore
    old = _write_progress(tmp_path, "20261214T100000Z-aaaaaa", "gate_failed")
    _write_progress(tmp_path, RUN_ID, "running")
    os.utime(old, (1, 1))  # l'ancien run est plus vieux
    _write_progress(tmp_path, "pas-un-run", "running")  # dossier ignoré

    assert client.get("/api/live").json()["pipeline_run_id"] == RUN_ID


def test_run_progress_by_id(client, env) -> None:
    tmp_path, _ = env
    assert client.get(f"/api/pipeline/{RUN_ID}/progress").status_code == 404
    _write_progress(tmp_path, RUN_ID, "awaiting_approval")
    assert client.get(f"/api/pipeline/{RUN_ID}/progress").json()["status"] == "awaiting_approval"
    assert client.get("/api/pipeline/..%2Fsecret/progress").status_code in {400, 404}
    assert client.get("/api/pipeline/pas-un-run/progress").status_code == 400
