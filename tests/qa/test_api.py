import json

import pytest
from fastapi.testclient import TestClient

from src.agents.qa_agent import write_json
from src.api.main import app

SHA = "a" * 64


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("QA_REPORTS_DIR", str(tmp_path))
    return TestClient(app)


def write_run(base_dir, run_id="run-1", gate="PASS"):
    report = {
        "run_id": run_id,
        "status": "success",
        "created_at": "2026-12-09T10:00:00Z",
        "model": {"name": "test-model", "sha256": SHA},
        "metrics": {"f1": 0.82, "precision": 0.8, "recall": 0.84, "pr_auc": 0.88},
    }
    decision = {
        "run_id": run_id,
        "model_sha256": SHA,
        "decision": gate,
        "config_sha256": "c" * 64,
        "checks": [],
    }
    write_json(report, base_dir / run_id / "qa_report.json")
    write_json(decision, base_dir / run_id / "gate_decision.json")
    return report, decision


def test_list_runs(client, tmp_path):
    write_run(tmp_path)

    response = client.get("/api/runs")

    assert response.status_code == 200
    assert response.json()[0]["run_id"] == "run-1"
    assert response.json()[0]["state"] == "EN_ATTENTE"


def test_get_run_detail(client, tmp_path):
    write_run(tmp_path)

    response = client.get("/api/runs/run-1")

    assert response.status_code == 200
    assert response.json()["report"]["model"]["sha256"] == SHA
    assert response.json()["decision"]["decision"] == "PASS"


def test_run_absent_renvoie_404(client):
    assert client.get("/api/runs/unknown").status_code == 404


def test_run_id_invalide_renvoie_400(client):
    response = client.get("/api/runs/invalid.id")

    assert response.status_code == 400


def test_approbation_acceptee_sur_run_en_attente(client, tmp_path):
    write_run(tmp_path)

    response = client.post("/api/runs/run-1/approval", json={
        "verdict": "APPROVED", "approver": "Mouhamed", "comment": "",
    })

    assert response.status_code == 200
    approval = json.loads((tmp_path / "run-1" / "approval.json").read_text(encoding="utf-8"))
    assert approval["verdict"] == "APPROVED"
    assert approval["model_sha256"] == SHA


def test_approbation_refusee_sur_gate_fail(client, tmp_path):
    write_run(tmp_path, gate="FAIL")

    response = client.post("/api/runs/run-1/approval", json={
        "verdict": "APPROVED", "approver": "Mouhamed", "comment": "",
    })

    assert response.status_code == 400
    assert "Quality Gate" in response.json()["detail"]


def test_rejet_sans_commentaire_refuse(client, tmp_path):
    write_run(tmp_path)

    response = client.post("/api/runs/run-1/approval", json={
        "verdict": "REJECTED", "approver": "Mouhamed", "comment": "   ",
    })

    assert response.status_code == 400
    assert "commentaire" in response.json()["detail"]
    assert not (tmp_path / "run-1" / "approval.json").exists()


def test_double_decision_renvoie_409(client, tmp_path):
    write_run(tmp_path)
    payload = {"verdict": "APPROVED", "approver": "Mouhamed", "comment": ""}
    assert client.post("/api/runs/run-1/approval", json=payload).status_code == 200

    response = client.post("/api/runs/run-1/approval", json=payload)

    assert response.status_code == 409


def _live_progress(reports, run_id):
    from src.orchestration import progress
    state = {"pipeline_run_id": run_id, "artifacts_dir": str(reports.parent)}
    progress.update(state, step="gate", status="ok", detail="PASS")
    progress.update(state, step="approval", status="waiting", run_status="awaiting_approval")
    return reports / run_id / "progress.json"


@pytest.mark.parametrize("verdict, light, status, release", [
    ("APPROVED", "ok", "approved", "pending"),
    ("REJECTED", "failed", "rejected", "blocked"),
])
def test_decision_lights_the_live_page(tmp_path, monkeypatch, verdict, light, status, release):
    reports = tmp_path / "reports"
    monkeypatch.setenv("QA_REPORTS_DIR", str(reports))
    write_run(reports)
    path = _live_progress(reports, "run-1")

    response = TestClient(app).post("/api/runs/run-1/approval",
                                    json={"verdict": verdict, "approver": "Membre 3",
                                          "comment": "test des voyants"})

    assert response.status_code == 200
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["steps"]["approval"]["status"] == light
    assert data["steps"]["release"]["status"] == release
    assert data["status"] == status


def test_decision_on_a_run_without_live_page_creates_nothing(tmp_path, monkeypatch):
    reports = tmp_path / "reports"
    monkeypatch.setenv("QA_REPORTS_DIR", str(reports))
    write_run(reports)

    TestClient(app).post("/api/runs/run-1/approval", json={"verdict": "APPROVED", "approver": "M3"})

    assert not (reports / "run-1" / "progress.json").exists()
