"""Release automatique après approbation humaine (AUTO_RELEASE=1)."""

import json

import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.orchestration import auto_release
from tests.qa.test_api import _live_progress, write_run


@pytest.fixture
def launched(monkeypatch):
    """Remplace le lancement réel du processus : on note seulement la commande."""
    calls = []

    class FakePopen:
        def __init__(self, command, **kwargs):
            calls.append(command)

    monkeypatch.setattr(auto_release.subprocess, "Popen", FakePopen)
    return calls


def _approve(reports, verdict="APPROVED"):
    return TestClient(app).post("/api/runs/run-1/approval",
                                json={"verdict": verdict, "approver": "Membre 1",
                                      "comment": "test release automatique"})


def _real_run(tmp_path, monkeypatch):
    reports = tmp_path / "reports"
    monkeypatch.setenv("QA_REPORTS_DIR", str(reports))
    write_run(reports)
    (reports / "run-1" / "pipeline_state.json").write_text("{}", encoding="utf-8")
    return reports


def test_approval_launches_phase_2(tmp_path, monkeypatch, launched) -> None:
    monkeypatch.setenv("AUTO_RELEASE", "1")
    reports = _real_run(tmp_path, monkeypatch)
    path = _live_progress(reports, "run-1")

    assert _approve(reports).status_code == 200

    assert len(launched) == 1
    assert launched[0][-5:] == ["release", "--run-id", "run-1", "--artifacts-dir", str(tmp_path)]
    trace = json.loads(path.read_text(encoding="utf-8"))["trace"]
    assert any("lancée automatiquement" in line for line in trace)


def test_rejection_launches_nothing(tmp_path, monkeypatch, launched) -> None:
    monkeypatch.setenv("AUTO_RELEASE", "1")
    reports = _real_run(tmp_path, monkeypatch)
    assert _approve(reports, "REJECTED").status_code == 200
    assert launched == []


def test_disabled_by_default(tmp_path, monkeypatch, launched) -> None:
    monkeypatch.delenv("AUTO_RELEASE", raising=False)
    reports = _real_run(tmp_path, monkeypatch)
    assert _approve(reports).status_code == 200
    assert launched == []


def test_demo_run_without_pipeline_state_is_not_released(tmp_path, monkeypatch, launched) -> None:
    monkeypatch.setenv("AUTO_RELEASE", "1")
    reports = tmp_path / "reports"
    monkeypatch.setenv("QA_REPORTS_DIR", str(reports))
    write_run(reports)
    assert _approve(reports).status_code == 200
    assert launched == []


def test_lock_prevents_a_second_release(tmp_path, monkeypatch, launched) -> None:
    monkeypatch.setenv("AUTO_RELEASE", "1")
    (tmp_path / "reports" / "run-1").mkdir(parents=True)
    auto_release.launch("run-1", tmp_path / "reports")
    auto_release.launch("run-1", tmp_path / "reports")
    assert len(launched) == 1
