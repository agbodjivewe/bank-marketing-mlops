"""Tests de progress.json : les voyants de la page « Pipeline en direct »."""

import json
from pathlib import Path

from src.orchestration import progress
from src.orchestration.graph import build_pipeline_graph
from src.qa.approval import create_approval, save_approval
from tests.test_orchestration import RUN_ID, gated_run, run_phase1, run_phase2, uploads  # noqa: F401
from tests.test_data_preparation import make_bank_df


def read(tmp_path: Path) -> dict:
    path = tmp_path / "artifacts" / "reports" / RUN_ID / progress.PROGRESS_FILE
    return json.loads(path.read_text(encoding="utf-8"))


def lights(data: dict) -> dict:
    return {key: step["status"] for key, step in data["steps"].items()}


def test_phase1_lights_every_agent_and_the_gate(tmp_path: Path, uploads: list) -> None:
    raw = tmp_path / "bank-full.csv"
    make_bank_df(n=100, n_yes=30).to_csv(raw, sep=";", index=False)

    state = run_phase1(tmp_path, raw)
    data = read(tmp_path)

    assert data["status"] == state["status"]
    assert [lights(data)[k] for k in ("data", "training", "qa")] == ["ok", "ok", "ok"]
    assert all(data["steps"][k]["duration_s"] is not None for k in ("data", "training", "qa"))
    if state["status"] == "gate_failed":
        assert lights(data)["gate"] == "failed"
        assert lights(data)["approval"] == lights(data)["release"] == "blocked"
    else:
        assert lights(data)["gate"] == "ok"
        assert lights(data)["approval"] == "waiting"
        assert lights(data)["release"] == "pending"
    assert data["trace"] == state["trace"]
    assert "finished_at" in data


def test_failed_agent_turns_red_and_later_steps_are_blocked(tmp_path: Path) -> None:
    def broken_data_agent(state):
        return {"current_step": "data", "status": "failed", "errors": ["Agent Data : fichier absent"]}

    build_pipeline_graph(data_agent=broken_data_agent).invoke({
        "pipeline_run_id": RUN_ID, "raw_data_path": "absent.csv",
        "artifacts_dir": str(tmp_path / "artifacts"), "status": "running",
    })
    data = read(tmp_path)

    assert data["status"] == "failed"
    assert lights(data) == {"data": "failed", "training": "blocked", "qa": "blocked",
                            "gate": "blocked", "approval": "blocked", "release": "blocked"}
    assert "! Agent Data : fichier absent" in data["trace"]


def lights_after_phase2(artifacts: Path) -> dict:
    run_phase2(artifacts)
    return read(artifacts.parent)


def test_phase2_without_approval_waits_for_a_human(gated_run, uploads: list) -> None:  # noqa: F811
    artifacts, _, _, _ = gated_run()

    data = lights_after_phase2(artifacts)

    assert data["phase"] == "release"
    assert [lights(data)[k] for k in ("data", "training", "qa", "gate")] == ["ok"] * 4
    assert lights(data)["approval"] == "waiting"
    assert lights(data)["release"] == "pending"
    assert data["status"] == "awaiting_approval"


def test_phase2_approved_model_lights_the_release(gated_run, uploads: list) -> None:  # noqa: F811
    artifacts, report, decision, _ = gated_run()
    save_approval(create_approval(report, decision, "APPROVED", "Membre 1"), artifacts / "reports")

    data = lights_after_phase2(artifacts)

    assert lights(data)["approval"] == "ok"
    assert lights(data)["release"] == "ok"
    assert data["status"] in {"release_authorized", "released"}


def test_phase2_rejected_model_turns_the_approval_red(gated_run, uploads: list) -> None:  # noqa: F811
    artifacts, report, decision, _ = gated_run()
    save_approval(create_approval(report, decision, "REJECTED", "Membre 3", "équité"),
                  artifacts / "reports")

    data = lights_after_phase2(artifacts)

    assert lights(data)["approval"] == "failed"
    assert lights(data)["release"] == "blocked"
    assert data["status"] == "rejected"


def test_progress_never_breaks_the_pipeline(tmp_path: Path) -> None:
    blocked = tmp_path / "artifacts"
    blocked.write_text("un fichier à la place du dossier", encoding="utf-8")

    progress.update({"pipeline_run_id": RUN_ID, "artifacts_dir": str(blocked)},
                    step="data", status="running")  # ne lève pas d'exception
    progress.update({}, step="data", status="running")  # pas d'identifiant : rien n'est écrit
