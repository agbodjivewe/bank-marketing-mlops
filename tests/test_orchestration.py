
"""Tests des graphes LangGraph (données synthétiques, MinIO simulé).

Reprend les 5 scénarios de l'ancien src/orchestration/test_graph.py du membre 2 :
approbation valide, modèle rejeté, approbation en attente, hash différent,
Quality Gate en échec ; plus l'arrêt sur échec d'un agent.
"""

import json
from pathlib import Path
from typing import List, Tuple

import pytest

from src.data.data_versioning import compute_sha256
from src.orchestration.graph import build_pipeline_graph, build_release_graph
from src.qa.approval import create_approval, save_approval
from src.storage import minio_client
from tests.test_data_preparation import make_bank_df

RUN_ID = "20261213T120000Z-orch01"


@pytest.fixture
def uploads(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> List[Tuple[str, str]]:
    sent: List[Tuple[str, str]] = []

    def fake_upload(bucket, object_name, file_path, content_type="application/octet-stream"):
        assert Path(file_path).is_file(), f"fichier absent : {file_path}"
        sent.append((bucket, object_name))

    def fake_download(bucket, object_name, destination_path):
        folders = {
            "models": "models",
            "reports": "reports",
        }

        assert bucket in folders, f"Bucket inconnu : {bucket}"

        source = tmp_path / "artifacts" / folders[bucket] / object_name
        destination = Path(destination_path)

        assert source.is_file(), f"Fichier source absent : {source}"

        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())

    monkeypatch.setattr(minio_client, "upload_file", fake_upload)
    monkeypatch.setattr(minio_client, "download_file", fake_download)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())

    return sent


def run_phase1(tmp_path: Path, raw: Path) -> dict:
    return build_pipeline_graph().invoke({
        "pipeline_run_id": RUN_ID,
        "raw_data_path": str(raw),
        "artifacts_dir": str(tmp_path / "artifacts"),
        "status": "running",
    })


def test_phase1_runs_all_agents_and_saves_a_summary(tmp_path: Path, uploads: list) -> None:
    raw = tmp_path / "bank-full.csv"
    make_bank_df(n=100, n_yes=30).to_csv(raw, sep=";", index=False)

    state = run_phase1(tmp_path, raw)

    assert state["status"] in {"gate_failed", "awaiting_approval"}
    assert state.get("errors", []) == []
    assert [line.split(" :")[0] for line in state["trace"][:3]] == [
        "Agent Data",
        "Agent Training",
        "Agent QA + Quality Gate",
    ]

    folder = tmp_path / "artifacts" / "reports" / RUN_ID
    summary = json.loads(
        (folder / "pipeline_state.json").read_text(encoding="utf-8")
    )

    assert summary["model_sha256"] == state["model_sha256"]
    assert (folder / "qa_report.json").is_file()
    assert (folder / "gate_decision.json").is_file()
    assert ("reports", f"{RUN_ID}/gate_decision.json") in uploads


def test_phase1_stops_and_notifies_when_an_agent_fails(
    tmp_path: Path, uploads: list
) -> None:
    state = run_phase1(tmp_path, tmp_path / "absent.csv")

    assert state["status"] == "failed"
    assert state["current_step"] == "data"
    assert len(state["errors"]) == 1
    assert "model_sha256" not in state

    failure = (
        tmp_path / "artifacts" / "reports" / RUN_ID / "failure.json"
    )

    assert json.loads(failure.read_text(encoding="utf-8"))["failed_step"] == "data"
    assert uploads == []


# ---------- Phase 2 : un run déjà passé par le Gate, fabriqué à la main ----------

@pytest.fixture
def gated_run(tmp_path: Path):
    """Crée modèle, résumé, rapport QA et décision du Gate pour un run donné."""

    def make(gate: str = "PASS"):
        artifacts = tmp_path / "artifacts"

        model = artifacts / "models" / "mlflow-run" / "model.joblib"
        model.parent.mkdir(parents=True)
        model.write_bytes(b"faux modele")

        sha = compute_sha256(model)

        folder = artifacts / "reports" / RUN_ID
        folder.mkdir(parents=True)

        report = {
            "run_id": RUN_ID,
            "status": "success",
            "model": {"sha256": sha},
        }

        decision = {
            "run_id": RUN_ID,
            "model_sha256": sha,
            "decision": gate,
            "config_sha256": "cfg",
        }

        files = [
            ("qa_report.json", report),
            ("gate_decision.json", decision),
            (
                "pipeline_state.json",
                {
                    "model_run_id": "mlflow-run",
                    "model_sha256": sha,
                },
            ),
        ]

        for name, data in files:
            (folder / name).write_text(
                json.dumps(data),
                encoding="utf-8",
            )

        return artifacts, report, decision, model

    return make


def run_phase2(artifacts: Path) -> dict:
    return build_release_graph().invoke({
        "pipeline_run_id": RUN_ID,
        "artifacts_dir": str(artifacts),
    })


def test_valid_approval_authorizes_release(gated_run, uploads: list) -> None:
    artifacts, report, decision, _ = gated_run()

    save_approval(
        create_approval(report, decision, "APPROVED", "Membre 1"),
        artifacts / "reports",
    )

    state = run_phase2(artifacts)

    assert state["approval_status"] == "APPROVED"
    assert state["release_status"] in {"AUTHORIZED", "RELEASED"}
    assert ("reports", f"{RUN_ID}/approval.json") in uploads


def test_rejected_model_is_not_released(gated_run, uploads: list) -> None:
    artifacts, report, decision, _ = gated_run()

    save_approval(
        create_approval(
            report,
            decision,
            "REJECTED",
            "Membre 3",
            "écart d'équité",
        ),
        artifacts / "reports",
    )

    state = run_phase2(artifacts)

    assert state["status"] == "rejected"
    assert "release_status" not in state


def test_missing_approval_keeps_waiting(gated_run, uploads: list) -> None:
    artifacts, _, _, _ = gated_run()

    state = run_phase2(artifacts)

    assert state["status"] == "awaiting_approval"
    assert "release_status" not in state


def test_model_replaced_after_approval_is_refused(
    gated_run, uploads: list
) -> None:
    artifacts, report, decision, model = gated_run()

    save_approval(
        create_approval(report, decision, "APPROVED", "Membre 1"),
        artifacts / "reports",
    )

    model.write_bytes(b"autre modele")

    state = run_phase2(artifacts)

    assert state["status"] == "approval_invalid"
    assert state["approval_status"] == "INVALID"
    assert "release_status" not in state


def test_gate_fail_cannot_be_approved(gated_run) -> None:
    _, report, decision, _ = gated_run(gate="FAIL")

    with pytest.raises(ValueError, match="PASS"):
        create_approval(report, decision, "APPROVED", "Membre 1")


def test_release_failure_stops_and_notifies(
    gated_run, uploads: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MinIO tombe pendant le Release : arrêt, notification, résumé de phase 1 intact."""
    artifacts, report, decision, _ = gated_run()
    save_approval(
        create_approval(report, decision, "APPROVED", "Membre 1"),
        artifacts / "reports",
    )

    def minio_down(*args, **kwargs):
        raise ConnectionError("MinIO injoignable")

    monkeypatch.setattr(minio_client, "download_file", minio_down)

    state = run_phase2(artifacts)

    assert state["status"] == "failed"
    assert state["release_status"] == "FAILED"
    assert "MinIO injoignable" in state["errors"][0]
    folder = artifacts / "reports" / RUN_ID
    failure = json.loads((folder / "failure.json").read_text(encoding="utf-8"))
    assert failure["failed_step"] == "release"
    summary = json.loads((folder / "pipeline_state.json").read_text(encoding="utf-8"))
    assert summary["model_run_id"] == "mlflow-run"


def test_approval_check_failure_stops_and_notifies(gated_run, uploads: list) -> None:
    """Résumé de phase 1 absent : le contrôle échoue, notifie, et rien n'est publié."""
    artifacts, _, _, _ = gated_run()
    (artifacts / "reports" / RUN_ID / "pipeline_state.json").unlink()

    state = run_phase2(artifacts)

    assert state["status"] == "failed"
    assert "release_status" not in state
    failure = json.loads(
        (artifacts / "reports" / RUN_ID / "failure.json").read_text(encoding="utf-8")
    )
    assert failure["failed_step"] == "approval"


def test_release_deploys_when_a_target_is_configured(
    gated_run, uploads: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RELEASE_TARGET=minikube : après approbation valide, l'Agent Release déploie."""
    from src.release import deploy

    artifacts, report, decision, _ = gated_run()
    save_approval(create_approval(report, decision, "APPROVED", "Membre 1"),
                  artifacts / "reports")
    deployed = []
    monkeypatch.setenv("RELEASE_TARGET", "minikube")
    monkeypatch.setattr(deploy, "deploy_model",
                        lambda path, sha: deployed.append(sha) or f"bank-mlops-serving:{sha[:12]}")

    state = run_phase2(artifacts)

    assert state["status"] == "released"
    assert state["release_status"] == "RELEASED"
    assert state["image_tag"].startswith("bank-mlops-serving:")
    assert deployed == [state["model_sha256"]]


def test_deployment_failure_stops_and_notifies(
    gated_run, uploads: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.release import deploy

    artifacts, report, decision, _ = gated_run()
    save_approval(create_approval(report, decision, "APPROVED", "Membre 1"),
                  artifacts / "reports")
    monkeypatch.setenv("RELEASE_TARGET", "minikube")

    def broken(path, sha):
        raise deploy.DeploymentError("Échec de « kubectl apply »")

    monkeypatch.setattr(deploy, "deploy_model", broken)

    state = run_phase2(artifacts)

    assert state["status"] == "failed"
    assert state["release_status"] == "FAILED"
    failure = json.loads((artifacts / "reports" / RUN_ID / "failure.json").read_text(encoding="utf-8"))
    assert failure["failed_step"] == "release"


def test_rejected_model_is_never_deployed(
    gated_run, uploads: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.release import deploy

    artifacts, report, decision, _ = gated_run()
    save_approval(create_approval(report, decision, "REJECTED", "Membre 3", "équité"),
                  artifacts / "reports")
    monkeypatch.setenv("RELEASE_TARGET", "minikube")
    monkeypatch.setattr(deploy, "deploy_model",
                        lambda path, sha: pytest.fail("déploiement d'un modèle rejeté"))

    assert run_phase2(artifacts)["status"] == "rejected"
