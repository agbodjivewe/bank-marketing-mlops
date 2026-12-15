"""Nœuds du pipeline qui ne sont pas des agents « métier » (QA, routage, approbation, release).

Les agents Data et Training sont dans src/agents/. Chaque nœud suit le contrat n°2 :
il renvoie seulement ce qu'il modifie, et un échec se traduit par status="failed"
et un message dans errors, jamais par une exception.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict

from src.comparison.steps import run_quality_step, upload_reports
from src.data.data_versioning import compute_sha256
from src.orchestration import progress
from src.qa.approval import load_approval, verify_approval
from src.storage import minio_client

SUMMARY_FILE = "pipeline_state.json"
# Champs utiles à la phase 2 (approbation, release), recopiés à la fin de la phase 1.
SUMMARY_FIELDS = (
    "pipeline_run_id", "status", "current_step", "errors", "trace",
    "dataset_sha256", "dataset_uri", "model_run_id", "model_name", "model_sha256",
    "model_uri", "metrics", "qa_report_uri", "gate_decision", "gate_decision_uri",
)


def reports_dir(state: Dict[str, Any]) -> Path:
    return Path(state.get("artifacts_dir", "artifacts")) / "reports"


def timed(name: str, agent: Callable[[Dict[str, Any]], Dict[str, Any]],
          step: str | None = None):
    """Ajoute à la trace le résultat et la durée d'un agent.

    step : clé de l'étape dans progress.json (voyants de l'interface) ; l'Agent Data
    ouvre un nouveau fichier de progression, l'Agent Release appartient à la phase 2.
    """
    phase = "release" if step == "release" else "pipeline"

    def node(state: Dict[str, Any]) -> Dict[str, Any]:
        progress.update(state, phase=phase, step=step, status="running",
                        run_status="running", reset=step == "data")
        start = time.perf_counter()
        update = agent(state)
        elapsed = time.perf_counter() - start
        failed = update.get("status") == "failed"
        line = f"{name} : {'ÉCHEC' if failed else 'OK'} ({elapsed:.2f} s)"
        trace = [line] + update.get("trace", [])  # résultat, puis détails
        progress.update(state, phase=phase, step=step, status="failed" if failed else "ok",
                        duration=elapsed,
                        trace=trace + [f"! {e}" for e in update.get("errors", [])],
                        run_status=update.get("status") if step == "release" else None)
        return {**update, "trace": trace}

    return node


# ---------- Phase 1 : Data → Training → QA/Gate ----------

def run_qa_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """Agent QA + Quality Gate : rapport et décision dans reports/<pipeline_run_id>/."""
    try:
        run_id = state["pipeline_run_id"]
        artifacts = Path(state.get("artifacts_dir", "artifacts"))
        report, decision, folder = run_quality_step(
            Path(state["data_local_dir"]),
            artifacts / "models" / state["model_run_id"],
            run_id,
            reports_dir(state),
            artifacts_dir=artifacts,
        )
        uri = upload_reports(folder, run_id)
        update = {
            "current_step": "qa",
            "qa_report_uri": f"{uri}qa_report.json",
            "gate_decision": decision["decision"],
            "gate_decision_uri": f"{uri}gate_decision.json",
        }
        regression = report.get("regression") or {}
        if regression.get("baseline_note"):
            verdict = "" if not regression.get("baseline_available") else (
                " : pas de régression" if regression.get("passed")
                else f" : RÉGRESSION sur {', '.join(regression['regressed_metrics'])}")
            update["trace"] = [f"  · {regression['baseline_note']}{verdict}"]
        robustness = report.get("robustness")
        if robustness:
            drops = ", ".join(f"{name} {p['drop']['pr_auc']:.3f}"
                              for name, p in robustness["perturbations"].items())
            update.setdefault("trace", []).append(
                f"  · robustesse (baisse de PR-AUC sur données perturbées) : {drops}")
        return update
    except Exception as exc:
        return {"current_step": "qa", "status": "failed",
                "errors": [f"Agent QA : {type(exc).__name__}: {exc}"]}


def _save_summary(state: Dict[str, Any], update: Dict[str, Any]) -> None:
    """Écrit reports/<id>/pipeline_state.json : la phase 2 repart de ce fichier."""
    merged = {**state, **update}
    merged["trace"] = list(state.get("trace", [])) + list(update.get("trace", []))
    folder = reports_dir(state) / state["pipeline_run_id"]
    folder.mkdir(parents=True, exist_ok=True)
    summary = {k: merged.get(k) for k in SUMMARY_FIELDS}
    (folder / SUMMARY_FILE).write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                       encoding="utf-8")


def _write_failure(state: Dict[str, Any]) -> Dict[str, Any]:
    """Écrit reports/<id>/failure.json et renvoie la ligne de trace correspondante."""
    folder = reports_dir(state) / state["pipeline_run_id"]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "failure.json").write_text(json.dumps({
        "pipeline_run_id": state["pipeline_run_id"],
        "failed_step": state.get("current_step"),
        "errors": state.get("errors", []),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"trace": [f"Pipeline arrêté à l'étape « {state.get('current_step')} » : "
                      f"notification écrite dans {folder / 'failure.json'}"]}


def notify_failure(state: Dict[str, Any]) -> Dict[str, Any]:
    """Phase 1 — notification d'échec : failure.json + résumé, puis arrêt."""
    update = _write_failure(state)
    _save_summary(state, update)
    progress.update(state, trace=update["trace"], run_status="failed")
    return update


def notify_release_failure(state: Dict[str, Any]) -> Dict[str, Any]:
    """Phase 2 — notification d'échec : failure.json seulement.

    Le résumé de la phase 1 (pipeline_state.json) n'est pas réécrit : l'état de la
    phase 2 ne contient pas les champs de la phase 1, et une nouvelle tentative
    de la phase 2 doit pouvoir repartir de ce résumé.
    """
    update = _write_failure(state)
    progress.update(state, phase="release", trace=update["trace"], run_status="failed")
    return update


def gate_failed(state: Dict[str, Any]) -> Dict[str, Any]:
    update = {"status": "gate_failed",
              "trace": ["Quality Gate FAIL : pas d'approbation possible, pas de déploiement"]}
    _save_summary(state, update)
    progress.update(state, step="gate", status="failed", detail="FAIL", trace=update["trace"],
                    run_status="gate_failed")
    return update


def await_approval(state: Dict[str, Any]) -> Dict[str, Any]:
    update = {"status": "awaiting_approval",
              "trace": ["Quality Gate PASS : en attente de l'approbation humaine (interface React)"]}
    _save_summary(state, update)
    progress.update(state, step="gate", status="ok", detail="PASS")
    progress.update(state, step="approval", status="waiting", trace=update["trace"],
                    run_status="awaiting_approval")
    return update


def route_after_agent(state: Dict[str, Any]) -> str:
    return "failed" if state.get("status") == "failed" else "ok"


def route_after_qa(state: Dict[str, Any]) -> str:
    if state.get("status") == "failed":
        return "failed"
    return "pass" if state.get("gate_decision") == "PASS" else "fail"


# ---------- Phase 2 : approbation → release ----------

# Voyant de l'approbation selon le résultat du contrôle.
APPROVAL_LIGHTS = {"APPROVED": "ok", "PENDING": "waiting", "REJECTED": "failed", "INVALID": "failed"}


def check_approval(state: Dict[str, Any]) -> Dict[str, Any]:
    """Contrôle de l'approbation (phase 2), avec mise à jour des voyants de l'interface."""
    progress.update(state, phase="release", step="release", status="pending")
    progress.update(state, phase="release", step="approval", status="running",
                    run_status="running")
    update = _check_approval(state)
    light = ("failed" if update.get("status") == "failed"
             else APPROVAL_LIGHTS.get(update.get("approval_status"), "failed"))
    progress.update(state, phase="release", step="approval", status=light,
                    detail=update.get("approval_status"),
                    trace=update.get("trace", []) + [f"! {e}" for e in update.get("errors", [])],
                    run_status=None if light == "ok" else update.get("status"))
    return update


def _check_approval(state: Dict[str, Any]) -> Dict[str, Any]:
    """Relit tout sur disque et recalcule le SHA-256 du modèle avant d'autoriser le release.

    Ne fait pas confiance à l'état : un modèle remplacé après l'approbation est refusé.
    """
    try:
        run_id = state["pipeline_run_id"]
        folder = reports_dir(state) / run_id
        summary = json.loads((folder / SUMMARY_FILE).read_text(encoding="utf-8"))
        gate = json.loads((folder / "gate_decision.json").read_text(encoding="utf-8"))
        model_path = (Path(state.get("artifacts_dir", "artifacts")) / "models"
                      / summary["model_run_id"] / "model.joblib")
        actual_sha = compute_sha256(model_path)
        base = {"current_step": "approval", "model_run_id": summary["model_run_id"],
                "model_sha256": actual_sha}

        approval = load_approval(reports_dir(state), run_id)
        if approval is None:
            return {**base, "approval_status": "PENDING", "status": "awaiting_approval",
                    "trace": ["Aucune approbation pour ce run : déploiement interdit"]}

        bucket = os.getenv("MINIO_BUCKET_REPORTS", "reports")
        minio_client.upload_file(bucket, f"{run_id}/approval.json", folder / "approval.json")
        base["approval_uri"] = f"s3://{bucket}/{run_id}/approval.json"

        if approval.get("verdict") == "REJECTED":
            return {**base, "approval_status": "REJECTED", "status": "rejected",
                    "approval_reason": approval.get("comment", ""),
                    "trace": [f"Modèle rejeté par {approval.get('approver')} : déploiement interdit"]}

        check = verify_approval(approval, run_id, actual_sha)
        if check["valid"] and gate.get("decision") == "PASS" and gate.get("model_sha256") == actual_sha:
            return {**base, "approval_status": "APPROVED", "approval_reason": check["reason"],
                    "trace": [f"Approbation valide ({approval.get('approver')}), "
                              f"SHA-256 recalculé identique : {actual_sha[:12]}…"]}
        reason = check["reason"] if not check["valid"] else "décision du Gate incohérente avec le modèle"
        return {**base, "approval_status": "INVALID", "status": "approval_invalid",
                "approval_reason": reason,
                "trace": [f"Approbation invalide ({reason}) : déploiement interdit"]}
    except Exception as exc:
        return {"current_step": "approval", "status": "failed",
                "errors": [f"Contrôle d'approbation : {type(exc).__name__}: {exc}"]}


def route_after_approval(state: Dict[str, Any]) -> str:
    if state.get("status") == "failed":
        return "failed"
    return "approved" if state.get("approval_status") == "APPROVED" else "stop"


def release(state: Dict[str, Any]) -> Dict[str, Any]:
    """Agent Release (membre 2). Tant qu'il n'est pas livré : autorisation seulement."""
    try:
        from src.agents.release_agent import run_release_agent  # fourni par le membre 2
    except ImportError:
        return {"current_step": "release", "status": "release_authorized",
                "release_status": "AUTHORIZED",
                "trace": ["Agent Release : déploiement autorisé (Docker/Kubernetes pas encore branchés)"]}
    return run_release_agent(state)
