"""Routes HTTP dédiées à la supervision QA et à l'approbation humaine."""
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from src.dashboard.data import list_runs, load_run, reports_dir
from src.orchestration import auto_release, progress
from src.qa.approval import create_approval, save_approval

router = APIRouter(prefix="/api", tags=["qa"])


class ApprovalRequest(BaseModel):
    verdict: Literal["APPROVED", "REJECTED"]
    approver: str
    comment: str = ""


def _load_existing_run(run_id: str, base_dir):
    """Charge un run, en traduisant les erreurs d'identifiant et d'absence HTTP."""
    try:
        run = load_run(base_dir, run_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not (Path(base_dir) / run_id).is_dir():
        raise HTTPException(status_code=404, detail=f"Run introuvable : {run_id}")
    return run


@router.get("/runs")
def get_runs():
    return list_runs(reports_dir())


@router.get("/runs/{run_id}")
def get_run(run_id: str):
    return _load_existing_run(run_id, reports_dir())


@router.post("/runs/{run_id}/approval")
def post_approval(run_id: str, request: ApprovalRequest):
    base_dir = reports_dir()
    run = _load_existing_run(run_id, base_dir)

    if run["approval"] is not None:
        raise HTTPException(status_code=409, detail="Une décision existe déjà pour ce run")
    if not isinstance(run["report"], dict) or not isinstance(run["decision"], dict):
        raise HTTPException(status_code=400, detail="Le run est incomplet et ne peut pas être décidé")

    try:
        approval = create_approval(
            run["report"], run["decision"], request.verdict,
            request.approver, request.comment,
        )
        save_approval(approval, base_dir)
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    auto = request.verdict == "APPROVED" and _auto_release_possible(base_dir, run_id)
    _show_decision_on_live_page(base_dir, run_id, request.verdict, request.approver, auto)
    if auto:
        auto_release.launch(run_id, base_dir)
    return approval


def _auto_release_possible(base_dir, run_id: str) -> bool:
    """Release automatique (AUTO_RELEASE=1) seulement pour un vrai run du pipeline."""
    return (auto_release.enabled() and Path(base_dir).name == "reports"
            and (Path(base_dir) / run_id / "pipeline_state.json").is_file())


def _show_decision_on_live_page(base_dir, run_id: str, verdict: str, approver: str,
                                auto: bool = False) -> None:
    """Allume le voyant « Approbation humaine » de la page Pipeline en direct.

    Affichage seulement : la phase 2 relit approval.json et revérifie tout. Les runs sans
    progress.json (runs de démonstration, runs antérieurs à la page) ne sont pas touchés.
    """
    if Path(base_dir).name != "reports":  # dossier QA personnalisé : pas de page en direct
        return
    state = {"pipeline_run_id": run_id, "artifacts_dir": str(Path(base_dir).parent)}
    path = progress.progress_path(state)
    if path is None or not path.is_file():
        return
    if verdict == "APPROVED":
        progress.update(state, step="approval", status="ok", detail="APPROVED",
                        trace=[f"Modèle approuvé par {approver} dans l'interface : "
                               + ("phase 2 (release) lancée automatiquement" if auto
                                  else "lancer la phase 2 (release) pour déployer")],
                        run_status="approved")
    else:
        progress.update(state, step="approval", status="failed", detail="REJECTED",
                        trace=[f"Modèle rejeté par {approver} dans l'interface : déploiement interdit"],
                        run_status="rejected")
