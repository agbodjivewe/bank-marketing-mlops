"""Routes HTTP dédiées à la supervision QA et à l'approbation humaine."""
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from src.dashboard.data import list_runs, load_run, reports_dir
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

    return approval
