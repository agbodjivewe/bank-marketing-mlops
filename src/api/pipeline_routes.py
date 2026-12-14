"""Routes HTTP de pilotage du pipeline : lancer la phase 1, consulter un run, lancer la phase 2.

Écrit par le membre 2 (API REST du pipeline), intégré comme routeur à côté des routes QA
du membre 3 (src/api/qa_routes.py) : préfixe /api, et /api/pipeline/{run_id} au lieu de
/runs/{run_id} pour ne pas se confondre avec /api/runs/{run_id} (interface QA).

Garde-fous :
- identifiant de run validé (format strict) avant tout accès disque ;
- dataset accepté seulement s'il s'agit d'un fichier CSV existant SOUS data/raw
  (pas de traversée de chemin vers un autre dossier) ;
- la phase 2 passe par le graphe de release : approbation relue sur disque, SHA-256
  du modèle recalculé ; l'API ne peut pas la contourner.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.agents.qa_agent import new_run_id
from src.orchestration.graph import build_pipeline_graph, build_release_graph

DEFAULT_DATASET = "data/raw/bank-full.csv"
RUN_ID_PATTERN = re.compile(r"^\d{8}T\d{6}Z-[a-f0-9]{6}$")

router = APIRouter(prefix="/api", tags=["pipeline"])


class PipelineRequest(BaseModel):
    raw_data_path: str = Field(default=DEFAULT_DATASET,
                               description="Chemin du dataset CSV, sous data/raw.")


def artifacts_dir() -> Path:
    return Path(os.getenv("ARTIFACTS_DIR", "artifacts"))


def raw_data_root() -> Path:
    return Path(os.getenv("RAW_DATA_DIR", "data/raw"))


def validate_run_id(run_id: str) -> None:
    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise HTTPException(400, "Identifiant d'exécution invalide.")


def validate_dataset_path(raw_data_path: str) -> Path:
    """Le dataset doit exister, être un CSV et se trouver sous data/raw."""
    try:
        resolved = Path(raw_data_path).resolve(strict=True)
        resolved.relative_to(raw_data_root().resolve(strict=True))
    except FileNotFoundError:
        raise HTTPException(404, "Dataset introuvable.")
    except ValueError:
        raise HTTPException(400, "Le dataset doit se trouver dans le dossier data/raw.")
    if not resolved.is_file():
        raise HTTPException(400, "Le chemin fourni ne correspond pas à un fichier.")
    if resolved.suffix.lower() != ".csv":
        raise HTTPException(400, "Seuls les fichiers CSV sont acceptés.")
    return resolved


def load_run_state(run_id: str) -> dict:
    validate_run_id(run_id)
    state_file = artifacts_dir() / "reports" / run_id / "pipeline_state.json"
    if not state_file.is_file():
        raise HTTPException(404, "Aucun état trouvé pour cette exécution.")
    try:
        return json.loads(state_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise HTTPException(500, f"Impossible de lire l'état de l'exécution : {exc}")


@router.get("/health")
def health_check() -> dict:
    return {"status": "healthy", "service": "Bank Marketing MLOps API"}


@router.post("/pipeline", status_code=202)
def launch_pipeline(request: PipelineRequest) -> dict:
    """Phase 1 : Data → Training → QA + Quality Gate (exécution synchrone)."""
    dataset = validate_dataset_path(request.raw_data_path)
    run_id = new_run_id()
    result = build_pipeline_graph().invoke({
        "pipeline_run_id": run_id,
        "raw_data_path": str(dataset),
        "artifacts_dir": str(artifacts_dir()),
        "status": "running",
    })
    return {
        "pipeline_run_id": run_id,
        "status": result.get("status", "unknown"),
        "current_step": result.get("current_step"),
        "gate_decision": result.get("gate_decision"),
        "model_run_id": result.get("model_run_id"),
        "model_sha256": result.get("model_sha256"),
        "trace": result.get("trace", []),
        "errors": result.get("errors", []),
    }


@router.get("/pipeline/{run_id}")
def get_pipeline_run(run_id: str) -> dict:
    """État sauvegardé d'un run (pipeline_state.json)."""
    return {"pipeline_run_id": run_id, "state": load_run_state(run_id)}


@router.post("/release/{run_id}")
def launch_release(run_id: str) -> dict:
    """Phase 2 : contrôle de l'approbation humaine, puis Agent Release."""
    load_run_state(run_id)  # le run doit exister
    result = build_release_graph().invoke({
        "pipeline_run_id": run_id,
        "artifacts_dir": str(artifacts_dir()),
    })
    return {
        "pipeline_run_id": run_id,
        "status": result.get("status", "unknown"),
        "approval_status": result.get("approval_status"),
        "release_status": result.get("release_status"),
        "image_tag": result.get("image_tag"),
        "trace": result.get("trace", []),
        "errors": result.get("errors", []),
    }
