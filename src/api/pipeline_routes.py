"""Routes HTTP de pilotage du pipeline : lancer la phase 1, consulter un run, lancer la phase 2.

Écrit par le membre 2 (API REST du pipeline), intégré comme routeur à côté des routes QA
du membre 3 (src/api/qa_routes.py) : préfixe /api, et /api/pipeline/{run_id} au lieu de
/runs/{run_id} pour ne pas se confondre avec /api/runs/{run_id} (interface QA).

Garde-fous :
- identifiant de run validé (format strict) avant tout accès disque ;
- dataset accepté seulement s'il s'agit d'un fichier CSV existant SOUS data/raw
  (pas de traversée de chemin vers un autre dossier) ;
- la phase 2 passe par le graphe de release : approbation relue sur disque, SHA-256
  du modèle recalculé ; l'API ne peut pas la contourner ;
- les routes de progression (/api/live, /api/pipeline/{run_id}/progress) sont en
  lecture seule : elles servent la page « Pipeline en direct » de l'interface.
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
from src.orchestration.progress import PROGRESS_FILE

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


def read_progress(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:  # fichier remplacé pendant la lecture : réessayer
        raise HTTPException(503, f"Progression momentanément illisible : {exc}")


@router.get("/live")
def live_progress() -> dict:
    """Progression du run le plus récent (celui que le terminal vient de lancer)."""
    files = [f for f in (artifacts_dir() / "reports").glob(f"*/{PROGRESS_FILE}")
             if RUN_ID_PATTERN.fullmatch(f.parent.name)]
    if not files:
        raise HTTPException(404, "Aucun run lancé depuis l'ajout de la page en direct.")
    return read_progress(max(files, key=lambda f: f.stat().st_mtime))


@router.get("/pipeline/{run_id}/progress")
def run_progress(run_id: str) -> dict:
    """Progression d'un run précis (voyants de chaque étape, trace)."""
    validate_run_id(run_id)
    path = artifacts_dir() / "reports" / run_id / PROGRESS_FILE
    if not path.is_file():
        raise HTTPException(404, "Aucune progression enregistrée pour ce run.")
    return read_progress(path)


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
