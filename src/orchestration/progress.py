"""Progression d'un run en direct : reports/<pipeline_run_id>/progress.json.

Chaque étape du pipeline écrit ici son état au moment où elle démarre puis quand elle
se termine ; l'interface React (page « Pipeline en direct ») relit ce fichier chaque
seconde pour allumer ses voyants.

Ce fichier ne sert QU'À L'AFFICHAGE : aucune décision ne le lit (la phase 2 repart de
pipeline_state.json et de gate_decision.json). Une erreur d'écriture est donc ignorée :
elle ne doit jamais arrêter un agent.

États d'une étape :
    pending  en attente          running  en cours          ok       réussie
    failed   échec / refus       waiting  attend un humain  blocked  non atteinte (arrêt avant)
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

PROGRESS_FILE = "progress.json"
STEPS = (
    ("data", "Agent Data"),
    ("training", "Agent Training"),
    ("qa", "Agent QA"),
    ("gate", "Quality Gate"),
    ("approval", "Approbation humaine"),
    ("release", "Agent Release"),
)
STEP_KEYS = tuple(key for key, _ in STEPS)
FINAL_STATUSES = {"failed", "gate_failed", "awaiting_approval", "rejected", "approval_invalid",
                  "released", "release_authorized"}


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def progress_path(state: Dict[str, Any]) -> Optional[Path]:
    run_id = state.get("pipeline_run_id")
    if not run_id:
        return None
    return Path(state.get("artifacts_dir", "artifacts")) / "reports" / run_id / PROGRESS_FILE


def _skeleton(run_id: str, phase: str) -> Dict[str, Any]:
    return {
        "schema_version": 1,
        "pipeline_run_id": run_id,
        "phase": phase,
        "status": "running",
        "started_at": _now(),
        "updated_at": _now(),
        "steps": {key: {"label": label, "status": "pending", "duration_s": None,
                        "started_at": None, "detail": None} for key, label in STEPS},
        "trace": [],
    }


def _from_summary(path: Path, run_id: str) -> Dict[str, Any]:
    """Phase 2 d'un run sans progress.json : reconstitue la phase 1 depuis son résumé."""
    progress = _skeleton(run_id, "release")
    summary_file = path.parent / "pipeline_state.json"
    if summary_file.is_file():
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        steps = progress["steps"]
        if summary.get("model_run_id"):
            for key in ("data", "training", "qa"):
                steps[key]["status"] = "ok"
        decision = summary.get("gate_decision")
        gate_file = path.parent / "gate_decision.json"
        if not decision and gate_file.is_file():
            decision = json.loads(gate_file.read_text(encoding="utf-8")).get("decision")
        if decision:
            steps["gate"].update(status="ok" if decision == "PASS" else "failed", detail=decision)
        progress["trace"] = list(summary.get("trace") or [])
    return progress


def _load(path: Path, run_id: str, phase: str, reset: bool) -> Dict[str, Any]:
    if reset or not path.is_file():
        return _skeleton(run_id, phase) if phase == "pipeline" else _from_summary(path, run_id)
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, progress: Dict[str, Any]) -> None:
    """Écriture atomique : l'interface ne lit jamais un fichier à moitié écrit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(progress, indent=2, ensure_ascii=False), encoding="utf-8")
    for attempt in range(5):  # Windows : remplacement refusé si l'API lit au même instant
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05 * (attempt + 1))
    tmp.unlink(missing_ok=True)


def update(state: Dict[str, Any], *, phase: str = "pipeline", step: Optional[str] = None,
           status: Optional[str] = None, duration: Optional[float] = None,
           detail: Optional[str] = None, trace: Iterable[str] = (),
           run_status: Optional[str] = None, reset: bool = False) -> None:
    """Met à jour progress.json. Ne lève jamais d'exception (affichage seulement)."""
    try:
        path = progress_path(state)
        if path is None:
            return
        progress = _load(path, state["pipeline_run_id"], phase, reset)
        progress["phase"] = phase
        if step in STEP_KEYS:
            entry = progress["steps"][step]
            if status:
                entry["status"] = status
                if status == "running":
                    entry["started_at"] = _now()
                    entry["duration_s"] = None
            if duration is not None:
                entry["duration_s"] = round(duration, 2)
            if detail is not None:
                entry["detail"] = detail
        progress["trace"] = list(progress.get("trace", [])) + list(trace)
        if run_status:
            progress["status"] = run_status
        if progress["status"] in FINAL_STATUSES:
            progress["finished_at"] = progress.get("finished_at") or _now()
            # Arrêt : les étapes jamais atteintes sont « bloquées ». En attente d'approbation,
            # la release n'est pas bloquée : elle attend la décision humaine.
            if progress["status"] != "awaiting_approval":
                for entry in progress["steps"].values():
                    if entry["status"] in {"pending", "running"}:
                        entry["status"] = "blocked"
        else:
            progress.pop("finished_at", None)
        progress["updated_at"] = _now()
        _write(path, progress)
    except Exception:  # noqa: BLE001 — l'affichage ne doit jamais casser le pipeline
        pass
