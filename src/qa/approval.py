"""Approbation humaine liée à un modèle précis.

Contrat : approval.json du contrat n°1 (section 5, document d'équipe).
Une approbation n'est valable que pour un couple (run_id, model_sha256).
"""
import json
import re
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = "1.0"
VERDICTS = ("APPROVED", "REJECTED")
REQUIRED_KEYS = ("schema_version", "run_id", "model_sha256", "verdict", "approver",
                 "decided_at", "gate_decision", "gate_config_sha256")
_RUN_ID = re.compile(r"[A-Za-z0-9_-]+")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _check_run_id(run_id) -> str:
    if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
        raise ValueError(f"run_id invalide : {run_id!r}")
    return run_id


def create_approval(report: dict, decision: dict, verdict: str,
                    approver: str, comment: str = "") -> dict:
    """Construit une décision humaine liée au modèle du rapport QA."""
    if verdict not in VERDICTS:
        raise ValueError(f"verdict invalide : {verdict!r} (attendu : {VERDICTS})")
    approver = (approver or "").strip()
    if not approver:
        raise ValueError("Le nom de l'approbateur est obligatoire")
    comment = (comment or "").strip()

    run_id = report.get("run_id")
    modele = report.get("model")
    model_sha256 = modele.get("sha256") if isinstance(modele, dict) else None
    if not run_id or not model_sha256:
        raise ValueError("Le rapport QA doit contenir 'run_id' et 'model.sha256'")
    _check_run_id(run_id)

    if decision.get("run_id") != run_id:
        raise ValueError("Le rapport QA et la décision du gate n'ont pas le même run_id")
    if decision.get("model_sha256") != model_sha256:
        raise ValueError("Le rapport QA et la décision du gate concernent des modèles différents")

    if verdict == "APPROVED":
        if report.get("status") != "success":
            raise ValueError("Impossible d'approuver : le rapport QA n'est pas en succès")
        if decision.get("decision") != "PASS":
            raise ValueError("Impossible d'approuver : le Quality Gate n'a pas rendu PASS")
    elif not comment:
        raise ValueError("Un rejet doit être accompagné d'un commentaire")

    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "model_sha256": model_sha256,
        "verdict": verdict,
        "approver": approver,
        "comment": comment,
        "decided_at": _now_iso(),
        "gate_decision": decision.get("decision"),
        "gate_config_sha256": decision.get("config_sha256"),
    }


def verify_approval(approval, run_id: str, model_sha256: str) -> dict:
    """Dit si une approbation autorise le déploiement de ce modèle précis.

    Renvoie {"valid": bool, "reason": str}. L'Agent Release doit l'appeler
    avec le run_id et le SHA-256 du modèle qu'il s'apprête à déployer.
    """
    if not run_id or not model_sha256:
        raise ValueError("run_id et model_sha256 sont obligatoires")
    if not isinstance(approval, dict):
        return {"valid": False, "reason": "approbation absente ou illisible"}
    manquantes = [k for k in REQUIRED_KEYS if k not in approval]
    if manquantes:
        return {"valid": False, "reason": f"champs manquants : {', '.join(manquantes)}"}
    if approval["schema_version"] != SCHEMA_VERSION:
        return {"valid": False, "reason": "version de schéma inconnue"}
    if approval["verdict"] != "APPROVED":
        return {"valid": False, "reason": "le modèle n'a pas été approuvé"}
    if approval["gate_decision"] != "PASS":
        return {"valid": False, "reason": "le Quality Gate n'a pas rendu PASS"}
    if approval["run_id"] != run_id:
        return {"valid": False, "reason": "l'approbation concerne un autre run"}
    if approval["model_sha256"] != model_sha256:
        return {"valid": False, "reason": "l'approbation concerne un autre modèle"}
    return {"valid": True, "reason": "approbation valide pour ce modèle"}


def _approval_path(base_dir, run_id: str) -> Path:
    return Path(base_dir) / _check_run_id(run_id) / "approval.json"


def save_approval(approval: dict, base_dir) -> Path:
    """Écrit <base_dir>/<run_id>/approval.json ; refuse d'écraser une décision."""
    manquantes = [k for k in REQUIRED_KEYS if k not in approval]
    if manquantes:
        raise ValueError(f"Approbation incomplète : {', '.join(manquantes)}")
    chemin = _approval_path(base_dir, approval["run_id"])
    chemin.parent.mkdir(parents=True, exist_ok=True)
    contenu = json.dumps(approval, indent=2, ensure_ascii=False, allow_nan=False)
    try:
        with open(chemin, "x", encoding="utf-8") as f:
            f.write(contenu)
    except FileExistsError:
        raise FileExistsError(
            f"Une décision existe déjà pour le run {approval['run_id']} : "
            "elle n'est pas modifiable, il faut un nouveau run") from None
    return chemin


def load_approval(base_dir, run_id: str):
    """Relit l'approbation d'un run, ou renvoie None s'il n'y en a pas."""
    chemin = _approval_path(base_dir, run_id)
    if not chemin.exists():
        return None
    return json.loads(chemin.read_text(encoding="utf-8"))