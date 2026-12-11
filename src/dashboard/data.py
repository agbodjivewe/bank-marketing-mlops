"""Accès aux fichiers de runs pour le tableau de bord (lecture seule).

Un run = un dossier <reports_dir>/<run_id>/ contenant qa_report.json,
gate_decision.json et, après décision humaine, approval.json
(même structure que les chemins MinIO proposés : reports/<run_id>/...).
L'état d'un run est recalculé à chaque lecture, jamais stocké.
"""
import json
import os
from pathlib import Path

from src.qa.approval import _check_run_id, verify_approval  # validation partagée

RACINE = Path(__file__).resolve().parents[2]
DEFAULT_REPORTS_DIR = RACINE / "artifacts" / "reports"


def reports_dir() -> Path:
    """Dossier des runs : variable d'environnement QA_REPORTS_DIR, sinon artifacts/reports."""
    brut = os.environ.get("QA_REPORTS_DIR")
    return Path(brut) if brut else DEFAULT_REPORTS_DIR


def _read_json(path):
    """Lit un fichier JSON ; renvoie None s'il est absent, illisible ou n'est pas un objet."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def is_demo(run_id: str, report=None) -> bool:
    """Vrai pour un run de démonstration (données simulées)."""
    if str(run_id).startswith("demo-"):
        return True
    modele = report.get("model") if isinstance(report, dict) else None
    nom = modele.get("name") if isinstance(modele, dict) else None
    return str(nom).startswith("SIMULATED")


def _etat(run_id, rapport, decision, approbation, approbation_illisible, problemes) -> str:
    if rapport is None or decision is None:
        return "INCOMPLET"

    modele = rapport.get("model")
    sha = modele.get("sha256") if isinstance(modele, dict) else None
    if (rapport.get("run_id") != run_id or decision.get("run_id") != run_id
            or not sha or decision.get("model_sha256") != sha):
        problemes.append("le rapport QA et la décision ne concernent pas le même run ou le même modèle")
        return "INCOHERENT"

    if approbation_illisible:
        return "APPROBATION_INVALIDE"

    if approbation is not None:
        if approbation.get("run_id") != run_id or approbation.get("model_sha256") != sha:
            problemes.append("l'approbation concerne un autre run ou un autre modèle")
            return "APPROBATION_INVALIDE"
        if approbation.get("verdict") == "REJECTED":
            return "REJETE"
        verification = verify_approval(approbation, run_id, sha)
        if verification["valid"]:
            return "APPROUVE"
        problemes.append(verification["reason"])
        return "APPROBATION_INVALIDE"

    if rapport.get("status") != "success":
        return "QA_EN_ERREUR"
    if decision.get("decision") == "PASS":
        return "EN_ATTENTE"
    return "GATE_FAIL"


def load_run(base_dir, run_id: str) -> dict:
    """Charge un run et calcule son état. Lève ValueError si le run_id est invalide."""
    _check_run_id(run_id)
    dossier = Path(base_dir) / run_id
    rapport = _read_json(dossier / "qa_report.json")
    decision = _read_json(dossier / "gate_decision.json")
    chemin_approbation = dossier / "approval.json"
    approbation = _read_json(chemin_approbation)
    approbation_illisible = chemin_approbation.exists() and approbation is None

    problemes = []
    if rapport is None:
        problemes.append("qa_report.json absent ou illisible")
    if decision is None:
        problemes.append("gate_decision.json absent ou illisible")
    if approbation_illisible:
        problemes.append("approval.json illisible")

    etat = _etat(run_id, rapport, decision, approbation, approbation_illisible, problemes)
    return {
        "run_id": run_id,
        "state": etat,
        "demo": is_demo(run_id, rapport),
        "report": rapport,
        "decision": decision,
        "approval": approbation,
        "problems": problemes,
    }


def _resume(run: dict) -> dict:
    rapport = run["report"] or {}
    modele = rapport.get("model") if isinstance(rapport.get("model"), dict) else {}
    metriques = rapport.get("metrics") or {}
    decision = run["decision"] or {}
    return {
        "run_id": run["run_id"],
        "state": run["state"],
        "demo": run["demo"],
        "created_at": rapport.get("created_at"),
        "model_name": modele.get("name"),
        "model_sha256": modele.get("sha256"),
        "gate": decision.get("decision"),
        "f1": metriques.get("f1"),
        "pr_auc": metriques.get("pr_auc"),
    }


def list_runs(base_dir) -> list:
    """Résumé de chaque run, du plus récent au plus ancien (tri par run_id décroissant).

    Les dossiers dont le nom n'est pas un run_id valide sont ignorés.
    """
    base = Path(base_dir)
    if not base.is_dir():
        return []
    resumes = []
    for dossier in sorted((p for p in base.iterdir() if p.is_dir()),
                          key=lambda p: p.name, reverse=True):
        try:
            resumes.append(_resume(load_run(base, dossier.name)))
        except ValueError:
            continue
    return resumes