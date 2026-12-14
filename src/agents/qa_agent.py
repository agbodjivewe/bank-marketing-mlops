"""Agent QA : assemble métriques, fuite, régression, équité et robustesse en un rapport.

Contrat : le dictionnaire renvoyé correspond à qa_report.json
du contrat n°1 qa_report (version 1.0, document d'équipe).
L'agent MESURE ; la décision PASS/FAIL appartient au Quality Gate.
"""
import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.qa.fairness import compute_fairness
from src.qa.leakage import check_leakage
from src.qa.metrics import compute_metrics
from src.qa.regression import compute_regression
from src.qa.robustness import compute_robustness

SCHEMA_VERSION = "1.0"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def new_run_id() -> str:
    """Identifiant de run : horodatage UTC + 6 caractères aléatoires."""
    horodatage = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{horodatage}-{uuid.uuid4().hex[:6]}"


def sha256_file(path) -> str:
    """SHA-256 d'un fichier, calculé sur ses octets bruts."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for bloc in iter(lambda: f.read(1024 * 1024), b""):
            h.update(bloc)
    return h.hexdigest()


def _positive_proba(model, X) -> np.ndarray:
    """Probabilité de la classe positive (1), en lisant model.classes_."""
    if not hasattr(model, "predict_proba"):
        raise ValueError("Le modèle doit fournir predict_proba")
    classes = list(getattr(model, "classes_", [0, 1]))
    if 1 not in classes:
        raise ValueError(f"La classe positive 1 est absente de model.classes_ : {classes}")
    proba = np.asarray(model.predict_proba(X))
    return proba[:, classes.index(1)]


def run_qa(model, X_test, y_test, sensitive_features: dict, *,
           run_id: str, model_sha256: str, test_sha256: str,
           model_name: str = "bank_marketing_classifier",
           feature_names=None, threshold: float = 0.5,
           forbidden_features=("duration",),
           baseline: dict | None = None, baseline_run_id: str | None = None,
           max_drop: dict | None = None, min_group_size: int = 30) -> dict:
    """Évalue un modèle et renvoie le rapport QA (dictionnaire).

    sensitive_features : {nom: valeurs par client}, dans l'ordre de y_test
    feature_names      : variables vues par le modèle ; par défaut
                         model.feature_names_in_, sinon les colonnes de X_test
    baseline           : métriques de l'exécution de référence (ou None)
    """
    if not run_id or not model_sha256 or not test_sha256:
        raise ValueError("run_id, model_sha256 et test_sha256 sont obligatoires")

    rapport = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "created_at": _now_iso(),
        "status": "success",
        "error": None,
        "model": {"name": model_name, "sha256": model_sha256},
        "dataset": {"test_sha256": test_sha256},
        "metrics": None,
        "leakage_check": None,
        "regression": None,
        "fairness": None,
        "robustness": None,
    }

    try:
        if feature_names is None:
            feature_names = getattr(model, "feature_names_in_", None)
        if feature_names is None:
            feature_names = list(getattr(X_test, "columns", []))

        proba = _positive_proba(model, X_test)
        metrics = compute_metrics(y_test, proba, threshold)
        leakage = check_leakage(feature_names, forbidden_features)
        regression = compute_regression(metrics, baseline, baseline_run_id, max_drop)
        fairness = compute_fairness(y_test, proba, sensitive_features,
                                    threshold, min_group_size)
        robustness = (compute_robustness(lambda X: _positive_proba(model, X), X_test,
                                         y_test, metrics, threshold)
                      if hasattr(X_test, "columns") else None)
    except Exception as exc:  # toute erreur devient un rapport "error" (voir contrat)
        rapport["status"] = "error"
        rapport["error"] = f"{type(exc).__name__}: {exc}"
        return rapport

    rapport["metrics"] = metrics
    rapport["leakage_check"] = leakage
    rapport["regression"] = regression
    rapport["fairness"] = fairness
    rapport["robustness"] = robustness
    return rapport


def write_json(data: dict, path) -> Path:
    """Écrit un JSON valide (NaN interdit) en UTF-8."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False),
                    encoding="utf-8")
    return path


def save_run(report: dict, decision: dict, base_dir) -> Path:
    """Écrit qa_report.json et gate_decision.json dans <base_dir>/<run_id>/.

    La structure imite les chemins MinIO proposés : reports/<run_id>/...
    """
    if report["run_id"] != decision["run_id"]:
        raise ValueError("Le rapport QA et la décision n'ont pas le même run_id")
    dossier = Path(base_dir) / report["run_id"]
    write_json(report, dossier / "qa_report.json")
    write_json(decision, dossier / "gate_decision.json")
    return dossier