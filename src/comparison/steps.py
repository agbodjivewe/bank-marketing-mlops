"""Étape QA + Quality Gate commune aux deux approches.

Les deux approches appellent exactement le même code : seule l'orchestration diffère,
ce qui rend la comparaison équitable.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import pandas as pd

from src.agents.qa_agent import run_qa, save_run
from src.models.model_pipeline import split_features_target
from src.models.registry import load_production, load_production_model
from src.qa.metrics import compute_metrics
from src.qa.fairness import age_to_group
from src.qa.quality_gate import evaluate_gate, load_config
from src.storage import minio_client

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GATE_CONFIG = PROJECT_ROOT / "config" / "quality_gate.yaml"
REPORT_FILES = ("qa_report.json", "gate_decision.json")


def run_quality_step(
    data_local_dir: Path,
    model_dir: Path,
    pipeline_run_id: str,
    reports_dir: Path,
    artifacts_dir: Optional[Path] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], Path]:
    """Évalue le modèle sur test.csv, applique le Gate et écrit les deux JSON en local.

    artifacts_dir : s'il est fourni et qu'un modèle est en production
    (artifacts/models/production.json), ce modèle est évalué sur le MÊME test.csv et sert
    de référence à la règle no_regression.
    """
    data_local_dir, model_dir = Path(data_local_dir), Path(model_dir)
    metadata = json.loads((data_local_dir / "metadata.json").read_text(encoding="utf-8"))
    training = json.loads((model_dir / "training_result.json").read_text(encoding="utf-8"))
    model = joblib.load(model_dir / "model.joblib")

    X_test, y_test = split_features_target(pd.read_csv(data_local_dir / "test.csv"))
    sensitive = {
        "age_group": age_to_group(X_test["age"].to_numpy()),
        "marital": X_test["marital"].to_numpy(),
    }
    # Données simulées (src/data/simulated_dataset.py) : le modèle est nommé SIMULATED_…
    # pour que l'interface affiche le run comme « DÉMO » et non comme un vrai résultat.
    simulated = str(metadata.get("raw", {}).get("file_name", "")).startswith("simulated")
    baseline, production, note = _production_baseline(artifacts_dir, X_test, y_test)
    report = run_qa(
        model, X_test, y_test, sensitive,
        run_id=pipeline_run_id,
        model_name="SIMULATED_bank_marketing_classifier" if simulated else "bank_marketing_classifier",
        model_sha256=training["model_sha256"],
        test_sha256=metadata["files"]["test"]["sha256"],
        baseline=baseline,
        baseline_run_id=production["pipeline_run_id"] if baseline is not None else None,
    )
    if report.get("regression") is not None:
        report["regression"]["baseline_model_sha256"] = (
            production["model_sha256"] if baseline is not None else None)
        report["regression"]["baseline_note"] = note
    config, config_sha256 = load_config(GATE_CONFIG)
    decision = evaluate_gate(report, config, config_sha256)
    folder = save_run(report, decision, reports_dir)
    return report, decision, folder


def _production_baseline(artifacts_dir: Optional[Path], X_test, y_test):
    """Métriques du modèle en production sur le jeu de test courant.

    Renvoie (métriques ou None, fiche de production ou None, explication).
    Un modèle en production dont le SHA-256 ne correspond plus lève une erreur : la QA
    échoue et le pipeline s'arrête, plutôt que de comparer à un modèle douteux.
    """
    if artifacts_dir is None:
        return None, None, "comparaison au modèle en production non demandée"
    production = load_production(artifacts_dir)
    if production is None:
        return None, None, "aucun modèle en production : premier déploiement"
    prod_model = load_production_model(artifacts_dir, production)
    try:
        proba = prod_model.predict_proba(X_test)[:, list(prod_model.classes_).index(1)]
        baseline = compute_metrics(y_test, proba)
    except Exception as exc:  # schéma de données différent : comparaison impossible
        return None, production, (f"modèle en production incompatible avec ces données "
                                  f"({type(exc).__name__}) : pas de comparaison")
    return baseline, production, (f"comparé au modèle en production "
                                  f"{production['model_sha256'][:12]}… sur le même test.csv")


def upload_reports(folder: Path, pipeline_run_id: str) -> str:
    """Envoie qa_report.json et gate_decision.json dans reports/<pipeline_run_id>/."""
    bucket = os.getenv("MINIO_BUCKET_REPORTS", "reports")
    for name in REPORT_FILES:
        minio_client.upload_file(bucket, f"{pipeline_run_id}/{name}", Path(folder) / name)
    return f"s3://{bucket}/{pipeline_run_id}/"
