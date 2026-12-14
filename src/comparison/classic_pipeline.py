"""Approche CLASSIQUE : un script qui enchaîne les étapes l'une après l'autre.

C'est la façon « naturelle » d'écrire un pipeline sans orchestrateur :
- pas d'état partagé : des variables locales ;
- pas de routage : si une étape lève une exception, le script s'arrête là ;
- pas de journal structuré : seulement des print et, en cas d'échec, la trace Python.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from src.data.data_preparation import prepare_dataset
from src.models.train import train_model
from src.comparison.steps import run_quality_step, upload_reports
from src.storage import minio_client

PROCESSED_FILES = ("train.csv", "test.csv", "metadata.json", "data_report.json")
MODEL_FILES = ("model.joblib", "training_result.json")


def run_classic(
    raw_path: str | Path,
    artifacts_dir: str | Path,
    pipeline_run_id: str,
    after_data: Optional[Callable[[Path], None]] = None,
) -> Dict[str, Any]:
    """Exécute Data → Training → QA/Gate. Lève l'exception de l'étape qui échoue.

    after_data : fonction appelée entre Data et Training (sert à simuler un incident).
    """
    raw_path, artifacts_dir = Path(raw_path), Path(artifacts_dir)
    datasets = os.getenv("MINIO_BUCKET_DATASETS", "datasets")
    models = os.getenv("MINIO_BUCKET_MODELS", "models")

    print("1/3 Préparation des données")
    metadata = prepare_dataset(raw_path, output_dir=artifacts_dir / "data")
    sha = metadata["raw"]["sha256"]
    data_dir = artifacts_dir / "data" / sha
    minio_client.upload_file(datasets, f"raw/{sha}/{raw_path.name}", raw_path)
    for name in PROCESSED_FILES:
        minio_client.upload_file(datasets, f"processed/{sha}/{name}", data_dir / name)
    if after_data is not None:
        after_data(data_dir)

    print("2/3 Entraînement")
    result = train_model(data_dir, output_dir=artifacts_dir / "models")
    model_dir = artifacts_dir / "models" / result["mlflow_run_id"]
    for name in MODEL_FILES:
        minio_client.upload_file(models, f"{result['mlflow_run_id']}/{name}", model_dir / name)

    print("3/3 Contrôle qualité")
    _, decision, folder = run_quality_step(
        data_dir, model_dir, pipeline_run_id, artifacts_dir / "reports",
        artifacts_dir=artifacts_dir,
    )
    upload_reports(folder, pipeline_run_id)
    print(f"Décision du Quality Gate : {decision['decision']}")

    return {
        "dataset_sha256": sha,
        "model_sha256": result["model_sha256"],
        "gate_decision": decision["decision"],
    }
