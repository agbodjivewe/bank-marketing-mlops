"""Agent Data : nœud LangGraph qui prépare le dataset et l'envoie dans MinIO.

Contrat : reçoit l'état partagé (dict) et renvoie UNIQUEMENT les champs qu'il modifie.
En cas d'échec, il renvoie status="failed" et un message dans errors, sans lever d'exception.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

from src.data.data_preparation import prepare_dataset
from src.storage import minio_client

DEFAULT_RAW_PATH = "data/raw/bank-full.csv"
PROCESSED_FILES = ("train.csv", "test.csv", "metadata.json", "data_report.json")


def run_data_agent(state: Dict[str, Any]) -> Dict[str, Any]:
    """Valide, versionne et prépare le dataset, puis l'envoie dans le bucket datasets."""
    try:
        raw_path = Path(state.get("raw_data_path", DEFAULT_RAW_PATH))
        data_dir = Path(state.get("artifacts_dir", "artifacts")) / "data"
        bucket = os.getenv("MINIO_BUCKET_DATASETS", "datasets")

        metadata = prepare_dataset(raw_path, output_dir=data_dir)
        sha = metadata["raw"]["sha256"]
        local_dir = data_dir / sha

        minio_client.upload_file(bucket, f"raw/{sha}/{raw_path.name}", raw_path)
        for name in PROCESSED_FILES:
            minio_client.upload_file(bucket, f"processed/{sha}/{name}", local_dir / name)

        return {
            "current_step": "data",
            "dataset_sha256": sha,
            "dataset_uri": f"s3://{bucket}/processed/{sha}/",
            "data_report_uri": f"s3://{bucket}/processed/{sha}/data_report.json",
            "data_local_dir": str(local_dir),
        }
    except Exception as exc:  # toute erreur arrête le pipeline (voir contrat)
        return {
            "current_step": "data",
            "status": "failed",
            "errors": [f"Agent Data : {type(exc).__name__}: {exc}"],
        }
