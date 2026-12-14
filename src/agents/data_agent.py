"""Agent Data : nœud LangGraph qui prépare le dataset et l'envoie dans MinIO.

Contrat : reçoit l'état partagé (dict) et renvoie UNIQUEMENT les champs qu'il modifie.
En cas d'échec, il renvoie status="failed" et un message dans errors, sans lever d'exception.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict

from src.data.data_preparation import prepare_dataset
from src.storage import minio_client

DEFAULT_RAW_PATH = "data/raw/bank-full.csv"
PROCESSED_FILES = ("train.csv", "test.csv", "metadata.json", "data_report.json")
# Dépôt d'un nouveau jeu de données dans MinIO (cahier des charges, étape 1) :
# seuls les CSV du dossier incoming/ du bucket datasets sont acceptés.
INCOMING_PATTERN = re.compile(r"^s3://(?P<bucket>[a-z0-9.-]+)/incoming/(?P<name>[A-Za-z0-9._-]+\.csv)$")


def fetch_raw_dataset(raw: str, artifacts_dir: Path, bucket: str) -> Path:
    """Chemin local du dataset brut ; s'il est dans MinIO (s3://…/incoming/x.csv), le télécharge."""
    if not raw.startswith("s3://"):
        return Path(raw)
    match = INCOMING_PATTERN.fullmatch(raw)
    if match is None or match["bucket"] != bucket or ".." in match["name"]:
        raise ValueError(f"Dépôt MinIO refusé : attendu s3://{bucket}/incoming/<fichier>.csv")
    local = artifacts_dir / "incoming" / match["name"]
    minio_client.download_file(bucket, f"incoming/{match['name']}", local)
    return local


def run_data_agent(state: Dict[str, Any]) -> Dict[str, Any]:
    """Valide, versionne et prépare le dataset, puis l'envoie dans le bucket datasets."""
    try:
        artifacts_dir = Path(state.get("artifacts_dir", "artifacts"))
        data_dir = artifacts_dir / "data"
        bucket = os.getenv("MINIO_BUCKET_DATASETS", "datasets")
        raw_path = fetch_raw_dataset(state.get("raw_data_path", DEFAULT_RAW_PATH),
                                     artifacts_dir, bucket)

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
