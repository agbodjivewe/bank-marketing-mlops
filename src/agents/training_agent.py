"""Agent Training : nœud LangGraph qui entraîne le modèle et l'envoie dans MinIO.

Contrat : reçoit l'état partagé (dict) et renvoie UNIQUEMENT les champs qu'il modifie.
En cas d'échec, il renvoie status="failed" et un message dans errors, sans lever d'exception.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

from src.models.train import train_model
from src.storage import minio_client

MODEL_FILES = ("model.joblib", "training_result.json")


def run_training_agent(state: Dict[str, Any]) -> Dict[str, Any]:
    """Entraîne le meilleur modèle sur les données de l'Agent Data et l'envoie dans le bucket models."""
    try:
        if not state.get("data_local_dir"):
            raise ValueError("data_local_dir absent : l'Agent Data doit s'exécuter avant.")
        models_dir = Path(state.get("artifacts_dir", "artifacts")) / "models"
        bucket = os.getenv("MINIO_BUCKET_MODELS", "models")

        result = train_model(state["data_local_dir"], output_dir=models_dir)
        if result["dataset_sha256"] != state.get("dataset_sha256"):
            raise ValueError("Le modèle n'a pas été entraîné sur le dataset annoncé dans l'état.")

        run_id = result["mlflow_run_id"]
        for name in MODEL_FILES:
            minio_client.upload_file(bucket, f"{run_id}/{name}", models_dir / run_id / name)

        return {
            "current_step": "training",
            "model_run_id": run_id,
            "model_name": result["model_name"],
            "model_sha256": result["model_sha256"],
            "model_uri": f"s3://{bucket}/{run_id}/model.joblib",
            "training_result_uri": f"s3://{bucket}/{run_id}/training_result.json",
            "metrics": result["test_metrics"],
        }
    except Exception as exc:  # toute erreur arrête le pipeline (voir contrat)
        return {
            "current_step": "training",
            "status": "failed",
            "errors": [f"Agent Training : {type(exc).__name__}: {exc}"],
        }
