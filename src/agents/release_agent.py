
"""Agent Release : vérifie les preuves avant d'autoriser une release.

Aucune release n'est autorisée sans :
- un Quality Gate PASS correspondant au run et au modèle ;
- une approbation humaine valide ;
- un SHA-256 recalculé sur le modèle téléchargé depuis MinIO.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict

from src.data.data_versioning import compute_sha256
from src.qa.approval import verify_approval
from src.storage import minio_client


RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
SHA256_PATTERN = re.compile(r"^[a-fA-F0-9]{64}$")


def _read_json(path: Path) -> dict:
    """Lit un fichier JSON et vérifie qu'il contient un objet."""
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(f"Le fichier {path.name} ne contient pas un objet JSON.")

    return data


def run_release_agent(state: Dict[str, Any]) -> Dict[str, Any]:
    """Vérifie le Gate, le modèle et l'approbation avant d'autoriser la release."""

    try:
        run_id = state.get("pipeline_run_id")
        model_run_id = state.get("model_run_id")
        expected_sha = state.get("model_sha256")

        if not isinstance(run_id, str) or not RUN_ID_PATTERN.fullmatch(run_id):
            raise ValueError("pipeline_run_id absent ou invalide.")

        if not isinstance(model_run_id, str) or not RUN_ID_PATTERN.fullmatch(model_run_id):
            raise ValueError("model_run_id absent ou invalide.")

        if not isinstance(expected_sha, str) or not SHA256_PATTERN.fullmatch(expected_sha):
            raise ValueError("model_sha256 absent ou invalide.")

        # Buckets configurables depuis .env.
        reports_bucket = os.getenv("MINIO_BUCKET_REPORTS", "reports")
        models_bucket = os.getenv("MINIO_BUCKET_MODELS", "models")

        # Dossier temporaire local pour les preuves téléchargées.
        release_dir = (
            Path(state.get("artifacts_dir", "artifacts"))
            / "release"
            / run_id
        )
        release_dir.mkdir(parents=True, exist_ok=True)

        model_path = release_dir / "model.joblib"
        gate_path = release_dir / "gate_decision.json"
        approval_path = release_dir / "approval.json"

        # 1. Télécharger les trois objets depuis MinIO.
        minio_client.download_file(
            models_bucket,
            f"{model_run_id}/model.joblib",
            model_path,
        )
        minio_client.download_file(
            reports_bucket,
            f"{run_id}/gate_decision.json",
            gate_path,
        )
        minio_client.download_file(
            reports_bucket,
            f"{run_id}/approval.json",
            approval_path,
        )

        # 2. Recalculer l'empreinte du modèle réellement téléchargé.
        actual_sha = compute_sha256(model_path)

        if actual_sha != expected_sha:
            raise ValueError(
                "SHA-256 du modèle téléchargé différent de celui de l'état partagé."
            )

        # 3. Vérifier la décision du Quality Gate.
        gate = _read_json(gate_path)

        if gate.get("run_id") != run_id:
            raise ValueError("La décision du Gate concerne un autre run.")

        if gate.get("model_sha256") != actual_sha:
            raise ValueError("La décision du Gate concerne un autre modèle.")

        if gate.get("decision") != "PASS":
            raise ValueError("Quality Gate différent de PASS : release refusée.")

        # 4. Vérifier l'approbation humaine sur le modèle recalculé.
        approval = _read_json(approval_path)
        verification = verify_approval(approval, run_id, actual_sha)

        if not verification.get("valid"):
            raise ValueError(
                f"Approbation invalide : {verification.get('reason', 'raison inconnue')}"
            )

        verified = [
            "Agent Release : modèle téléchargé et SHA-256 vérifié.",
            "Agent Release : Quality Gate PASS confirmé.",
            "Agent Release : approbation humaine vérifiée.",
        ]

        # 5. Déploiement effectif, seulement si une cible est configurée.
        # RELEASE_TARGET=minikube : image Docker + Kubernetes (src/release/deploy.py).
        # Sans cible (défaut, et en CI) : release autorisée, rien n'est déployé.
        target = os.getenv("RELEASE_TARGET", "none")
        if target == "minikube":
            from src.release.deploy import deploy_model

            image = deploy_model(model_path, actual_sha)
            return {
                "current_step": "release",
                "status": "released",
                "release_status": "RELEASED",
                "image_tag": image,
                "trace": verified + [
                    f"Agent Release : image {image} construite et déployée sur Kubernetes "
                    "(minikube, namespace bank-mlops), pod prêt.",
                ],
            }
        if target != "none":
            raise ValueError(f"RELEASE_TARGET inconnu : {target}")

        return {
            "current_step": "release",
            "status": "release_authorized",
            "release_status": "AUTHORIZED",
            "trace": verified + [
                "Agent Release : release autorisée, déploiement non exécuté "
                "(aucune cible RELEASE_TARGET configurée).",
            ],
        }

    except Exception as exc:
        return {
            "current_step": "release",
            "status": "failed",
            "release_status": "FAILED",
            "errors": [
                f"Agent Release : {type(exc).__name__}: {exc}"
            ],
            "trace": [
                "Agent Release : release refusée à la suite d'une vérification échouée."
            ],
        }
