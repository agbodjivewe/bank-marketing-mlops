"""Registre du modèle en production (bucket models, objet production.json).

- L'Agent Release ÉCRIT ce registre, et seulement après un déploiement réussi.
- L'Agent QA le LIT pour comparer chaque nouveau modèle au modèle en production,
  sur le même jeu de test (cahier des charges §2.1 : « comparaison au modèle en
  production »).

Une copie locale (artifacts/models/production.json) sert aux agents ; la copie MinIO
est la référence partagée. Le champ « previous » garde le modèle remplacé : c'est
l'information dont on a besoin pour un retour arrière (rollback).
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import joblib

from src.data.data_versioning import compute_sha256
from src.storage import minio_client

PRODUCTION_FILE = "production.json"


def _bucket() -> str:
    return os.getenv("MINIO_BUCKET_MODELS", "models")


def production_path(artifacts_dir: Path | str) -> Path:
    return Path(artifacts_dir) / "models" / PRODUCTION_FILE


def load_production(artifacts_dir: Path | str) -> Optional[Dict[str, Any]]:
    """Fiche du modèle en production, ou None si aucun modèle n'a encore été déployé."""
    path = production_path(artifacts_dir)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def record_production(artifacts_dir: Path | str, entry: Dict[str, Any]) -> Dict[str, Any]:
    """Enregistre le modèle qui vient d'être déployé ; l'ancien passe dans « previous »."""
    current = load_production(artifacts_dir)
    if current is not None and current.get("model_sha256") == entry.get("model_sha256"):
        previous = current.get("previous")      # même modèle redéployé : le précédent ne change pas
    else:
        previous = current
        if previous is not None:
            previous.pop("previous", None)      # on ne garde qu'un niveau d'historique
    record = {
        **entry,
        "deployed_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "previous": previous,
    }
    path = production_path(artifacts_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    minio_client.upload_file(_bucket(), PRODUCTION_FILE, path)
    return record


def restore_previous(artifacts_dir: Path | str) -> Dict[str, Any]:
    """Après un rollback Kubernetes : le modèle précédent redevient le modèle en production."""
    current = load_production(artifacts_dir)
    if not current or not current.get("previous"):
        raise ValueError("Aucun modèle précédent dans le registre : rien à rétablir.")
    restored = {**current["previous"], "previous": None,
                "restored_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
                "restored_from": current["model_sha256"]}
    path = production_path(artifacts_dir)
    path.write_text(json.dumps(restored, indent=2, ensure_ascii=False), encoding="utf-8")
    minio_client.upload_file(_bucket(), PRODUCTION_FILE, path)
    return restored


def load_production_model(artifacts_dir: Path | str, production: Dict[str, Any]):
    """Charge le modèle en production après avoir revérifié son SHA-256.

    Le fichier est relu en local s'il existe, sinon téléchargé depuis MinIO.
    """
    model_path = Path(artifacts_dir) / "models" / production["model_run_id"] / "model.joblib"
    if not model_path.exists():
        minio_client.download_file(_bucket(), f"{production['model_run_id']}/model.joblib", model_path)
    if compute_sha256(model_path) != production["model_sha256"]:
        raise ValueError("Le modèle en production ne correspond plus à son SHA-256 enregistré.")
    return joblib.load(model_path)
