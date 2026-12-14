"""Service de prédiction : l'application déployée par l'Agent Release (Docker + Kubernetes).

Garde-fous :
- au démarrage, le SHA-256 du fichier modèle est recalculé et comparé à MODEL_SHA256
  (l'empreinte approuvée). S'il diffère, le service refuse de démarrer : Kubernetes ne lui
  envoie alors aucun trafic. Le modèle n'est chargé (joblib, donc pickle) qu'APRÈS ce contrôle ;
- les requêtes contenant `duration` sont refusées : cette colonne n'est connue qu'après
  l'appel (fuite de données), le modèle a été entraîné sans elle ;
- toute colonne manquante ou inconnue est refusée (pas de valeur inventée).

Lancement : uvicorn src.serving.app:create_app --factory --port 8080
Variables : MODEL_PATH (défaut /app/model/model.joblib), MODEL_SHA256 (obligatoire),
DECISION_THRESHOLD (défaut 0.5).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

DEFAULT_MODEL_PATH = "/app/model/model.joblib"
LEAKAGE_COLUMNS = {"duration"}
MAX_CLIENTS = 1000


class ModelIntegrityError(RuntimeError):
    """Le fichier modèle ne correspond pas à l'empreinte approuvée."""


class PredictRequest(BaseModel):
    clients: List[Dict[str, Any]] = Field(..., min_length=1, max_length=MAX_CLIENTS)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_verified_model(path: Path, expected_sha256: Optional[str]):
    """Vérifie l'empreinte du fichier, puis seulement ensuite le charge."""
    if not expected_sha256:
        raise ModelIntegrityError("MODEL_SHA256 absent : empreinte approuvée inconnue.")
    path = Path(path)
    if not path.is_file():
        raise ModelIntegrityError(f"Modèle introuvable : {path}")
    actual = file_sha256(path)
    if actual != expected_sha256.strip().lower():
        raise ModelIntegrityError(
            f"SHA-256 du modèle ({actual[:12]}…) différent de l'empreinte approuvée "
            f"({expected_sha256[:12]}…) : démarrage refusé."
        )
    return joblib.load(path), actual


def create_app(
    model_path: Optional[Path] = None,
    expected_sha256: Optional[str] = None,
    threshold: Optional[float] = None,
) -> FastAPI:
    model_path = Path(model_path or os.getenv("MODEL_PATH", DEFAULT_MODEL_PATH))
    expected_sha256 = expected_sha256 or os.getenv("MODEL_SHA256")
    threshold = float(threshold if threshold is not None else os.getenv("DECISION_THRESHOLD", "0.5"))

    model, sha256 = load_verified_model(model_path, expected_sha256)
    features = [str(c) for c in getattr(model, "feature_names_in_", [])]
    if not features:
        raise ModelIntegrityError("Le modèle n'indique pas ses colonnes d'entrée.")

    app = FastAPI(title="Bank Marketing — service de prédiction")

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {"status": "ok", "model_sha256": sha256, "threshold": threshold,
                "features": features}

    @app.post("/predict")
    def predict(request: PredictRequest) -> Dict[str, Any]:
        columns = set().union(*(client.keys() for client in request.clients))
        leaked = sorted(columns & LEAKAGE_COLUMNS)
        if leaked:
            raise HTTPException(422, f"Colonnes interdites (fuite de données) : {leaked}")
        unknown = sorted(columns - set(features))
        if unknown:
            raise HTTPException(422, f"Colonnes inconnues : {unknown}")
        missing = [c for c in features
                   if any(c not in client for client in request.clients)]
        if missing:
            raise HTTPException(422, f"Colonnes manquantes : {missing}")

        frame = pd.DataFrame(request.clients, columns=features)
        try:
            proba = model.predict_proba(frame)[:, 1]
        except (ValueError, TypeError) as exc:
            raise HTTPException(422, f"Données invalides : {exc}") from exc

        return {
            "model_sha256": sha256,
            "threshold": threshold,
            "predictions": [
                {"probability": round(float(p), 6), "subscribe": bool(p >= threshold)}
                for p in proba
            ],
        }

    return app
