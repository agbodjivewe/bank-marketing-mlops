"""Utiliser le modèle DÉPLOYÉ depuis l'interface (formulaire « Prédire »).

Le navigateur ne parle jamais directement au cluster : l'API relaie la requête vers le
service de prédiction Kubernetes (src/serving/app.py), rendu accessible en local par

    kubectl --context minikube -n bank-mlops port-forward svc/bank-mlops-serving 8090:80

Garde-fous :
- un seul client par requête, au plus 30 champs, valeurs simples (texte ou nombre) ;
- le service déployé revérifie tout (colonnes connues, pas de `duration`, types) ;
- la réponse indique l'empreinte du modèle qui a répondu, comparée au registre
  models/production.json : on sait toujours quel modèle a prédit.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Dict, Union

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.api.pipeline_routes import artifacts_dir
from src.models.registry import load_production

router = APIRouter(prefix="/api", tags=["prediction"])
TIMEOUT_S = 5
PORT_FORWARD = ("kubectl --context minikube -n bank-mlops port-forward "
                "svc/bank-mlops-serving 8090:80")


def serving_url() -> str:
    return os.getenv("SERVING_URL", "http://localhost:8090").rstrip("/")


class PredictRequest(BaseModel):
    client: Dict[str, Union[str, int, float]] = Field(..., max_length=30)


def _call(path: str, payload: Dict[str, Any] | None = None) -> Dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(f"{serving_url()}{path}", data=data,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:  # erreur renvoyée par le service : on relaie le message
        try:
            detail = json.loads(exc.read().decode("utf-8")).get("detail", str(exc))
        except ValueError:
            detail = str(exc)
        raise HTTPException(422 if exc.code == 422 else 502, detail) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise HTTPException(503, "Service de prédiction injoignable. Le modèle est-il déployé ? "
                                 f"Ouvrez l'accès local : {PORT_FORWARD}") from exc


def _production() -> Dict[str, Any] | None:
    entry = load_production(artifacts_dir())
    if entry is None:
        return None
    return {k: entry.get(k) for k in ("pipeline_run_id", "model_sha256", "image",
                                      "approver", "deployed_at")}


@router.get("/serving/health")
def serving_health() -> Dict[str, Any]:
    """État du service déployé : modèle servi, seuil, colonnes attendues."""
    health = _call("/health")
    production = _production()
    return {**health, "production": production,
            "matches_registry": bool(production)
            and production.get("model_sha256") == health.get("model_sha256")}


@router.post("/predict")
def predict(request: PredictRequest) -> Dict[str, Any]:
    """Prédiction pour un client, par le modèle déployé sur Kubernetes."""
    result = _call("/predict", {"clients": [request.client]})
    prediction = (result.get("predictions") or [None])[0]
    if prediction is None:
        raise HTTPException(502, "Réponse inattendue du service de prédiction.")
    return {"model_sha256": result.get("model_sha256"), "threshold": result.get("threshold"),
            **prediction, "production": _production()}
