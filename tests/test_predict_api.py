"""Tests du relais vers le modèle déployé (service de prédiction simulé)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.main import app

SHA = "b" * 64
CLIENT = {"age": 41, "job": "management", "marital": "married", "balance": 1200}


class FakeServing(BaseHTTPRequestHandler):
    """Imite src/serving/app.py : /health et /predict."""

    def _send(self, code, body):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(body).encode("utf-8"))

    def do_GET(self):  # noqa: N802
        self._send(200, {"status": "ok", "model_sha256": SHA, "threshold": 0.5,
                         "features": ["age", "job"]})

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if "duration" in body["clients"][0]:
            self._send(422, {"detail": "Colonnes interdites (fuite de données) : ['duration']"})
        else:
            self._send(200, {"model_sha256": SHA, "threshold": 0.5,
                             "predictions": [{"probability": 0.73, "subscribe": True}]})

    def log_message(self, *args):
        pass


@pytest.fixture
def serving(monkeypatch, tmp_path: Path):
    server = HTTPServer(("127.0.0.1", 0), FakeServing)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("SERVING_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path))
    models = tmp_path / "models"
    models.mkdir()
    (models / "production.json").write_text(json.dumps({
        "pipeline_run_id": "20261215T120000Z-abc123", "model_sha256": SHA,
        "approver": "Membre 1", "deployed_at": "2026-12-15T12:00:00Z"}), encoding="utf-8")
    yield
    server.shutdown()


def test_prediction_comes_from_the_deployed_model(serving) -> None:
    body = TestClient(app).post("/api/predict", json={"client": CLIENT}).json()
    assert body["probability"] == 0.73 and body["subscribe"] is True
    assert body["model_sha256"] == SHA == body["production"]["model_sha256"]


def test_serving_health_matches_the_production_registry(serving) -> None:
    body = TestClient(app).get("/api/serving/health").json()
    assert body["matches_registry"] is True
    assert body["features"] == ["age", "job"]


def test_leakage_column_is_refused_by_the_service(serving) -> None:
    response = TestClient(app).post("/api/predict", json={"client": {**CLIENT, "duration": 300}})
    assert response.status_code == 422
    assert "duration" in response.json()["detail"]


def test_unreachable_service_explains_the_port_forward(monkeypatch) -> None:
    monkeypatch.setenv("SERVING_URL", "http://127.0.0.1:9")  # port fermé
    response = TestClient(app).post("/api/predict", json={"client": CLIENT})
    assert response.status_code == 503
    assert "port-forward" in response.json()["detail"]


def test_request_is_limited_to_simple_values() -> None:
    client = TestClient(app)
    assert client.post("/api/predict", json={"client": {"age": [1, 2]}}).status_code == 422
    too_many = {f"c{i}": 1 for i in range(31)}
    assert client.post("/api/predict", json={"client": too_many}).status_code == 422
