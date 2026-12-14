"""Tests du service de prédiction (modèle entraîné sur données synthétiques)."""

from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient

from src.models.model_pipeline import build_candidates
from src.serving.app import ModelIntegrityError, create_app, file_sha256
from tests.test_data_preparation import make_bank_df


@pytest.fixture(scope="module")
def model_file(tmp_path_factory) -> Path:
    df = make_bank_df(n=80, n_yes=20)
    X = df.drop(columns=["y", "duration"])
    y = (df["y"] == "yes").astype(int)
    model = next(iter(build_candidates().values())).fit(X, y)
    path = tmp_path_factory.mktemp("model") / "model.joblib"
    joblib.dump(model, path)
    return path


@pytest.fixture
def client(model_file: Path) -> TestClient:
    return TestClient(create_app(model_file, file_sha256(model_file)))


def one_client() -> dict:
    row = make_bank_df(n=1, n_yes=0).drop(columns=["y", "duration"]).iloc[0]
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}


def test_health_exposes_the_verified_fingerprint(client, model_file) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_sha256"] == file_sha256(model_file)
    assert "duration" not in body["features"]


def test_predict_returns_a_probability_per_client(client) -> None:
    response = client.post("/predict", json={"clients": [one_client(), one_client()]})
    assert response.status_code == 200
    predictions = response.json()["predictions"]
    assert len(predictions) == 2
    assert all(0.0 <= p["probability"] <= 1.0 for p in predictions)


def test_duration_is_refused_as_leakage(client) -> None:
    response = client.post("/predict", json={"clients": [{**one_client(), "duration": 120}]})
    assert response.status_code == 422
    assert "fuite" in response.json()["detail"]


def test_missing_and_unknown_columns_are_refused(client) -> None:
    incomplete = one_client()
    del incomplete["age"]
    assert client.post("/predict", json={"clients": [incomplete]}).status_code == 422
    assert client.post("/predict", json={"clients": [{**one_client(), "x": 1}]}).status_code == 422


def test_empty_request_is_refused(client) -> None:
    assert client.post("/predict", json={"clients": []}).status_code == 422


def test_service_refuses_to_start_with_a_replaced_model(model_file, tmp_path) -> None:
    other = tmp_path / "model.joblib"
    other.write_bytes(model_file.read_bytes() + b"\0")
    with pytest.raises(ModelIntegrityError, match="démarrage refusé"):
        create_app(other, file_sha256(model_file))


def test_service_refuses_to_start_without_approved_fingerprint(model_file, monkeypatch) -> None:
    monkeypatch.delenv("MODEL_SHA256", raising=False)
    with pytest.raises(ModelIntegrityError, match="MODEL_SHA256"):
        create_app(model_file)
