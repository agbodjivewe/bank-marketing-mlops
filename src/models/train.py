"""Entraînement reproductible du meilleur modèle, avec suivi MLflow."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, Union

import joblib
import mlflow
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.data.data_preparation import DEFAULT_RANDOM_STATE
from src.data.data_versioning import compute_sha256
from src.models.model_pipeline import build_candidates, compare_models, split_features_target
from src.models.provenance import collect_provenance

SELECTION_METRIC = "pr_auc"
EXPERIMENT_NAME = "bank-marketing"


def load_verified_data(data_dir: Path) -> Dict[str, Any]:
    """Charge train/test après avoir vérifié leur SHA-256 dans metadata.json."""
    metadata = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
    data: Dict[str, Any] = {"metadata": metadata}
    for name in ("train", "test"):
        path = data_dir / f"{name}.csv"
        if compute_sha256(path) != metadata["files"][name]["sha256"]:
            raise ValueError(f"{path.name} a été modifié : SHA-256 différent de metadata.json.")
        data[name] = pd.read_csv(path)
    return data


def evaluate(model: Any, df: pd.DataFrame) -> Dict[str, float]:
    """Calcule les métriques du modèle sur un jeu de données."""
    X, y = split_features_target(df)
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    return {
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred)),
        "pr_auc": float(average_precision_score(y, proba)),
        "roc_auc": float(roc_auc_score(y, proba)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
    }


def train_model(
    data_dir: Union[str, Path],
    output_dir: Union[str, Path] = "artifacts/models",
    random_state: int = DEFAULT_RANDOM_STATE,
) -> Dict[str, Any]:
    """Compare les modèles, entraîne le meilleur et enregistre le résultat."""
    data = load_verified_data(Path(data_dir))
    files = data["metadata"]["files"]

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns"))
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name="training") as run:
        # 1. Choix du modèle : validation croisée sur le train uniquement
        cv_results = compare_models(data["train"], random_state=random_state)
        for name in cv_results.columns:
            with mlflow.start_run(run_name=name, nested=True):
                mlflow.log_metrics({f"cv_{k}": v for k, v in cv_results[name].items()})
        best_name = str(cv_results.loc[SELECTION_METRIC].idxmax())

        # 2. Entraînement sur tout le train, puis évaluation sur le test
        X_train, y_train = split_features_target(data["train"])
        model = build_candidates(random_state)[best_name].fit(X_train, y_train)
        test_metrics = evaluate(model, data["test"])

        # 3. Sauvegarde du modèle et de sa fiche
        out_dir = Path(output_dir) / run.info.run_id
        out_dir.mkdir(parents=True)
        model_path = out_dir / "model.joblib"
        joblib.dump(model, model_path)

        result = {
            "mlflow_run_id": run.info.run_id,
            "model_name": best_name,
            "model_sha256": compute_sha256(model_path),
            "dataset_sha256": data["metadata"]["raw"]["sha256"],
            "train_sha256": files["train"]["sha256"],
            "test_sha256": files["test"]["sha256"],
            "selection_metric": SELECTION_METRIC,
            "random_state": random_state,
            # Registre : version du code, auteur et date (cahier des charges §2.3)
            **collect_provenance(),
            "hyperparameters": {
                k: v if isinstance(v, (int, float, str, bool, type(None))) else str(v)
                for k, v in model.named_steps["model"].get_params().items()
            },
            "cv_metrics": {k: float(v) for k, v in cv_results[best_name].items()},
            "test_metrics": test_metrics,
        }
        (out_dir / "training_result.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        mlflow.log_params(
            {k: result[k] for k in ("model_name", "dataset_sha256", "selection_metric", "random_state")}
        )
        mlflow.set_tags({"model_sha256": result["model_sha256"],
                         "git_commit": result["git_commit"], "author": result["author"]})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        mlflow.log_artifacts(str(out_dir))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entraîne et enregistre le meilleur modèle.")
    parser.add_argument("--data-dir", required=True, help="Dossier contenant metadata.json")
    args = parser.parse_args()
    print(json.dumps(train_model(args.data_dir), indent=2, ensure_ascii=False))