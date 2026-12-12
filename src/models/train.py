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
from sklearn.model_selection import StratifiedKFold, cross_val_predict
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
from src.models.group_thresholds import (
    DEFAULT_THRESHOLD,
    GROUP_FEATURE,
    MAX_SELECTION_GAP,
    MIN_F1,
    MIN_PRECISION,
    MIN_RECALL,
    GroupThresholdClassifier,
    search_group_thresholds,
)
from src.models.model_pipeline import build_candidates, compare_models, split_features_target
from src.qa.fairness import age_to_group

SELECTION_METRIC = "pr_auc"
EXPERIMENT_NAME = "bank-marketing"
CV_SPLITS = 5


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


def choose_decision_policy(
    pipeline: Any, X_train: pd.DataFrame, y_train: pd.Series, random_state: int
) -> Dict[str, Any]:
    """Choisit les seuils par tranche d'âge sur des prédictions hors-pli du train.

    Chaque client du train est prédit par un modèle qui ne l'a pas vu
    (validation croisée) : le test n'intervient pas dans ce choix.
    """
    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=random_state)
    proba = cross_val_predict(pipeline, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    found = search_group_thresholds(y_train, proba, age_to_group(X_train[GROUP_FEATURE].to_numpy()))
    constraints = {
        "max_selection_gap": MAX_SELECTION_GAP,
        "min_precision": MIN_PRECISION,
        "min_recall": MIN_RECALL,
        "min_f1": MIN_F1,
    }
    if found is None:
        return {
            "type": "single_threshold",
            "threshold": DEFAULT_THRESHOLD,
            "reason": "aucune combinaison de seuils par groupe ne respecte les contraintes",
            "constraints": constraints,
        }
    return {
        "type": "per_group_threshold",
        "feature": GROUP_FEATURE,
        "groups_definition": "src.qa.fairness.age_to_group",
        "thresholds": found["thresholds"],
        "default_threshold": DEFAULT_THRESHOLD,
        "constraints": constraints,
        "cv_oof_metrics": {k: found[k] for k in ("f1", "precision", "recall", "selection_gap")},
    }


def train_model(
    data_dir: Union[str, Path],
    output_dir: Union[str, Path] = "artifacts/models",
    random_state: int = DEFAULT_RANDOM_STATE,
    group_thresholds: bool = True,
) -> Dict[str, Any]:
    """Compare les modèles, entraîne le meilleur et enregistre le résultat.

    group_thresholds : si True, cherche un seuil de décision par tranche d'âge
    (voir src/models/group_thresholds.py) ; sinon seuil unique de 0,5.
    """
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

        # 2. Seuils de décision, choisis eux aussi sur le train uniquement
        X_train, y_train = split_features_target(data["train"])
        if group_thresholds:
            policy = choose_decision_policy(
                build_candidates(random_state)[best_name], X_train, y_train, random_state
            )
        else:
            policy = {"type": "single_threshold", "threshold": DEFAULT_THRESHOLD,
                      "reason": "seuils par groupe désactivés"}

        # 3. Entraînement sur tout le train, puis évaluation sur le test
        pipeline = build_candidates(random_state)[best_name].fit(X_train, y_train)
        model: Any = pipeline
        if policy["type"] == "per_group_threshold":
            model = GroupThresholdClassifier(pipeline, policy["thresholds"])
        test_metrics = evaluate(model, data["test"])

        # 4. Sauvegarde du modèle et de sa fiche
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
            "hyperparameters": {
                k: v if isinstance(v, (int, float, str, bool, type(None))) else str(v)
                for k, v in pipeline.named_steps["model"].get_params().items()
            },
            "cv_metrics": {k: float(v) for k, v in cv_results[best_name].items()},
            "decision_policy": policy,
            "test_metrics": test_metrics,
        }
        (out_dir / "training_result.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        mlflow.log_params(
            {k: result[k] for k in ("model_name", "dataset_sha256", "selection_metric", "random_state")}
        )
        mlflow.set_tag("model_sha256", result["model_sha256"])
        mlflow.set_tag("decision_policy", policy["type"])
        if policy["type"] == "per_group_threshold":
            # MLflow n'accepte pas "<" ni "+" dans un nom : "<30" -> "lt30", "60+" -> "60plus"
            mlflow.log_params({
                "threshold_age_" + g.replace("<", "lt").replace("+", "plus"): t
                for g, t in policy["thresholds"].items()
            })
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        mlflow.log_artifacts(str(out_dir))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entraîne et enregistre le meilleur modèle.")
    parser.add_argument("--data-dir", required=True, help="Dossier contenant metadata.json")
    args = parser.parse_args()
    print(json.dumps(train_model(args.data_dir), indent=2, ensure_ascii=False))