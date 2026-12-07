"""Modèles candidats et comparaison par validation croisée (jeu train uniquement)."""

from __future__ import annotations

import argparse
from typing import Dict, List, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, precision_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.data_preparation import DEFAULT_RANDOM_STATE, LEAKAGE_COLUMNS
from src.data.data_validation import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS, TARGET_COLUMN

NUMERIC_FEATURES: List[str] = [c for c in NUMERIC_COLUMNS if c not in LEAKAGE_COLUMNS]
CATEGORICAL_FEATURES: List[str] = [c for c in CATEGORICAL_COLUMNS if c != TARGET_COLUMN]

SCORING = {
    "f1": "f1",
    # zero_division=0 : un modèle qui ne prédit jamais "yes" obtient 0
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
    "balanced_accuracy": "balanced_accuracy",
    "accuracy": "accuracy",
}


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Sépare les variables explicatives de la cible (yes -> 1, no -> 0)."""
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = (df[TARGET_COLUMN] == "yes").astype(int)
    return X, y


def build_preprocessor() -> ColumnTransformer:
    """Normalise les colonnes numériques et encode les colonnes catégorielles."""
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ],
        # HistGradientBoosting n'accepte pas les matrices creuses
        sparse_threshold=0,
    )

def build_candidates(random_state: int = DEFAULT_RANDOM_STATE) -> Dict[str, Pipeline]:
    """Retourne les modèles à comparer, chacun avec son prétraitement."""
    classifiers = {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=random_state
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            class_weight="balanced",
            n_jobs=-1,
            random_state=random_state,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            class_weight="balanced", random_state=random_state
        ),
    }
    return {
        name: Pipeline([("preprocess", build_preprocessor()), ("model", clf)])
        for name, clf in classifiers.items()
    }


def compare_models(
    train_df: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> pd.DataFrame:
    """Moyenne des métriques de chaque modèle en validation croisée stratifiée."""
    X, y = split_features_target(train_df)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    results = {}
    for name, pipeline in build_candidates(random_state).items():
        scores = cross_validate(pipeline, X, y, cv=cv, scoring=SCORING, error_score="raise")
        results[name] = {metric: scores[f"test_{metric}"].mean() for metric in SCORING}
    return pd.DataFrame(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare les modèles sur le jeu train.")
    parser.add_argument("--train", required=True, help="Chemin vers train.csv")
    args = parser.parse_args()
    print(compare_models(pd.read_csv(args.train)).round(4).to_string())