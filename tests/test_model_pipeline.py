"""Tests des modèles candidats (données synthétiques)."""

import pandas as pd
import pytest

from src.models.model_pipeline import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_candidates,
    compare_models,
    split_features_target,
)


@pytest.fixture
def train_df() -> pd.DataFrame:
    """100 clients dont 20 'yes', reconnaissables à leur solde élevé."""
    n, n_yes = 100, 20
    data = {col: [i % 7 for i in range(n)] for col in NUMERIC_FEATURES}
    data.update({col: ["a" if i % 2 else "b" for i in range(n)] for col in CATEGORICAL_FEATURES})
    data["balance"] = [5000 + i for i in range(n_yes)] + [i for i in range(n - n_yes)]
    data["y"] = ["yes"] * n_yes + ["no"] * (n - n_yes)
    return pd.DataFrame(data)


def test_features_exclude_duration_and_target(train_df: pd.DataFrame) -> None:
    X, y = split_features_target(train_df.assign(duration=999))
    assert "duration" not in X.columns
    assert "y" not in X.columns
    assert X.shape[1] == 15
    assert y.sum() == 20


def test_unknown_category_does_not_crash(train_df: pd.DataFrame) -> None:
    X, y = split_features_target(train_df)
    model = build_candidates()["logistic_regression"].fit(X, y)
    assert len(model.predict(X.head(1).assign(job="metier-jamais-vu"))) == 1


def test_logistic_regression_beats_baseline(train_df: pd.DataFrame) -> None:
    results = compare_models(train_df)
    assert results.loc["f1", "baseline"] == 0
    assert results.loc["accuracy", "baseline"] == pytest.approx(0.80)
    assert results.loc["f1", "logistic_regression"] > 0.9


def test_comparison_is_reproducible(train_df: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(compare_models(train_df), compare_models(train_df))