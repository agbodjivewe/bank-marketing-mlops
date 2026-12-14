"""Tests du test de robustesse (src/qa/robustness.py)."""
import numpy as np
import pandas as pd
import pytest

from src.qa.metrics import compute_metrics
from src.qa.robustness import UNSEEN_VALUE, _numeric_noise, _unseen_categories, compute_robustness


def make_data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"age": rng.integers(20, 70, n), "balance": rng.normal(1000, 300, n),
                      "job": rng.choice(["admin.", "technician"], n)})
    y = (X["age"] > 45).astype(int).to_numpy()
    return X, y


def proba_from_age(X):
    return np.clip((X["age"].to_numpy() - 20) / 50, 0, 1)


def test_perturbations_keep_shape_and_types():
    X, _ = make_data()
    noisy = _numeric_noise(X, np.random.default_rng(1))
    assert noisy.shape == X.shape and noisy["age"].dtype == X["age"].dtype
    assert not noisy["balance"].equals(X["balance"])
    unseen = _unseen_categories(X, np.random.default_rng(1))
    share = (unseen["job"] == UNSEEN_VALUE).mean()
    assert 0.03 < share < 0.2
    assert (X["job"] != UNSEEN_VALUE).all()  # les données d'origine ne sont pas modifiées


def test_robustness_reports_drops_and_is_reproducible():
    X, y = make_data()
    clean = compute_metrics(y, proba_from_age(X))
    first = compute_robustness(proba_from_age, X, y, clean)
    second = compute_robustness(proba_from_age, X, y, clean)

    assert first == second  # graine fixe
    assert set(first["perturbations"]) == {"numeric_noise", "unseen_categories"}
    # le « modèle » ignore job : une catégorie inconnue ne change rien
    assert first["perturbations"]["unseen_categories"]["drop"]["pr_auc"] == pytest.approx(0)
    assert first["max_pr_auc_drop"] >= 0


def test_robustness_needs_column_names():
    X, y = make_data()
    with pytest.raises(ValueError, match="DataFrame"):
        compute_robustness(proba_from_age, X.to_numpy(), y, {"f1": 1, "pr_auc": 1})
