"""Tests des seuils de décision par tranche d'âge."""

import joblib
import numpy as np
import pandas as pd
import pytest

from src.models.group_thresholds import GroupThresholdClassifier, search_group_thresholds


class FixedProbaModel:
    """Faux modèle : renvoie la colonne 'p' comme probabilité de la classe 1."""

    classes_ = np.array([0, 1])
    feature_names_in_ = np.array(["age", "p"])

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = X["p"].to_numpy(dtype=float)
        return np.column_stack([1 - p, p])


def test_each_age_group_uses_its_own_threshold() -> None:
    X = pd.DataFrame({"age": [25, 25, 70, 70, 40], "p": [0.6, 0.7, 0.7, 0.9, 0.55]})
    model = GroupThresholdClassifier(FixedProbaModel(), {"<30": 0.65, "60+": 0.8, "30-44": 0.5})

    assert model.decision_thresholds(X).tolist() == [0.65, 0.65, 0.8, 0.8, 0.5]
    # 0,6 < 0,65 et 0,7 < 0,8 : refusés malgré une probabilité > 0,5
    assert model.predict(X).tolist() == [0, 1, 0, 1, 1]
    # Les probabilités ne sont pas modifiées
    assert model.predict_proba(X)[:, 1].tolist() == X["p"].tolist()
    assert list(model.feature_names_in_) == ["age", "p"]


def test_unknown_group_falls_back_to_default_threshold() -> None:
    X = pd.DataFrame({"age": [50], "p": [0.5]})
    model = GroupThresholdClassifier(FixedProbaModel(), {"<30": 0.9})
    assert model.decision_thresholds(X).tolist() == [0.5]
    assert model.predict(X).tolist() == [1]


def test_model_survives_save_and_reload(tmp_path) -> None:
    X = pd.DataFrame({"age": [25, 70], "p": [0.6, 0.7]})
    model = GroupThresholdClassifier(FixedProbaModel(), {"<30": 0.65, "60+": 0.6})
    joblib.dump(model, tmp_path / "model.joblib")
    reloaded = joblib.load(tmp_path / "model.joblib")
    assert reloaded.thresholds == model.thresholds
    assert reloaded.predict(X).tolist() == model.predict(X).tolist()


def test_search_reduces_the_gap_between_groups() -> None:
    # Groupe A : le modèle donne des probabilités élevées à tout le monde.
    # Avec un seuil unique de 0,5, A est sélectionné à 100 % et B à 25 % (écart 0,75).
    y = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    proba = np.array([0.9, 0.8, 0.7, 0.6, 0.6, 0.4, 0.3, 0.2])
    groups = np.array(["A"] * 4 + ["B"] * 4)

    found = search_group_thresholds(
        y, proba, groups, grid=np.array([0.35, 0.5, 0.75]),
        max_selection_gap=0.25, min_precision=0.5, min_recall=0.5, min_f1=0.5,
    )

    assert found is not None
    assert found["selection_gap"] <= 0.25
    assert found["thresholds"] == {"A": 0.75, "B": 0.35}
    assert found["precision"] == pytest.approx(1.0)
    assert found["recall"] == pytest.approx(1.0)


def test_search_returns_none_when_constraints_are_impossible() -> None:
    y = np.array([1, 0, 1, 0])
    proba = np.array([0.6, 0.6, 0.6, 0.6])
    groups = np.array(["A", "A", "B", "B"])
    assert search_group_thresholds(y, proba, groups, min_precision=0.9) is None


def test_search_rejects_inconsistent_inputs() -> None:
    with pytest.raises(ValueError, match="même longueur"):
        search_group_thresholds([1, 0], [0.5], ["A", "A"])
    with pytest.raises(ValueError, match="aucun cas positif"):
        search_group_thresholds([0, 0], [0.5, 0.4], ["A", "B"])
