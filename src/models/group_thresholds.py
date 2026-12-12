"""Seuils de décision par groupe (ici : tranche d'âge) pour réduire l'écart d'équité.

Le modèle de base ne change pas : seul le seuil « appeler / ne pas appeler »
dépend de la tranche d'âge du client. Les tranches sont celles de l'Agent QA
(src.qa.fairness.age_to_group), pour que l'entraînement et le contrôle
mesurent exactement les mêmes groupes.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from src.qa.fairness import age_to_group

GROUP_FEATURE = "age"
DEFAULT_THRESHOLD = 0.5
# Seuils testés : 0,30, 0,325, ..., 0,95
THRESHOLD_GRID = np.round(np.arange(0.30, 0.951, 0.025), 3)
# Contraintes de la recherche. Elles reprennent les seuils de config/quality_gate.yaml,
# avec une marge de 0,05 sur l'équité, car l'écart varie entre train et test.
MAX_SELECTION_GAP = 0.25
MIN_PRECISION = 0.30
MIN_RECALL = 0.40
MIN_F1 = 0.40


class GroupThresholdClassifier:
    """Modèle entraîné + un seuil de décision par tranche d'âge.

    predict_proba renvoie les probabilités du modèle de base, inchangées.
    predict applique le seuil de la tranche d'âge de chaque client.
    """

    def __init__(
        self,
        model: Any,
        thresholds: Dict[str, float],
        feature: str = GROUP_FEATURE,
        default_threshold: float = DEFAULT_THRESHOLD,
    ) -> None:
        self.model = model
        self.thresholds = {str(g): float(t) for g, t in thresholds.items()}
        self.feature = feature
        self.default_threshold = float(default_threshold)

    # Attributs du modèle de base, utilisés par l'Agent QA (run_qa)
    @property
    def classes_(self) -> np.ndarray:
        return self.model.classes_

    @property
    def feature_names_in_(self) -> np.ndarray:
        return self.model.feature_names_in_

    def groups(self, X: pd.DataFrame) -> np.ndarray:
        """Tranche d'âge de chaque client."""
        return age_to_group(X[self.feature].to_numpy())

    def decision_thresholds(self, X: pd.DataFrame) -> np.ndarray:
        """Seuil appliqué à chaque client ; seuil par défaut si sa tranche est inconnue."""
        return np.array(
            [self.thresholds.get(g, self.default_threshold) for g in self.groups(X)], dtype=float
        )

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        positive = list(self.classes_).index(1)
        proba = self.predict_proba(X)[:, positive]
        return (proba >= self.decision_thresholds(X)).astype(int)


def search_group_thresholds(
    y_true: Any,
    proba: Any,
    groups: Any,
    grid: np.ndarray = THRESHOLD_GRID,
    max_selection_gap: float = MAX_SELECTION_GAP,
    min_precision: float = MIN_PRECISION,
    min_recall: float = MIN_RECALL,
    min_f1: float = MIN_F1,
) -> Optional[Dict[str, Any]]:
    """Cherche un seuil par groupe qui maximise le F1 sous contraintes.

    Teste toutes les combinaisons de seuils de la grille (un par groupe). Une
    combinaison est valide si l'écart de taux de sélection entre groupes est
    <= max_selection_gap et si precision, recall et F1 atteignent leurs minimums.
    À utiliser sur des prédictions hors-pli du train, jamais sur le test.
    Renvoie None si aucune combinaison n'est valide.
    """
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)
    groups = np.asarray(groups).astype(str)
    grid = np.asarray(grid, dtype=float)
    if not (y_true.shape == proba.shape == groups.shape):
        raise ValueError("y_true, proba et groups doivent avoir la même longueur")
    n_positive = int(y_true.sum())
    if n_positive == 0:
        raise ValueError("y_true ne contient aucun cas positif")

    names = sorted(set(groups))
    k = len(names)
    # Pour chaque groupe et chaque seuil : vrais positifs et clients sélectionnés.
    # Chaque groupe occupe son propre axe : la somme couvre toutes les combinaisons.
    tp = np.zeros((len(grid),) * k)
    selected = np.zeros_like(tp)
    rates = []
    for axis, name in enumerate(names):
        mask = groups == name
        chosen = proba[mask][None, :] >= grid[:, None]  # (seuils, clients du groupe)
        shape = [1] * k
        shape[axis] = len(grid)
        tp = tp + (chosen & (y_true[mask] == 1)).sum(axis=1).reshape(shape)
        sel = chosen.sum(axis=1).reshape(shape)
        selected = selected + sel
        rates.append(np.broadcast_to(sel / mask.sum(), tp.shape))

    rates = np.stack(rates)
    gap = rates.max(axis=0) - rates.min(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(selected > 0, tp / selected, 0.0)
        recall = tp / n_positive
        f1 = np.where(tp > 0, 2 * precision * recall / (precision + recall), 0.0)

    valid = (
        (gap <= max_selection_gap)
        & (precision >= min_precision)
        & (recall >= min_recall)
        & (f1 >= min_f1)
    )
    if not valid.any():
        return None

    best = np.unravel_index(np.argmax(np.where(valid, f1, -1.0)), f1.shape)
    return {
        "thresholds": {name: float(grid[i]) for name, i in zip(names, best)},
        "f1": float(f1[best]),
        "precision": float(precision[best]),
        "recall": float(recall[best]),
        "selection_gap": float(gap[best]),
    }
