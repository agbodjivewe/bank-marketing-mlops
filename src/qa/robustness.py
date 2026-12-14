"""Test de robustesse pour l'Agent QA (cahier des charges §2.1 : « robustesse »).

On rejoue le jeu de test après des perturbations réalistes et on mesure la baisse de
performance par rapport aux données propres :

- numeric_noise      : bruit gaussien sur les variables numériques (10 % de leur écart-type),
                       comme des erreurs de mesure ou d'arrondi ;
- unseen_categories  : 10 % des valeurs de chaque variable catégorielle remplacées par
                       une catégorie jamais vue (erreur de saisie, nouvelle modalité).

Les perturbations utilisent une graine fixe : le résultat est reproductible.
Ce bloc MESURE seulement ; il n'est pas (encore) une règle du Quality Gate.
"""

from __future__ import annotations

from typing import Callable, Dict

import numpy as np
import pandas as pd

from src.qa.metrics import compute_metrics

NOISE_SCALE = 0.10
UNSEEN_RATE = 0.10
UNSEEN_VALUE = "__inconnu__"
TRACKED = ("f1", "pr_auc")


def _numeric_noise(X: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    X = X.copy()
    for col in X.select_dtypes(include="number").columns:
        std = float(X[col].std()) or 1.0
        noisy = X[col].astype(float) + rng.normal(0.0, NOISE_SCALE * std, size=len(X))
        # Les colonnes entières (âge, nombre d'appels…) restent entières, comme en vrai.
        X[col] = np.round(noisy).astype(X[col].dtype) if pd.api.types.is_integer_dtype(X[col]) else noisy
    return X


def _unseen_categories(X: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    X = X.copy()
    for col in X.select_dtypes(exclude="number").columns:
        mask = rng.random(len(X)) < UNSEEN_RATE
        X[col] = X[col].astype(object).where(~mask, UNSEEN_VALUE)
    return X


PERTURBATIONS: Dict[str, Callable[[pd.DataFrame, np.random.Generator], pd.DataFrame]] = {
    "numeric_noise": _numeric_noise,
    "unseen_categories": _unseen_categories,
}


def compute_robustness(predict_proba: Callable[[pd.DataFrame], np.ndarray], X_test: pd.DataFrame,
                       y_test, clean_metrics: dict, threshold: float = 0.5,
                       seed: int = 42) -> dict:
    """Métriques sur données perturbées et baisse par rapport aux données propres.

    predict_proba : fonction X -> probabilité de la classe positive
    clean_metrics : bloc "metrics" calculé sur les données propres
    """
    if not isinstance(X_test, pd.DataFrame):
        raise ValueError("Le test de robustesse attend un DataFrame (noms de colonnes)")
    result = {"seed": seed, "noise_scale": NOISE_SCALE, "unseen_rate": UNSEEN_RATE,
              "perturbations": {}}
    worst = 0.0
    for name, perturb in PERTURBATIONS.items():
        rng = np.random.default_rng(seed)
        metrics = compute_metrics(y_test, predict_proba(perturb(X_test, rng)), threshold)
        drops = {m: round(float(clean_metrics[m]) - float(metrics[m]), 6) for m in TRACKED}
        result["perturbations"][name] = {
            **{m: float(metrics[m]) for m in TRACKED},
            "drop": drops,
        }
        worst = max(worst, drops["pr_auc"])
    result["max_pr_auc_drop"] = round(worst, 6)
    return result
