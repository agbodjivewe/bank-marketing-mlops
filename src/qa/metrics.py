"""Calcul des métriques de classification pour l'Agent QA.

Contrat : le dictionnaire renvoyé correspond au bloc "metrics"
du contrat n°1 qa_report (version 1.0, document d'équipe).
"""
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(y_true, y_proba, threshold: float = 0.5) -> dict:
    """Calcule les métriques à partir des vraies étiquettes et des probabilités.

    y_true    : étiquettes réelles (0 = non, 1 = oui)
    y_proba   : probabilité prédite de la classe positive, entre 0 et 1
    threshold : seuil de décision (proba >= seuil => prédiction 1)
    """
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba, dtype=float)

    if y_true.shape != y_proba.shape:
        raise ValueError("y_true et y_proba doivent avoir la même longueur")
    if y_true.size == 0:
        raise ValueError("Les entrées sont vides")
    if not set(np.unique(y_true)) <= {0, 1}:
        raise ValueError("y_true ne doit contenir que des 0 et des 1")
    if len(np.unique(y_true)) < 2:
        raise ValueError("y_true doit contenir les deux classes (0 et 1)")
    if np.isnan(y_proba).any() or y_proba.min() < 0 or y_proba.max() > 1:
        raise ValueError("y_proba doit être comprise entre 0 et 1, sans NaN")

    y_pred = (y_proba >= threshold).astype(int)

    return {
        "decision_threshold": float(threshold),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
    }