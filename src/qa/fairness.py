"""Analyse d'équité pour l'Agent QA.

Contrat : le dictionnaire renvoyé correspond au bloc "fairness"
du contrat n°1 qa_report (version 1.0, document d'équipe).
"""
import numpy as np
import pandas as pd
from fairlearn.metrics import MetricFrame, selection_rate
from sklearn.metrics import recall_score

AGE_BINS = [0, 29, 44, 59, 200]
AGE_LABELS = ["<30", "30-44", "45-59", "60+"]


def age_to_group(ages) -> np.ndarray:
    """Transforme des âges en tranches : <30, 30-44, 45-59, 60+."""
    serie = pd.Series(ages)
    if serie.isna().any():
        raise ValueError("Les âges contiennent des valeurs manquantes")
    groupes = pd.cut(serie, bins=AGE_BINS, labels=AGE_LABELS)
    return groupes.astype(str).to_numpy()


def _recall(y_true, y_pred):
    return recall_score(y_true, y_pred, zero_division=0)


def compute_fairness(y_true, y_proba, sensitive_features: dict,
                     threshold: float = 0.5, min_group_size: int = 30) -> dict:
    """Compare taux de sélection et recall entre groupes.

    y_true             : étiquettes réelles (0/1)
    y_proba            : probabilités prédites de la classe positive
    sensitive_features : {nom_de_la_variable: valeurs_par_client}
    threshold          : seuil de décision
    min_group_size     : en dessous, un groupe est signalé comme trop petit
    """
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba, dtype=float)

    if y_true.shape != y_proba.shape:
        raise ValueError("y_true et y_proba doivent avoir la même longueur")
    if y_true.size == 0:
        raise ValueError("Les entrées sont vides")
    if not sensitive_features:
        raise ValueError("Aucune variable sensible fournie")

    y_pred = (y_proba >= threshold).astype(int)

    resultat = {
        "sensitive_features": list(sensitive_features),
        "min_group_size": int(min_group_size),
        "demographic_parity_difference": {},
        "equal_opportunity_difference": {},
        "selection_rate_by_group": {},
        "recall_by_group": {},
        "group_sizes": {},
        "small_groups": {},
    }

    for nom, valeurs in sensitive_features.items():
        valeurs = np.asarray(valeurs)
        if valeurs.shape != y_true.shape:
            raise ValueError(f"'{nom}' n'a pas la même longueur que y_true")

        mf = MetricFrame(
            metrics={"selection_rate": selection_rate, "recall": _recall},
            y_true=y_true,
            y_pred=y_pred,
            sensitive_features=valeurs,
        )
        ecarts = mf.difference()

        tailles = pd.Series(y_true).groupby(valeurs).size()
        positifs = pd.Series(y_true).groupby(valeurs).sum()
        petits = [
            str(g) for g in tailles.index
            if tailles[g] < min_group_size or positifs[g] == 0
        ]

        resultat["demographic_parity_difference"][nom] = float(ecarts["selection_rate"])
        resultat["equal_opportunity_difference"][nom] = float(ecarts["recall"])
        resultat["selection_rate_by_group"][nom] = {
            str(g): float(v) for g, v in mf.by_group["selection_rate"].items()
        }
        resultat["recall_by_group"][nom] = {
            str(g): float(v) for g, v in mf.by_group["recall"].items()
        }
        resultat["group_sizes"][nom] = {str(g): int(n) for g, n in tailles.items()}
        resultat["small_groups"][nom] = petits

    return resultat