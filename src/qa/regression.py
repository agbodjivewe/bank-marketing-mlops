"""Tests de régression pour l'Agent QA.

Contrat : le dictionnaire renvoyé correspond au bloc "regression"
du contrat n°1 qa_report (version 1.0, document d'équipe).
"""

# Valeurs PROVISOIRES : elles migreront dans config/quality_gate.yaml.
DEFAULT_MAX_DROP = {"f1": 0.02, "precision": 0.02, "recall": 0.02, "pr_auc": 0.02}


def compute_regression(current: dict, baseline: dict | None = None,
                       baseline_run_id: str | None = None,
                       max_drop: dict | None = None) -> dict:
    """Compare les métriques courantes à celles d'une exécution précédente.

    current         : métriques du modèle évalué (bloc "metrics" du rapport QA)
    baseline        : métriques de l'exécution de référence, ou None au premier run
    baseline_run_id : identifiant du run de référence
    max_drop        : baisse maximale acceptée par métrique (valeurs >= 0)
    """
    tolerances = dict(DEFAULT_MAX_DROP if max_drop is None else max_drop)
    if not tolerances:
        raise ValueError("Aucune métrique à suivre")
    if any(v < 0 for v in tolerances.values()):
        raise ValueError("Les tolérances doivent être positives ou nulles")

    resultat = {
        "baseline_run_id": baseline_run_id,
        "baseline_available": baseline is not None,
        "tolerances": tolerances,
        "deltas": {},
        "regressed_metrics": [],
        "passed": True,
    }

    if baseline is None:
        return resultat

    for nom, tolerance in tolerances.items():
        if nom not in current:
            raise ValueError(f"Métrique '{nom}' absente des métriques courantes")
        if nom not in baseline:
            raise ValueError(f"Métrique '{nom}' absente de la baseline")

        delta = round(float(current[nom]) - float(baseline[nom]), 6)
        resultat["deltas"][nom] = delta
        if delta < -tolerance - 1e-9:
            resultat["regressed_metrics"].append(nom)

    resultat["passed"] = len(resultat["regressed_metrics"]) == 0
    return resultat