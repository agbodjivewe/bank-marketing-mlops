"""Contrôle de fuite de données pour l'Agent QA.

Contrat : le dictionnaire renvoyé correspond au bloc "leakage_check"
du contrat n°1 qa_report (version 1.0, document d'équipe).
"""

DEFAULT_FORBIDDEN = ("duration",)


def _normaliser(nom: str) -> str:
    """Retire le préfixe d'un ColumnTransformer ('num__duration' -> 'duration')."""
    nom = str(nom).strip().lower()
    if "__" in nom:
        nom = nom.rsplit("__", 1)[1]
    return nom


def check_leakage(feature_names, forbidden=DEFAULT_FORBIDDEN) -> dict:
    """Vérifie qu'aucune variable interdite n'est utilisée par le modèle.

    feature_names : noms des variables vues par le modèle
    forbidden     : noms de variables interdites (insensible à la casse)

    Une variable est signalée si, une fois le préfixe retiré, son nom est
    identique à une variable interdite, ou commence par celle-ci suivie de '_'
    (cas d'une variable catégorielle encodée en colonnes binaires).
    """
    noms = [str(n) for n in feature_names]
    if not noms:
        raise ValueError("La liste des variables du modèle est vide")

    interdites = [str(f).strip().lower() for f in forbidden]
    trouvees = []
    for nom in noms:
        normalise = _normaliser(nom)
        for f in interdites:
            if normalise == f or normalise.startswith(f + "_"):
                trouvees.append(nom)
                break

    return {
        "forbidden_features": list(forbidden),
        "found": trouvees,
        "passed": len(trouvees) == 0,
    }