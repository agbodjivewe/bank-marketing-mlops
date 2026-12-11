
from typing import TypedDict, Literal


class PipelineState(TypedDict, total=False):
    """
    État partagé entre les agents du pipeline MLOps.
    """

    # Identification de l'exécution
    run_id: str

    # Informations sur les données
    dataset_ref: str
    dataset_hash: str

    # Informations sur le modèle entraîné
    model_ref: str
    model_hash: str
    metrics: dict[str, float]

    # Résultat de l'agent QA
    qa_report_ref: str

    # Décision du Quality Gate
    quality_gate: Literal["PENDING", "PASS", "FAIL"]

    # Approbation humaine
    human_approval: Literal["PENDING", "APPROVED", "REJECTED"]
    approval_model_hash: str

    # Résultat du déploiement
    release_status: Literal[
        "NOT_STARTED",
        "RELEASED",
        "FAILED"
    ]

    # Suivi et gestion des erreurs
    errors: list[str]
    trace: list[str]
