"""État partagé entre les agents du pipeline (contrat n°2 : docs/contracts/pipeline_state.md).

Règles :
- un nœud renvoie seulement les champs qu'il modifie ;
- errors et trace ont un réducteur d'ajout : un nœud renvoie SES nouvelles lignes,
  jamais la liste complète (sinon les lignes seraient dupliquées).
"""

import operator
from typing import Annotated, Literal, TypedDict


class PipelineState(TypedDict, total=False):
    # Exécution
    pipeline_run_id: str
    raw_data_path: str
    artifacts_dir: str
    status: Literal[
        "running", "failed", "gate_failed", "awaiting_approval",
        "rejected", "approval_invalid", "release_authorized", "released", "rolled_back",
    ]
    current_step: str
    errors: Annotated[list[str], operator.add]
    trace: Annotated[list[str], operator.add]

    # Agent Data (membre 1)
    dataset_sha256: str
    dataset_uri: str
    data_report_uri: str
    data_local_dir: str

    # Agent Training (membre 1)
    model_run_id: str
    model_name: str
    model_sha256: str
    model_uri: str
    training_result_uri: str
    metrics: dict[str, float]

    # Agent QA + Quality Gate (membre 3)
    qa_report_uri: str
    gate_decision: Literal["PASS", "FAIL"]
    gate_decision_uri: str

    # Approbation humaine (membre 3) et Release (membre 2)
    approval_status: Literal["PENDING", "APPROVED", "REJECTED", "INVALID"]
    approval_reason: str
    approval_uri: str
    release_status: Literal["NOT_STARTED", "AUTHORIZED", "RELEASED", "FAILED"]
    image_tag: str
