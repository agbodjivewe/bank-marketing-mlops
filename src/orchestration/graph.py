
from langgraph.graph import StateGraph, START, END

from src.orchestration.state import PipelineState


def quality_gate_node(state: PipelineState) -> dict:
    trace = state.get("trace", [])
    return {"trace": trace + ["Controle du Quality Gate"]}


def route_quality_gate(state: PipelineState) -> str:
    status = state.get("quality_gate", "PENDING")

    if status == "PASS":
        return "pass"
    if status == "FAIL":
        return "fail"
    return "pending"


def human_approval_node(state: PipelineState) -> dict:
    trace = state.get("trace", [])
    return {"trace": trace + ["Verification de l'approbation humaine"]}


def route_human_approval(state: PipelineState) -> str:
    approval = state.get("human_approval", "PENDING")
    model_hash = state.get("model_hash")
    approval_hash = state.get("approval_model_hash")

    if approval == "REJECTED":
        return "rejected"

    if approval == "PENDING":
        return "pending"

    if approval == "APPROVED":
        if model_hash and approval_hash == model_hash:
            return "approved"
        return "invalid"

    return "invalid"


def gate_fail_node(state: PipelineState) -> dict:
    trace = state.get("trace", [])
    return {"trace": trace + ["Quality Gate : FAIL - Pipeline arrete"]}


def gate_pending_node(state: PipelineState) -> dict:
    trace = state.get("trace", [])
    return {"trace": trace + ["Quality Gate : PENDING - Deploiement interdit"]}


def approval_node(state: PipelineState) -> dict:
    trace = state.get("trace", [])
    return {"trace": trace + ["Modele approuve - Hash verifie"]}


def rejection_node(state: PipelineState) -> dict:
    trace = state.get("trace", [])
    return {"trace": trace + ["Modele rejete - Deploiement interdit"]}


def approval_pending_node(state: PipelineState) -> dict:
    trace = state.get("trace", [])
    return {"trace": trace + ["Approbation en attente - Deploiement interdit"]}


def invalid_approval_node(state: PipelineState) -> dict:
    trace = state.get("trace", [])
    return {
        "trace": trace + [
            "Approbation invalide ou hash different - Deploiement interdit"
        ]
    }


def release_authorization_node(state: PipelineState) -> dict:
    trace = state.get("trace", [])
    return {
        "trace": trace + [
            "Agent Release : autorisation validee",
            "Deploiement Kubernetes reel non execute"
        ]
    }


def build_graph():
    workflow = StateGraph(PipelineState)

    workflow.add_node("quality_gate", quality_gate_node)
    workflow.add_node("gate_fail", gate_fail_node)
    workflow.add_node("gate_pending", gate_pending_node)

    workflow.add_node("human_approval", human_approval_node)
    workflow.add_node("approved", approval_node)
    workflow.add_node("rejected", rejection_node)
    workflow.add_node("approval_pending", approval_pending_node)
    workflow.add_node("invalid_approval", invalid_approval_node)

    workflow.add_node("release_authorization", release_authorization_node)

    workflow.add_edge(START, "quality_gate")

    workflow.add_conditional_edges(
        "quality_gate",
        route_quality_gate,
        {
            "pass": "human_approval",
            "fail": "gate_fail",
            "pending": "gate_pending",
        },
    )

    workflow.add_conditional_edges(
        "human_approval",
        route_human_approval,
        {
            "approved": "approved",
            "rejected": "rejected",
            "pending": "approval_pending",
            "invalid": "invalid_approval",
        },
    )

    workflow.add_edge("approved", "release_authorization")

    for node in [
        "gate_fail",
        "gate_pending",
        "rejected",
        "approval_pending",
        "invalid_approval",
        "release_authorization",
    ]:
        workflow.add_edge(node, END)

    return workflow.compile()
