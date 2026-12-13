"""Approche AGENTIQUE : les mêmes étapes, orchestrées par un graphe LangGraph.

GRAPHE TEMPORAIRE, écrit uniquement pour la comparaison : le graphe officiel est
celui du membre 2 (src/orchestration/). Celui-ci suit la proposition de contrat
docs/contracts/pipeline_state.md. Les mesures définitives seront refaites avec
le graphe officiel quand il appellera les agents.

Différences avec l'approche classique :
- un état partagé, typé, que chaque nœud complète ;
- après chaque agent, un routage : un échec mène à notify_failure, sans exception ;
- une trace structurée (étapes, durées, erreurs) disponible à la fin, même en cas d'échec.
"""

from __future__ import annotations

import json
import operator
import time
from pathlib import Path
from typing import Annotated, Any, Callable, Dict, Literal, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from src.agents.data_agent import run_data_agent
from src.agents.training_agent import run_training_agent
from src.comparison.steps import run_quality_step, upload_reports


class PipelineState(TypedDict, total=False):
    """État partagé (contrat n°2, version proposée)."""

    pipeline_run_id: str
    raw_data_path: str
    artifacts_dir: str
    status: Literal["running", "failed", "gate_failed", "awaiting_approval"]
    current_step: str
    errors: Annotated[list[str], operator.add]
    trace: Annotated[list[str], operator.add]
    dataset_sha256: str
    dataset_uri: str
    data_report_uri: str
    data_local_dir: str
    model_run_id: str
    model_name: str
    model_sha256: str
    model_uri: str
    training_result_uri: str
    metrics: Dict[str, float]
    qa_report_uri: str
    gate_decision: Literal["PASS", "FAIL"]
    gate_decision_uri: str


def _timed(name: str, agent: Callable[[Dict[str, Any]], Dict[str, Any]]):
    """Ajoute à la trace le résultat et la durée de l'agent."""

    def node(state: PipelineState) -> Dict[str, Any]:
        start = time.perf_counter()
        update = agent(state)
        outcome = "ÉCHEC" if update.get("status") == "failed" else "OK"
        line = f"{name} : {outcome} ({time.perf_counter() - start:.2f} s)"
        return {**update, "trace": update.get("trace", []) + [line]}

    return node


def qa_agent(state: PipelineState) -> Dict[str, Any]:
    """Nœud QA temporaire (le nœud officiel sera écrit par le membre 3)."""
    try:
        run_id = state["pipeline_run_id"]
        artifacts = Path(state.get("artifacts_dir", "artifacts"))
        _, decision, folder = run_quality_step(
            Path(state["data_local_dir"]),
            artifacts / "models" / state["model_run_id"],
            run_id,
            artifacts / "reports",
        )
        uri = upload_reports(folder, run_id)
        return {
            "current_step": "qa",
            "qa_report_uri": f"{uri}qa_report.json",
            "gate_decision": decision["decision"],
            "gate_decision_uri": f"{uri}gate_decision.json",
        }
    except Exception as exc:  # même contrat que les autres agents
        return {
            "current_step": "qa",
            "status": "failed",
            "errors": [f"Agent QA : {type(exc).__name__}: {exc}"],
        }


def notify_failure(state: PipelineState) -> Dict[str, Any]:
    """Notification d'échec : fichier failure.json en local + ligne de trace."""
    folder = Path(state.get("artifacts_dir", "artifacts")) / "reports" / state["pipeline_run_id"]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "failure.json").write_text(
        json.dumps(
            {"pipeline_run_id": state["pipeline_run_id"],
             "failed_step": state.get("current_step"),
             "errors": state.get("errors", [])},
            indent=2, ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return {"trace": [f"Pipeline arrêté à l'étape « {state.get('current_step')} » : notification écrite"]}


def gate_failed(state: PipelineState) -> Dict[str, Any]:
    return {"status": "gate_failed", "trace": ["Quality Gate FAIL : pas d'approbation, pas de déploiement"]}


def await_approval(state: PipelineState) -> Dict[str, Any]:
    return {"status": "awaiting_approval", "trace": ["Quality Gate PASS : en attente de l'approbation humaine"]}


def route_after_agent(state: PipelineState) -> str:
    return "failed" if state.get("status") == "failed" else "ok"


def route_after_qa(state: PipelineState) -> str:
    if state.get("status") == "failed":
        return "failed"
    return "pass" if state.get("gate_decision") == "PASS" else "fail"


def build_graph(after_data: Optional[Callable[[Path], None]] = None):
    """Construit le graphe. after_data : incident simulé entre Data et Training."""

    def data_step(state: PipelineState) -> Dict[str, Any]:
        update = run_data_agent(state)
        if after_data is not None and update.get("status") != "failed":
            after_data(Path(update["data_local_dir"]))
        return update

    graph = StateGraph(PipelineState)
    graph.add_node("data", _timed("Agent Data", data_step))
    graph.add_node("training", _timed("Agent Training", run_training_agent))
    graph.add_node("qa", _timed("Agent QA + Gate", qa_agent))
    graph.add_node("notify_failure", notify_failure)
    graph.add_node("gate_failed", gate_failed)
    graph.add_node("await_approval", await_approval)

    graph.add_edge(START, "data")
    graph.add_conditional_edges("data", route_after_agent, {"ok": "training", "failed": "notify_failure"})
    graph.add_conditional_edges("training", route_after_agent, {"ok": "qa", "failed": "notify_failure"})
    graph.add_conditional_edges(
        "qa", route_after_qa,
        {"pass": "await_approval", "fail": "gate_failed", "failed": "notify_failure"},
    )
    for end_node in ("notify_failure", "gate_failed", "await_approval"):
        graph.add_edge(end_node, END)
    return graph.compile()


def run_agentic(
    raw_path: str | Path,
    artifacts_dir: str | Path,
    pipeline_run_id: str,
    after_data: Optional[Callable[[Path], None]] = None,
) -> Dict[str, Any]:
    """Exécute le graphe et renvoie l'état final (ne lève pas d'exception pour un échec d'agent)."""
    return build_graph(after_data).invoke({
        "pipeline_run_id": pipeline_run_id,
        "raw_data_path": str(raw_path),
        "artifacts_dir": str(artifacts_dir),
        "status": "running",
    })
