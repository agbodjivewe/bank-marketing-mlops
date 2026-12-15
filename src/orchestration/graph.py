"""Graphes LangGraph du pipeline (contrat n°2 pipeline_state, document d'équipe).

L'approbation humaine peut prendre des heures : le pipeline est donc coupé en deux phases.

Phase 1 : START → data → training → qa ─PASS→ await_approval → FIN
                                         ├FAIL→ gate_failed → FIN
           (tout agent en échec)  ───────┴─────→ notify_failure → FIN

Entre les deux : l'humain approuve ou rejette dans l'interface React
(écrit reports/<pipeline_run_id>/approval.json).

Phase 2 : START → check_approval ─approuvé→ release ─OK→ FIN
                                 ├sinon──→ FIN (rejeté, en attente ou invalide)
           (contrôle ou Release en échec) ──────────→ notify_failure → FIN
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from src.agents.data_agent import run_data_agent
from src.agents.training_agent import run_training_agent
from src.orchestration import nodes
from src.orchestration.state import PipelineState


def build_pipeline_graph(data_agent=None):
    """Phase 1 : de la donnée brute à la décision du Quality Gate.

    data_agent : remplace l'Agent Data (sert uniquement aux tests et à la mesure
    des incidents) ; par défaut, run_data_agent.
    """
    graph = StateGraph(PipelineState)
    graph.add_node("data", nodes.timed("Agent Data", data_agent or run_data_agent, "data"))
    graph.add_node("training", nodes.timed("Agent Training", run_training_agent, "training"))
    graph.add_node("qa", nodes.timed("Agent QA + Quality Gate", nodes.run_qa_node, "qa"))
    graph.add_node("notify_failure", nodes.notify_failure)
    graph.add_node("gate_failed", nodes.gate_failed)
    graph.add_node("await_approval", nodes.await_approval)

    graph.add_edge(START, "data")
    graph.add_conditional_edges("data", nodes.route_after_agent,
                                {"ok": "training", "failed": "notify_failure"})
    graph.add_conditional_edges("training", nodes.route_after_agent,
                                {"ok": "qa", "failed": "notify_failure"})
    graph.add_conditional_edges("qa", nodes.route_after_qa,
                                {"pass": "await_approval", "fail": "gate_failed",
                                 "failed": "notify_failure"})
    for end_node in ("notify_failure", "gate_failed", "await_approval"):
        graph.add_edge(end_node, END)
    return graph.compile()


def build_release_graph():
    """Phase 2 : contrôle de l'approbation, puis release."""
    graph = StateGraph(PipelineState)
    graph.add_node("check_approval", nodes.check_approval)
    graph.add_node("release", nodes.timed("Agent Release", nodes.release, "release"))
    graph.add_node("notify_failure", nodes.notify_release_failure)
    graph.add_edge(START, "check_approval")
    graph.add_conditional_edges("check_approval", nodes.route_after_approval,
                                {"approved": "release", "stop": END,
                                 "failed": "notify_failure"})
    graph.add_conditional_edges("release", nodes.route_after_agent,
                                {"ok": END, "failed": "notify_failure"})
    graph.add_edge("notify_failure", END)
    return graph.compile()


# Nom conservé pour compatibilité avec le premier graphe du membre 2.
build_graph = build_pipeline_graph
