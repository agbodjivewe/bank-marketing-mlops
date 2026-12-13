"""Approche AGENTIQUE : le graphe LangGraph officiel (src/orchestration/graph.py), phase 1.

Différences avec l'approche classique :
- un état partagé, typé, que chaque nœud complète ;
- après chaque agent, un routage : un échec mène à notify_failure, sans exception ;
- une trace structurée (étapes, durées, erreurs) disponible à la fin, même en cas d'échec.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Optional

from src.agents.data_agent import run_data_agent
from src.orchestration.graph import build_pipeline_graph


def run_agentic(
    raw_path: str | Path,
    artifacts_dir: str | Path,
    pipeline_run_id: str,
    after_data: Optional[Callable[[Path], None]] = None,
) -> Dict[str, Any]:
    """Exécute la phase 1 du graphe officiel et renvoie l'état final.

    after_data : incident simulé entre Data et Training (même crochet que l'approche classique).
    """
    data_agent = None
    if after_data is not None:
        def data_agent(state: Dict[str, Any]) -> Dict[str, Any]:
            update = run_data_agent(state)
            if update.get("status") != "failed":
                after_data(Path(update["data_local_dir"]))
            return update

    return build_pipeline_graph(data_agent).invoke({
        "pipeline_run_id": pipeline_run_id,
        "raw_data_path": str(raw_path),
        "artifacts_dir": str(artifacts_dir),
        "status": "running",
    })
