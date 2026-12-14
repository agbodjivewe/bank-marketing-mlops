"""Lancer le pipeline en ligne de commande (PowerShell, MinIO démarré).

Phase 1 (données → modèle → Quality Gate) :
    python -m src.orchestration.run pipeline

Phase 2 (après l'approbation dans l'interface React) :
    python -m src.orchestration.run release --run-id <pipeline_run_id>

Retour arrière manuel vers le modèle précédemment déployé (Agent Release) :
    python -m src.orchestration.run rollback
"""

from __future__ import annotations

import argparse
import json
import sys

from src.agents.qa_agent import new_run_id
from src.orchestration.graph import build_pipeline_graph, build_release_graph

SHOWN = ("pipeline_run_id", "status", "current_step", "dataset_sha256", "model_run_id",
         "model_sha256", "gate_decision", "approval_status", "release_status", "image_tag")


def _print(state: dict) -> None:
    print("\nTrace :")
    for line in state.get("trace", []):
        print("  -", line)
    for line in state.get("errors", []):
        print("  ! ", line)
    print(json.dumps({k: state.get(k) for k in SHOWN if state.get(k) is not None},
                     indent=2, ensure_ascii=False))


def main() -> int:
    parser = argparse.ArgumentParser(description="Pipeline MLOps multi-agents")
    sub = parser.add_subparsers(dest="phase", required=True)
    p1 = sub.add_parser("pipeline", help="Phase 1 : Data → Training → QA/Gate")
    p1.add_argument("--raw", default="data/raw/bank-full.csv")
    p1.add_argument("--artifacts-dir", default="artifacts")
    p2 = sub.add_parser("release", help="Phase 2 : approbation → release")
    p2.add_argument("--run-id", required=True)
    p2.add_argument("--artifacts-dir", default="artifacts")
    p2.add_argument("--require-release", action="store_true",
                    help="Code de sortie 3 si rien n'est déployé ni autorisé (utilisé par la CI)")
    p3 = sub.add_parser("rollback", help="Rétablit le modèle précédemment déployé")
    p3.add_argument("--artifacts-dir", default="artifacts")
    args = parser.parse_args()

    if args.phase == "pipeline":
        state = build_pipeline_graph().invoke({
            "pipeline_run_id": new_run_id(), "raw_data_path": args.raw,
            "artifacts_dir": args.artifacts_dir, "status": "running",
        })
    elif args.phase == "rollback":
        from src.agents.release_agent import run_rollback

        state = run_rollback({"artifacts_dir": args.artifacts_dir})
    else:
        state = build_release_graph().invoke({
            "pipeline_run_id": args.run_id, "artifacts_dir": args.artifacts_dir,
        })
    _print(state)
    if state.get("status") == "failed":
        return 1
    if getattr(args, "require_release", False) and state.get("status") not in {
            "released", "release_authorized"}:
        print(f"Déploiement refusé : statut « {state.get('status')} ».")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
