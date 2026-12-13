"""Mesure comparée des deux approches sur le vrai dataset.

Usage (PowerShell, MinIO démarré) :
    python -m src.comparison.benchmark --repeats 5

Chaque exécution a son propre dossier de travail, pour qu'un incident simulé
ne contamine pas l'exécution suivante. Les résultats sont écrits dans
artifacts/comparison/<horodatage>/ (results.json et summary.md).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from src.agents.qa_agent import new_run_id
from src.comparison.agentic_pipeline import run_agentic
from src.comparison.classic_pipeline import run_classic

DEFAULT_RAW = "data/raw/bank-full.csv"
UNREACHABLE_MINIO = "127.0.0.1:9"  # port fermé : simule un MinIO en panne


def _tamper_train(data_dir: Path) -> None:
    """Incident : quelqu'un modifie train.csv entre la préparation et l'entraînement."""
    with open(data_dir / "train.csv", "a", encoding="utf-8", newline="\n") as f:
        f.write("ligne ajoutée après la préparation\n")


SCENARIOS: Dict[str, Dict[str, Any]] = {
    "nominal": {"label": "Exécution normale"},
    "fichier_absent": {"label": "Fichier de données absent", "raw": "data/raw/absent.csv"},
    "donnees_modifiees": {"label": "train.csv modifié entre Data et Training", "after_data": _tamper_train},
    "minio_indisponible": {"label": "MinIO injoignable", "minio_endpoint": UNREACHABLE_MINIO},
}


@contextlib.contextmanager
def _env(name: str, value: Optional[str]):
    """Change une variable d'environnement le temps d'une exécution."""
    old = os.environ.get(name)
    if value is not None:
        os.environ[name] = value
    try:
        yield
    finally:
        if value is not None:
            if old is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = old


def _count_files(folder: Path) -> int:
    return sum(1 for p in folder.rglob("*") if p.is_file()) if folder.exists() else 0


def run_once(approach: str, scenario: str, work_dir: Path, raw_default: str) -> Dict[str, Any]:
    """Une exécution d'une approche dans un scénario ; renvoie ce qu'on a pu observer."""
    spec = SCENARIOS[scenario]
    run_id = new_run_id()
    raw = spec.get("raw", raw_default)
    after_data: Optional[Callable[[Path], None]] = spec.get("after_data")
    record: Dict[str, Any] = {"approach": approach, "scenario": scenario, "pipeline_run_id": run_id}

    logs = io.StringIO()
    start = time.perf_counter()
    with _env("MINIO_ENDPOINT", spec.get("minio_endpoint")), contextlib.redirect_stdout(logs):
        if approach == "classique":
            try:
                out = run_classic(raw, work_dir, run_id, after_data=after_data)
                record.update(outcome=f"terminé, Gate {out['gate_decision']}", crashed=False)
            except Exception as exc:  # le script classique s'arrête sur une exception
                record.update(outcome="exception non gérée", crashed=True,
                              error=f"{type(exc).__name__}: {exc}")
        else:
            state = run_agentic(raw, work_dir, run_id, after_data=after_data)
            record.update(
                outcome=f"status={state.get('status')}", crashed=False,
                stopped_at=state.get("current_step"),
                errors=state.get("errors", []), trace=state.get("trace", []),
                gate_decision=state.get("gate_decision"),
            )
    record["duration_s"] = round(time.perf_counter() - start, 2)
    printed = [line for line in logs.getvalue().splitlines() if line.strip()]
    record["last_printed_line"] = printed[-1] if printed else None
    record["local_files_left"] = _count_files(work_dir)
    record["failure_notification"] = (work_dir / "reports" / run_id / "failure.json").is_file()
    return record


def _code_lines(path: Path) -> int:
    """Lignes de code hors lignes vides, commentaires et docstrings simples."""
    count, in_doc = 0, False
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith(('"""', "'''")):
            if not (len(s) > 3 and s.endswith(('"""', "'''"))):
                in_doc = not in_doc
            continue
        if in_doc or not s or s.startswith("#"):
            continue
        count += 1
    return count


def summarize(results: list, out_dir: Path) -> str:
    """Construit le tableau Markdown des résultats."""
    lines = ["# Comparaison classique vs agentique", "",
             f"Mesures du {datetime.now().strftime('%d/%m/%Y %H:%M')} (PC A).", "",
             "## Temps d'exécution, scénario nominal", "",
             "| Approche | Exécutions | Médiane (s) | Min (s) | Max (s) |", "|---|---|---|---|---|"]
    for approach in ("classique", "agentique"):
        times = [r["duration_s"] for r in results if r["approach"] == approach and r["scenario"] == "nominal"]
        if times:
            lines.append(f"| {approach} | {len(times)} | {statistics.median(times):.2f} | "
                         f"{min(times):.2f} | {max(times):.2f} |")
    lines += ["", "## Comportement face aux incidents", "",
              "| Scénario | Approche | Durée (s) | Résultat | Où ça s'arrête | Message disponible | Notification |",
              "|---|---|---|---|---|---|---|"]
    for r in results:
        if r["scenario"] == "nominal":
            continue
        where = r.get("stopped_at") or f"dernier print : « {r['last_printed_line']} »"
        msg = r.get("error") or "; ".join(r.get("errors", [])) or "—"
        lines.append(f"| {SCENARIOS[r['scenario']]['label']} | {r['approach']} | {r['duration_s']} | "
                     f"{r['outcome']} | {where} | {msg[:160]} | {'oui' if r['failure_notification'] else 'non'} |")
    src = Path(__file__).parent
    orch = src.parent / "orchestration"
    graph_lines = sum(_code_lines(orch / f) for f in ("graph.py", "state.py", "nodes.py"))
    lines += ["", "## Taille du code d'orchestration", "",
              "| Approche | Fichiers | Lignes de code |", "|---|---|---|",
              f"| classique | classic_pipeline.py | {_code_lines(src / 'classic_pipeline.py')} |",
              f"| agentique (graphe officiel) | orchestration/graph.py + state.py + nodes.py "
              f"(phases 1 et 2 : inclut approbation et release, absents du script classique) | {graph_lines} |"]
    text = "\n".join(lines) + "\n"
    (out_dir / "summary.md").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare l'approche classique et l'approche agentique.")
    parser.add_argument("--repeats", type=int, default=5, help="Exécutions nominales par approche")
    parser.add_argument("--raw", default=DEFAULT_RAW)
    parser.add_argument("--scenarios", nargs="*", default=list(SCENARIOS))
    args = parser.parse_args()

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path("artifacts") / "comparison" / stamp
    out_dir.mkdir(parents=True)
    os.environ["MLFLOW_TRACKING_URI"] = (out_dir / "mlruns").resolve().as_uri()

    results = []
    for scenario in args.scenarios:
        repeats = args.repeats if scenario == "nominal" else 1
        for i in range(repeats):
            for approach in ("classique", "agentique"):  # alternance : même conditions
                work = out_dir / "runs" / f"{scenario}-{approach}-{i}"
                record = run_once(approach, scenario, work, args.raw)
                results.append(record)
                print(f"{scenario:20s} {approach:10s} {record['duration_s']:7.2f} s  {record['outcome']}")

    (out_dir / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n" + summarize(results, out_dir))
    print(f"Résultats : {out_dir}")


if __name__ == "__main__":
    main()
