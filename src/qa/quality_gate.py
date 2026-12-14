"""Quality Gate déclaratif : applique les seuils d'un fichier YAML à un rapport QA.

Contrat : le dictionnaire renvoyé correspond à gate_decision.json
du contrat n°1 qa_report (version 1.0, document d'équipe).
"""
import hashlib
import math
import operator as op
from datetime import datetime, timezone
from pathlib import Path

import yaml

OPERATORS = {">=": op.ge, "<=": op.le, ">": op.gt, "<": op.lt, "==": op.eq}
NUMERIC_OPERATORS = {">=", "<=", ">", "<"}
_ABSENT = object()


def validate_config(config) -> None:
    """Vérifie la structure de la configuration, sinon lève ValueError."""
    if not isinstance(config, dict) or not isinstance(config.get("checks"), list) \
            or not config["checks"]:
        raise ValueError("La configuration doit contenir une liste 'checks' non vide")

    noms = set()
    for check in config["checks"]:
        if not isinstance(check, dict):
            raise ValueError(f"Check invalide : {check!r}")
        for cle in ("name", "source", "operator", "threshold"):
            if cle not in check:
                raise ValueError(f"Check incomplet, clé '{cle}' manquante : {check}")
        if check["operator"] not in OPERATORS:
            raise ValueError(f"Opérateur inconnu : {check['operator']!r}")
        if check["operator"] in NUMERIC_OPERATORS and (
                isinstance(check["threshold"], bool)
                or not isinstance(check["threshold"], (int, float))):
            raise ValueError(f"Seuil non numérique pour '{check['name']}'")
        if check["name"] in noms:
            raise ValueError(f"Nom de check en double : {check['name']!r}")
        noms.add(check["name"])


def load_config(path) -> tuple:
    """Lit le YAML et renvoie (configuration, SHA-256 normalisé)."""
    brut = Path(path).read_bytes().replace(b"\r\n", b"\n")
    sha256 = hashlib.sha256(brut).hexdigest()
    config = yaml.safe_load(brut.decode("utf-8"))
    validate_config(config)
    return config, sha256


def _resolve(report: dict, source: str):
    courant = report
    for partie in source.split("."):
        if isinstance(courant, dict) and partie in courant:
            courant = courant[partie]
        else:
            return _ABSENT
    return courant


def _evaluate_check(report: dict, check: dict) -> dict:
    resultat = {
        "name": check["name"],
        "source": check["source"],
        "value": None,
        "operator": check["operator"],
        "threshold": check["threshold"],
        "passed": False,
        "error": None,
    }
    valeur = _resolve(report, check["source"])

    if valeur is _ABSENT:
        resultat["error"] = "valeur absente du rapport QA"
        return resultat

    if check["operator"] in NUMERIC_OPERATORS:
        if isinstance(valeur, bool) or not isinstance(valeur, (int, float)) \
                or not math.isfinite(valeur):
            resultat["error"] = "valeur non numérique ou non finie"
            return resultat

    resultat["value"] = valeur
    resultat["passed"] = bool(OPERATORS[check["operator"]](valeur, check["threshold"]))
    return resultat


def evaluate_gate(report: dict, config: dict, config_sha256: str) -> dict:
    """Applique tous les checks au rapport QA et renvoie la décision."""
    validate_config(config)

    run_id = report.get("run_id")
    modele = report.get("model")
    model_sha256 = modele.get("sha256") if isinstance(modele, dict) else None
    if not run_id or not model_sha256:
        raise ValueError("Le rapport QA doit contenir 'run_id' et 'model.sha256'")

    checks = [_evaluate_check(report, c) for c in config["checks"]]
    decision = "PASS" if all(c["passed"] for c in checks) else "FAIL"

    return {
        "schema_version": "1.0",
        "run_id": run_id,
        "model_sha256": model_sha256,
        "decision": decision,
        "decided_at": datetime.now(timezone.utc).isoformat(timespec="seconds")
                      .replace("+00:00", "Z"),
        "config_sha256": config_sha256,
        "checks": checks,
    }