import copy
import json
from pathlib import Path

import pytest

from src.qa.quality_gate import evaluate_gate, load_config, validate_config

RACINE = Path(__file__).resolve().parents[2]
CONFIG_REEL = RACINE / "config" / "quality_gate.yaml"

CONFIG = {
    "version": 1,
    "checks": [
        {"name": "f1", "source": "metrics.f1", "operator": ">=", "threshold": 0.5},
        {"name": "no_data_leakage", "source": "leakage_check.passed",
         "operator": "==", "threshold": True},
    ],
}


def rapport_ok():
    return {
        "run_id": "run-1",
        "status": "success",
        "model": {"sha256": "abc123"},
        "metrics": {"f1": 0.6, "precision": 0.5, "recall": 0.6, "pr_auc": 0.6},
        "leakage_check": {"passed": True},
        "regression": {"passed": True},
        "fairness": {"demographic_parity_difference": {"age_group": 0.1, "marital": 0.1}},
    }


def test_pass_si_tous_les_checks_passent():
    d = evaluate_gate(rapport_ok(), CONFIG, "hash-config")
    assert d["decision"] == "PASS"
    assert d["run_id"] == "run-1"
    assert d["model_sha256"] == "abc123"
    assert d["config_sha256"] == "hash-config"


def test_fail_si_une_metrique_est_sous_le_seuil():
    r = rapport_ok()
    r["metrics"]["f1"] = 0.3
    d = evaluate_gate(r, CONFIG, "h")
    assert d["decision"] == "FAIL"
    assert [c["passed"] for c in d["checks"]] == [False, True]


def test_fail_si_fuite_de_donnees():
    r = rapport_ok()
    r["leakage_check"]["passed"] = False
    assert evaluate_gate(r, CONFIG, "h")["decision"] == "FAIL"


def test_valeur_absente_fait_echouer_le_check():
    r = rapport_ok()
    del r["metrics"]["f1"]
    d = evaluate_gate(r, CONFIG, "h")
    assert d["decision"] == "FAIL"
    assert d["checks"][0]["value"] is None
    assert d["checks"][0]["error"] is not None


def test_booleen_refuse_comme_nombre():
    r = rapport_ok()
    r["metrics"]["f1"] = True
    d = evaluate_gate(r, CONFIG, "h")
    assert d["decision"] == "FAIL"
    assert d["checks"][0]["error"] is not None


def test_nan_refuse():
    r = rapport_ok()
    r["metrics"]["f1"] = float("nan")
    d = evaluate_gate(r, CONFIG, "h")
    assert d["decision"] == "FAIL"
    assert d["checks"][0]["value"] is None


def test_operateur_invalide_refuse():
    config = copy.deepcopy(CONFIG)
    config["checks"][0]["operator"] = "!="
    with pytest.raises(ValueError):
        validate_config(config)


def test_noms_de_checks_en_double_refuses():
    config = copy.deepcopy(CONFIG)
    config["checks"][1]["name"] = "f1"
    with pytest.raises(ValueError):
        validate_config(config)


def test_liste_de_checks_vide_refusee():
    with pytest.raises(ValueError):
        validate_config({"version": 1, "checks": []})


def test_rapport_sans_run_id_refuse():
    r = rapport_ok()
    del r["run_id"]
    with pytest.raises(ValueError):
        evaluate_gate(r, CONFIG, "h")


def test_decision_serialisable_en_json():
    d = evaluate_gate(rapport_ok(), CONFIG, "h")
    assert json.loads(json.dumps(d)) == d


def test_config_reelle_valide_et_bon_rapport_passe():
    config, sha = load_config(CONFIG_REEL)
    assert len(sha) == 64
    assert evaluate_gate(rapport_ok(), config, sha)["decision"] == "PASS"


def test_hash_identique_avec_fins_de_ligne_windows(tmp_path):
    contenu = ("version: 1\nchecks:\n  - name: f1\n    source: metrics.f1\n"
               "    operator: \">=\"\n    threshold: 0.5\n")
    a, b = tmp_path / "a.yaml", tmp_path / "b.yaml"
    a.write_bytes(contenu.encode("utf-8"))
    b.write_bytes(contenu.replace("\n", "\r\n").encode("utf-8"))
    assert load_config(a)[1] == load_config(b)[1]