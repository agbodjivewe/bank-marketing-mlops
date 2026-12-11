import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.agents.qa_agent import new_run_id, run_qa, save_run, sha256_file
from src.qa.fairness import age_to_group
from src.qa.quality_gate import evaluate_gate, load_config

RACINE = Path(__file__).resolve().parents[2]
CONFIG_REEL = RACINE / "config" / "quality_gate.yaml"


def preparer(avec_duration=False, n=1200, seed=0):
    """Données SIMULÉES (pas Bank Marketing) : un signal fort, âge et statut
    marital indépendants du résultat. Sert uniquement à tester le code."""
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=n)
    y = (signal + 0.5 * rng.normal(size=n) > 0.5).astype(int)
    X = pd.DataFrame({"balance": signal, "campaign": rng.normal(size=n)})
    if avec_duration:
        X["duration"] = y * 2.0 + rng.normal(size=n)
    age = rng.integers(18, 90, size=n)
    marital = rng.choice(["married", "single", "divorced"], size=n)

    moitie = n // 2
    model = LogisticRegression().fit(X.iloc[:moitie], y[:moitie])
    sensibles = {
        "age_group": age_to_group(age[moitie:]),
        "marital": marital[moitie:],
    }
    return model, X.iloc[moitie:], y[moitie:], sensibles


def lancer(model, X_test, y_test, sensibles, **kw):
    return run_qa(model, X_test, y_test, sensibles,
                  run_id="run-test-1", model_sha256="m" * 64,
                  test_sha256="t" * 64, **kw)


def test_rapport_complet_et_gate_pass():
    model, X, y, sens = preparer()
    rapport = lancer(model, X, y, sens)
    assert rapport["status"] == "success"
    assert rapport["error"] is None
    assert set(rapport["metrics"]) == {"decision_threshold", "f1", "precision",
                                       "recall", "pr_auc", "roc_auc"}
    assert rapport["leakage_check"]["passed"] is True
    assert rapport["regression"]["baseline_available"] is False
    assert set(rapport["fairness"]["sensitive_features"]) == {"age_group", "marital"}

    config, sha = load_config(CONFIG_REEL)
    decision = evaluate_gate(rapport, config, sha)
    assert decision["decision"] == "PASS", decision["checks"]


def test_rapport_serialisable_en_json():
    model, X, y, sens = preparer()
    rapport = lancer(model, X, y, sens)
    assert json.loads(json.dumps(rapport, allow_nan=False)) == rapport


def test_duration_fait_echouer_le_gate():
    model, X, y, sens = preparer(avec_duration=True)
    rapport = lancer(model, X, y, sens)
    assert rapport["status"] == "success"
    assert rapport["leakage_check"]["passed"] is False
    assert rapport["leakage_check"]["found"] == ["duration"]

    config, sha = load_config(CONFIG_REEL)
    decision = evaluate_gate(rapport, config, sha)
    echecs = [c["name"] for c in decision["checks"] if not c["passed"]]
    assert decision["decision"] == "FAIL"
    assert "no_data_leakage" in echecs


class ModeleCasse:
    classes_ = np.array([0, 1])

    def predict_proba(self, X):
        raise RuntimeError("boom")


def test_erreur_du_modele_donne_un_rapport_error():
    _, X, y, sens = preparer()
    rapport = lancer(ModeleCasse(), X, y, sens)
    assert rapport["status"] == "error"
    assert "boom" in rapport["error"]
    assert rapport["metrics"] is None

    config, sha = load_config(CONFIG_REEL)
    assert evaluate_gate(rapport, config, sha)["decision"] == "FAIL"


def test_regression_detectee_fait_echouer_le_gate():
    model, X, y, sens = preparer()
    baseline = {"f1": 0.99, "precision": 0.99, "recall": 0.99, "pr_auc": 0.99}
    rapport = lancer(model, X, y, sens, baseline=baseline, baseline_run_id="run-0")
    assert rapport["regression"]["baseline_available"] is True
    assert rapport["regression"]["passed"] is False

    config, sha = load_config(CONFIG_REEL)
    assert evaluate_gate(rapport, config, sha)["decision"] == "FAIL"


def test_run_id_obligatoire():
    model, X, y, sens = preparer()
    with pytest.raises(ValueError):
        run_qa(model, X, y, sens, run_id="", model_sha256="m", test_sha256="t")


def test_sauvegarde_un_dossier_par_run(tmp_path):
    model, X, y, sens = preparer()
    rapport = lancer(model, X, y, sens)
    config, sha = load_config(CONFIG_REEL)
    decision = evaluate_gate(rapport, config, sha)

    dossier = save_run(rapport, decision, tmp_path)
    assert dossier == tmp_path / "run-test-1"
    lu = json.loads((dossier / "qa_report.json").read_text(encoding="utf-8"))
    assert lu == rapport
    assert (dossier / "gate_decision.json").exists()


def test_sha256_fichier_connu(tmp_path):
    f = tmp_path / "exemple.bin"
    f.write_bytes(b"abc")
    assert sha256_file(f) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_format_du_run_id():
    assert re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{6}", new_run_id())