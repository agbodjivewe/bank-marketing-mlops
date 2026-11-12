import json

import pytest

from src.qa.regression import compute_regression

BASELINE = {"f1": 0.60, "precision": 0.55, "recall": 0.65, "pr_auc": 0.62}


def test_premier_run_sans_baseline():
    r = compute_regression(BASELINE, baseline=None)
    assert r["passed"] is True
    assert r["baseline_available"] is False
    assert r["deltas"] == {}


def test_amelioration_acceptee():
    courant = {"f1": 0.70, "precision": 0.60, "recall": 0.75, "pr_auc": 0.70}
    r = compute_regression(courant, BASELINE, baseline_run_id="run-1")
    assert r["passed"] is True
    assert r["baseline_available"] is True
    assert r["baseline_run_id"] == "run-1"
    assert r["deltas"]["f1"] == pytest.approx(0.10)


def test_petite_baisse_dans_la_tolerance():
    courant = {"f1": 0.59, "precision": 0.54, "recall": 0.64, "pr_auc": 0.61}
    r = compute_regression(courant, BASELINE)
    assert r["passed"] is True
    assert r["regressed_metrics"] == []


def test_forte_baisse_detectee():
    courant = {"f1": 0.50, "precision": 0.55, "recall": 0.65, "pr_auc": 0.62}
    r = compute_regression(courant, BASELINE)
    assert r["passed"] is False
    assert r["regressed_metrics"] == ["f1"]
    assert r["deltas"]["f1"] == pytest.approx(-0.10)


def test_metrique_manquante_refusee():
    courant = {"f1": 0.60, "precision": 0.55, "recall": 0.65}  # pr_auc absente
    with pytest.raises(ValueError):
        compute_regression(courant, BASELINE)


def test_tolerance_negative_refusee():
    with pytest.raises(ValueError):
        compute_regression(BASELINE, BASELINE, max_drop={"f1": -0.1})


def test_resultat_serialisable_en_json():
    r = compute_regression(BASELINE, BASELINE, baseline_run_id="run-1")
    assert json.loads(json.dumps(r)) == r