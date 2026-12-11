import json

import pytest

from src.qa.fairness import age_to_group, compute_fairness

# 8 clients, deux groupes A et B de 4 clients, calculables à la main.
Y_TRUE = [1, 1, 0, 0, 1, 1, 0, 0]
Y_PROBA = [0.9, 0.8, 0.7, 0.6, 0.9, 0.2, 0.1, 0.3]
GROUPES = ["A", "A", "A", "A", "B", "B", "B", "B"]
# Au seuil 0.5, prédictions : A = [1,1,1,1] et B = [1,0,0,0].
# Groupe A : taux de sélection 4/4 = 1.00 ; recall 2/2 = 1.00
# Groupe B : taux de sélection 1/4 = 0.25 ; recall 1/2 = 0.50


def test_ecarts_calcules_a_la_main():
    r = compute_fairness(Y_TRUE, Y_PROBA, {"groupe": GROUPES})
    assert r["demographic_parity_difference"]["groupe"] == pytest.approx(0.75)
    assert r["equal_opportunity_difference"]["groupe"] == pytest.approx(0.50)


def test_valeurs_par_groupe():
    r = compute_fairness(Y_TRUE, Y_PROBA, {"groupe": GROUPES})
    assert r["selection_rate_by_group"]["groupe"] == {"A": pytest.approx(1.0), "B": pytest.approx(0.25)}
    assert r["recall_by_group"]["groupe"] == {"A": pytest.approx(1.0), "B": pytest.approx(0.5)}
    assert r["group_sizes"]["groupe"] == {"A": 4, "B": 4}


def test_petits_groupes_signales():
    assert compute_fairness(Y_TRUE, Y_PROBA, {"groupe": GROUPES})["small_groups"]["groupe"] == ["A", "B"]
    r = compute_fairness(Y_TRUE, Y_PROBA, {"groupe": GROUPES}, min_group_size=4)
    assert r["small_groups"]["groupe"] == []


def test_tranches_d_age():
    ages = [17, 29, 30, 44, 45, 59, 60, 95]
    attendu = ["<30", "<30", "30-44", "30-44", "45-59", "45-59", "60+", "60+"]
    assert list(age_to_group(ages)) == attendu


def test_longueur_incoherente_refusee():
    with pytest.raises(ValueError):
        compute_fairness(Y_TRUE, Y_PROBA, {"groupe": ["A", "B"]})


def test_aucune_variable_sensible_refusee():
    with pytest.raises(ValueError):
        compute_fairness(Y_TRUE, Y_PROBA, {})


def test_resultat_serialisable_en_json():
    r = compute_fairness(Y_TRUE, Y_PROBA, {"groupe": GROUPES})
    assert json.loads(json.dumps(r)) == r