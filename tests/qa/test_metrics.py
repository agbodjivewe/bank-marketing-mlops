import pytest

from src.qa.metrics import compute_metrics

# Exemple de 8 clients, calculable à la main.
Y_TRUE = [1, 1, 0, 0, 0, 0, 1, 0]
Y_PROBA = [0.9, 0.8, 0.7, 0.2, 0.1, 0.3, 0.4, 0.6]
# Avec le seuil 0.5, les prédictions sont [1, 1, 1, 0, 0, 0, 0, 1], donc :
# TP = 2, FP = 2, FN = 1, TN = 3.


def test_metrics_calculees_a_la_main():
    m = compute_metrics(Y_TRUE, Y_PROBA, threshold=0.5)
    assert m["precision"] == pytest.approx(2 / 4)       # TP / (TP + FP)
    assert m["recall"] == pytest.approx(2 / 3)          # TP / (TP + FN)
    assert m["f1"] == pytest.approx(4 / 7)              # 2TP / (2TP + FP + FN)
    assert m["roc_auc"] == pytest.approx(13 / 15)       # 13 paires bien classées sur 15
    assert m["pr_auc"] == pytest.approx((1 + 1 + 3 / 5) / 3)


def test_le_seuil_est_enregistre():
    assert compute_metrics(Y_TRUE, Y_PROBA, threshold=0.3)["decision_threshold"] == 0.3


def test_longueurs_differentes_refusees():
    with pytest.raises(ValueError):
        compute_metrics([1, 0, 1], [0.9, 0.1])


def test_une_seule_classe_refusee():
    with pytest.raises(ValueError):
        compute_metrics([0, 0, 0], [0.1, 0.2, 0.3])


def test_probabilites_hors_intervalle_refusees():
    with pytest.raises(ValueError):
        compute_metrics([1, 0], [1.5, 0.2])