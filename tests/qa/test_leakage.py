import numpy as np
import pytest

from src.qa.leakage import check_leakage


def test_aucune_fuite():
    r = check_leakage(["age", "job", "balance", "campaign"])
    assert r["passed"] is True
    assert r["found"] == []
    assert r["forbidden_features"] == ["duration"]


def test_duration_detectee():
    r = check_leakage(["age", "duration", "campaign"])
    assert r["passed"] is False
    assert r["found"] == ["duration"]


def test_insensible_a_la_casse():
    assert check_leakage(["Age", "Duration"])["passed"] is False


def test_prefixe_columntransformer_detecte():
    r = check_leakage(["num__age", "num__duration", "cat__job_admin."])
    assert r["passed"] is False
    assert r["found"] == ["num__duration"]


def test_noms_numpy_acceptes_et_pas_de_faux_positif():
    noms = np.array(["num__age", "num__pdays", "cat__poutcome_success"])
    assert check_leakage(noms)["passed"] is True


def test_liste_vide_refusee():
    with pytest.raises(ValueError):
        check_leakage([])