import copy
import json

import pytest

from src.qa.approval import (create_approval, load_approval, save_approval,
                             verify_approval)

SHA = "a" * 64


def rapport(status="success"):
    return {"run_id": "run-1", "status": status, "model": {"sha256": SHA}}


def decision(valeur="PASS"):
    return {"run_id": "run-1", "model_sha256": SHA, "decision": valeur,
            "config_sha256": "c" * 64}


def approbation():
    return create_approval(rapport(), decision(), "APPROVED", "Mouhamed")


def test_approbation_valide():
    a = approbation()
    assert a["verdict"] == "APPROVED"
    assert a["run_id"] == "run-1"
    assert a["model_sha256"] == SHA
    assert a["approver"] == "Mouhamed"
    assert a["gate_decision"] == "PASS"


def test_approbation_refusee_si_gate_fail():
    with pytest.raises(ValueError):
        create_approval(rapport(), decision("FAIL"), "APPROVED", "Mouhamed")


def test_approbation_refusee_si_sha_differents():
    d = decision()
    d["model_sha256"] = "b" * 64
    with pytest.raises(ValueError):
        create_approval(rapport(), d, "APPROVED", "Mouhamed")


def test_approbation_refusee_si_run_id_differents():
    d = decision()
    d["run_id"] = "run-2"
    with pytest.raises(ValueError):
        create_approval(rapport(), d, "APPROVED", "Mouhamed")


def test_approbation_refusee_si_rapport_en_erreur():
    with pytest.raises(ValueError):
        create_approval(rapport("error"), decision(), "APPROVED", "Mouhamed")


def test_rejet_possible_meme_si_gate_fail():
    a = create_approval(rapport(), decision("FAIL"), "REJECTED", "Mouhamed", "F1 trop bas")
    assert a["verdict"] == "REJECTED"
    assert a["comment"] == "F1 trop bas"


def test_rejet_exige_un_commentaire():
    with pytest.raises(ValueError):
        create_approval(rapport(), decision(), "REJECTED", "Mouhamed", "   ")


def test_approbateur_obligatoire():
    with pytest.raises(ValueError):
        create_approval(rapport(), decision(), "APPROVED", "  ")


def test_verdict_invalide_refuse():
    with pytest.raises(ValueError):
        create_approval(rapport(), decision(), "MAYBE", "Mouhamed")


def test_verification_ok():
    r = verify_approval(approbation(), "run-1", SHA)
    assert r["valid"] is True


def test_verification_modele_different():
    r = verify_approval(approbation(), "run-1", "b" * 64)
    assert r["valid"] is False
    assert "modèle" in r["reason"]


def test_verification_run_id_different():
    assert verify_approval(approbation(), "run-2", SHA)["valid"] is False


def test_verification_rejet_invalide():
    a = create_approval(rapport(), decision(), "REJECTED", "Mouhamed", "non conforme")
    assert verify_approval(a, "run-1", SHA)["valid"] is False


def test_verification_champs_manquants():
    a = approbation()
    del a["model_sha256"]
    assert verify_approval(a, "run-1", SHA)["valid"] is False
    assert verify_approval(None, "run-1", SHA)["valid"] is False


def test_sauvegarde_et_relecture(tmp_path):
    a = approbation()
    chemin = save_approval(a, tmp_path)
    assert chemin == tmp_path / "run-1" / "approval.json"
    assert load_approval(tmp_path, "run-1") == a


def test_pas_d_ecrasement(tmp_path):
    save_approval(approbation(), tmp_path)
    autre = create_approval(rapport(), decision("FAIL"), "REJECTED", "Autre", "raison")
    with pytest.raises(FileExistsError):
        save_approval(autre, tmp_path)
    assert load_approval(tmp_path, "run-1")["verdict"] == "APPROVED"


def test_relecture_absente_renvoie_none(tmp_path):
    assert load_approval(tmp_path, "run-inconnu") is None


def test_run_id_dangereux_refuse(tmp_path):
    a = copy.deepcopy(approbation())
    a["run_id"] = "..\\..\\evil"
    with pytest.raises(ValueError):
        save_approval(a, tmp_path)
    with pytest.raises(ValueError):
        load_approval(tmp_path, "../evil")


def test_serialisable_en_json():
    a = approbation()
    assert json.loads(json.dumps(a, allow_nan=False)) == a