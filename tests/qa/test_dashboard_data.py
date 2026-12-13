from pathlib import Path

import pytest

from src.agents.qa_agent import write_json
from src.dashboard.data import is_demo, list_runs, load_run
from src.dashboard.demo import generate_demo_runs
from src.qa.approval import create_approval, save_approval

SHA = "a" * 64


def ecrire_run(base, run_id="run-1", sha=SHA, status="success", gate="PASS"):
    rapport = {
        "run_id": run_id,
        "status": status,
        "created_at": "2026-11-12T10:00:00Z",
        "model": {"name": "modele-test", "sha256": sha},
        "metrics": {"f1": 0.5, "pr_auc": 0.6} if status == "success" else None,
    }
    decision = {"run_id": run_id, "model_sha256": sha, "decision": gate,
                "config_sha256": "c" * 64}
    write_json(rapport, Path(base) / run_id / "qa_report.json")
    write_json(decision, Path(base) / run_id / "gate_decision.json")
    return rapport, decision


def test_dossier_absent_donne_liste_vide(tmp_path):
    assert list_runs(tmp_path / "inexistant") == []


def test_run_en_attente(tmp_path):
    ecrire_run(tmp_path)
    run = load_run(tmp_path, "run-1")
    assert run["state"] == "EN_ATTENTE"
    assert run["problems"] == []


def test_run_gate_fail(tmp_path):
    ecrire_run(tmp_path, gate="FAIL")
    assert load_run(tmp_path, "run-1")["state"] == "GATE_FAIL"


def test_run_qa_en_erreur(tmp_path):
    ecrire_run(tmp_path, status="error", gate="FAIL")
    assert load_run(tmp_path, "run-1")["state"] == "QA_EN_ERREUR"


def test_run_approuve(tmp_path):
    rapport, decision = ecrire_run(tmp_path)
    save_approval(create_approval(rapport, decision, "APPROVED", "Mouhamed"), tmp_path)
    assert load_run(tmp_path, "run-1")["state"] == "APPROUVE"


def test_run_rejete(tmp_path):
    rapport, decision = ecrire_run(tmp_path, gate="FAIL")
    save_approval(create_approval(rapport, decision, "REJECTED", "Mouhamed", "non conforme"),
                  tmp_path)
    assert load_run(tmp_path, "run-1")["state"] == "REJETE"


def test_approbation_pour_un_autre_modele(tmp_path):
    rapport, decision = ecrire_run(tmp_path)
    approbation = create_approval(rapport, decision, "APPROVED", "Mouhamed")
    approbation["model_sha256"] = "b" * 64
    save_approval(approbation, tmp_path)
    run = load_run(tmp_path, "run-1")
    assert run["state"] == "APPROBATION_INVALIDE"
    assert run["problems"]


def test_run_incomplet(tmp_path):
    write_json({"run_id": "run-1"}, tmp_path / "run-1" / "qa_report.json")
    assert load_run(tmp_path, "run-1")["state"] == "INCOMPLET"


def test_run_incoherent(tmp_path):
    ecrire_run(tmp_path)
    write_json({"run_id": "run-1", "model_sha256": "b" * 64, "decision": "PASS"},
               tmp_path / "run-1" / "gate_decision.json")
    assert load_run(tmp_path, "run-1")["state"] == "INCOHERENT"


def test_json_corrompu_donne_incomplet(tmp_path):
    ecrire_run(tmp_path)
    (tmp_path / "run-1" / "qa_report.json").write_text("{pas du json", encoding="utf-8")
    assert load_run(tmp_path, "run-1")["state"] == "INCOMPLET"


def test_approbation_illisible(tmp_path):
    ecrire_run(tmp_path)
    (tmp_path / "run-1" / "approval.json").write_text("{pas du json", encoding="utf-8")
    assert load_run(tmp_path, "run-1")["state"] == "APPROBATION_INVALIDE"


def test_liste_triee_et_resume(tmp_path):
    ecrire_run(tmp_path, "run-a")
    ecrire_run(tmp_path, "run-b", gate="FAIL")
    runs = list_runs(tmp_path)
    assert [r["run_id"] for r in runs] == ["run-b", "run-a"]
    assert runs[0]["state"] == "GATE_FAIL"
    assert runs[1]["state"] == "EN_ATTENTE"
    assert runs[1]["f1"] == 0.5
    assert runs[1]["model_name"] == "modele-test"


def test_dossiers_dangereux_ignores(tmp_path):
    ecrire_run(tmp_path)
    (tmp_path / "dossier avec espace").mkdir()
    (tmp_path / "a.b").mkdir()
    (tmp_path / "fichier.txt").write_text("x", encoding="utf-8")
    assert [r["run_id"] for r in list_runs(tmp_path)] == ["run-1"]
    with pytest.raises(ValueError):
        load_run(tmp_path, "../x")


def test_is_demo():
    assert is_demo("demo-x") is True
    assert is_demo("run-1", {"model": {"name": "SIMULATED_x"}}) is True
    assert is_demo("run-1", {"model": {"name": "vrai-modele"}}) is False


def test_demo_genere_quatre_runs_aux_bons_etats(tmp_path):
    crees = generate_demo_runs(tmp_path)
    assert set(crees) == {"demo-bon-modele", "demo-fuite-duration",
                          "demo-qa-en-erreur", "demo-en-attente"}
    runs = list_runs(tmp_path)
    assert {r["run_id"]: r["state"] for r in runs} == {
        "demo-bon-modele": "EN_ATTENTE",
        "demo-fuite-duration": "GATE_FAIL",
        "demo-qa-en-erreur": "QA_EN_ERREUR",
        "demo-en-attente": "EN_ATTENTE",
    }
    assert all(r["demo"] for r in runs)


def test_demo_ne_modifie_pas_les_runs_existants(tmp_path):
    generate_demo_runs(tmp_path)
    fichier = tmp_path / "demo-bon-modele" / "qa_report.json"
    avant = fichier.read_bytes()
    assert generate_demo_runs(tmp_path) == []
    assert fichier.read_bytes() == avant