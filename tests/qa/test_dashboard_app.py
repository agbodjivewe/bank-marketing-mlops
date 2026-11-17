import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.dashboard.demo import generate_demo_runs

APP = str(Path(__file__).resolve().parents[2] / "src" / "dashboard" / "app.py")


def lancer(tmp_path, monkeypatch):
    monkeypatch.setenv("QA_REPORTS_DIR", str(tmp_path))
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    return at


def test_demarrage_sans_run(tmp_path, monkeypatch):
    at = lancer(tmp_path, monkeypatch)
    assert not at.exception
    assert any("src.dashboard.demo" in i.value for i in at.info)


def test_affichage_des_runs_de_demo(tmp_path, monkeypatch):
    generate_demo_runs(tmp_path)
    at = lancer(tmp_path, monkeypatch)
    assert not at.exception
    assert at.sidebar.selectbox[0].value == "demo-qa-en-erreur"
    assert any("DÉMONSTRATION" in w.value for w in at.warning)


def test_approbation_depuis_l_interface(tmp_path, monkeypatch):
    generate_demo_runs(tmp_path)
    at = lancer(tmp_path, monkeypatch)
    at.sidebar.selectbox[0].select("demo-bon-modele").run()
    assert not at.exception

    at.text_input[0].input("Mouhamed")
    bouton = next(b for b in at.button if b.label == "Approuver")
    bouton.click().run()
    assert not at.exception

    fichier = tmp_path / "demo-bon-modele" / "approval.json"
    assert fichier.exists()
    approbation = json.loads(fichier.read_text(encoding="utf-8"))
    assert approbation["verdict"] == "APPROVED"
    assert approbation["approver"] == "Mouhamed"