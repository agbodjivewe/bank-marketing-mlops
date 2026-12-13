"""Génération de runs de DÉMONSTRATION à partir de données SIMULÉES.

Ces runs ne contiennent AUCUN résultat réel sur Bank Marketing : ils servent
uniquement à tester et à présenter l'interface de supervision.
Les runs déjà présents ne sont jamais modifiés.
Usage : python -m src.dashboard.demo
"""
import hashlib
import io
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.agents.qa_agent import run_qa, save_run
from src.dashboard.data import RACINE, reports_dir
from src.qa.fairness import age_to_group
from src.qa.quality_gate import evaluate_gate, load_config

CONFIG = RACINE / "config" / "quality_gate.yaml"
MODEL_NAME = "SIMULATED_demo_model"

SCENARIOS = {
    "demo-bon-modele": {"avec_duration": False, "casse": False},
    "demo-fuite-duration": {"avec_duration": True, "casse": False},
    "demo-qa-en-erreur": {"avec_duration": False, "casse": True},
    "demo-en-attente": {"avec_duration": False, "casse": False, "seed": 1},
}


class ModeleCasse:
    """Modèle volontairement défaillant, pour simuler une erreur de l'Agent QA."""
    classes_ = np.array([0, 1])

    def predict_proba(self, X):
        raise RuntimeError("modèle défaillant (simulation)")


def _donnees(avec_duration: bool, n: int = 1200, seed: int = 0):
    """Données SIMULÉES : un signal fort, âge et statut marital indépendants du résultat."""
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


def _sha_modele(model) -> str:
    tampon = io.BytesIO()
    joblib.dump(model, tampon)
    return hashlib.sha256(tampon.getvalue()).hexdigest()


def _sha_donnees(X, y) -> str:
    return hashlib.sha256(X.assign(y=y).to_csv(index=False).encode("utf-8")).hexdigest()


def generate_demo_runs(base_dir=None) -> list:
    """Crée les runs de démonstration absents ; renvoie la liste des run_id créés."""
    base = Path(base_dir) if base_dir else reports_dir()
    config, config_sha = load_config(CONFIG)
    crees = []
    for run_id, options in SCENARIOS.items():
        if (base / run_id).exists():
            continue
        model, X, y, sensibles = _donnees(options["avec_duration"], seed=options.get("seed", 0))
        if options["casse"]:
            sha_modele = hashlib.sha256(b"demo-modele-casse").hexdigest()
            model = ModeleCasse()
        else:
            sha_modele = _sha_modele(model)
        rapport = run_qa(model, X, y, sensibles, run_id=run_id,
                         model_sha256=sha_modele, test_sha256=_sha_donnees(X, y),
                         model_name=MODEL_NAME)
        decision = evaluate_gate(rapport, config, config_sha)
        save_run(rapport, decision, base)
        crees.append(run_id)
    return crees


if __name__ == "__main__":
    dossier = reports_dir()
    crees = generate_demo_runs(dossier)
    print(f"Dossier des runs : {dossier}")
    print("Runs de démonstration créés :", ", ".join(crees) if crees else "aucun (déjà présents)")