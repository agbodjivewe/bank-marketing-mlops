"""Jeu de données SIMULÉ au format de bank-full.csv, pour démontrer le déploiement.

Notre vrai modèle est refusé par le Quality Gate (décision D15) : il n'est donc jamais
déployé. Pour montrer que le chemin « approbation → Release → Kubernetes » fonctionne,
on fait passer dans le MÊME pipeline, avec les MÊMES seuils, un jeu de données simulé dont
la cible ne dépend ni de l'âge ni de la situation maritale.

Ces données ne disent RIEN de la vraie campagne Bank Marketing : tout résultat obtenu
dessus doit être présenté comme « données simulées ».

Usage : python -m src.data.simulated_dataset   → data/raw/simulated_bank.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

OUTPUT = Path("data/raw/simulated_bank.csv")

JOBS = ["admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired",
        "self-employed", "services", "student", "technician", "unemployed", "unknown"]
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def simulate(n: int = 8000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pick = lambda values, p=None: rng.choice(values, size=n, p=p)  # noqa: E731

    df = pd.DataFrame({
        "age": rng.integers(18, 90, size=n),
        "job": pick(JOBS),
        "marital": pick(["married", "single", "divorced"], [0.6, 0.28, 0.12]),
        "education": pick(["primary", "secondary", "tertiary", "unknown"], [0.15, 0.5, 0.3, 0.05]),
        "default": pick(["no", "yes"], [0.98, 0.02]),
        "balance": rng.normal(1300, 2500, size=n).round().astype(int),
        "housing": pick(["yes", "no"]),
        "loan": pick(["no", "yes"], [0.85, 0.15]),
        "contact": pick(["cellular", "telephone", "unknown"], [0.65, 0.07, 0.28]),
        "day": rng.integers(1, 32, size=n),
        "month": pick(MONTHS),
        "duration": rng.integers(10, 1500, size=n),
        "campaign": rng.integers(1, 8, size=n),
        "previous": rng.integers(0, 4, size=n),
        "poutcome": pick(["unknown", "failure", "other", "success"], [0.75, 0.12, 0.05, 0.08]),
    })
    df["pdays"] = np.where(df["previous"] > 0, rng.integers(1, 400, size=n), -1)

    # La souscription dépend de variables « métier », jamais de l'âge ni du statut marital.
    logit = (-2.4
             + 2.2 * (df["poutcome"] == "success")
             + 0.9 * (df["contact"] == "cellular")
             - 0.8 * (df["housing"] == "yes")
             + 0.00025 * df["balance"].clip(-2000, 8000)
             - 0.25 * (df["campaign"] - 1)
             + 0.8 * df["month"].isin(["mar", "sep", "oct", "dec"]))
    df["y"] = np.where(rng.random(n) < 1 / (1 + np.exp(-logit)), "yes", "no")

    columns = ["age", "job", "marital", "education", "default", "balance", "housing", "loan",
               "contact", "day", "month", "duration", "campaign", "pdays", "previous",
               "poutcome", "y"]
    return df[columns]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--rows", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    df = simulate(args.rows, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, sep=";", index=False)
    print(f"Données SIMULÉES écrites dans {args.output} : {len(df)} lignes, "
          f"taux de « yes » = {(df['y'] == 'yes').mean():.1%}")


if __name__ == "__main__":
    main()
