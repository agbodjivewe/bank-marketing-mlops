"""Figures du rapport, recalculées à partir des données (aucune valeur recopiée à la main).

Usage (PowerShell, après l'Agent Data) :
    python -m src.reporting.figures --data-dir artifacts/data/<sha256>

Produit dans docs/rapport/figures/ :
- fig1_comparaison_modeles.png : PR-AUC et F1 des 4 modèles (validation croisée, train)
- fig2_equite_age.png          : part de clients sélectionnés par tranche d'âge (test)
- fig3_courbe_pr.png           : courbe précision-rappel du modèle retenu (test)

Palette : les trois premiers emplacements de la palette catégorielle de référence,
validés (daltonisme, contraste) ; les marques claires portent des étiquettes directes.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")  # pas de fenêtre : on écrit des fichiers
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from sklearn.metrics import precision_recall_curve, precision_score, recall_score

from src.data.data_preparation import DEFAULT_RANDOM_STATE
from src.models.model_pipeline import build_candidates, compare_models, split_features_target
from src.qa.fairness import AGE_LABELS, age_to_group

OUT_DIR = Path("docs/rapport/figures")

# Seuils par tranche d'âge retenus à l'étape A-4.4 (choisis sur le train, hors-pli).
AGE_THRESHOLDS: Dict[str, float] = {"<30": 0.65, "30-44": 0.60, "45-59": 0.575, "60+": 0.825}

# Palette de référence (mode clair) et encres
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK_2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"

MODEL_LABELS = {
    "baseline": "Référence\n(classe majoritaire)",
    "logistic_regression": "Régression\nlogistique",
    "random_forest": "Forêt\naléatoire",
    "hist_gradient_boosting": "HistGradient-\nBoosting",
}


def fr(value: float, decimals: int = 3) -> str:
    """Nombre au format français (virgule décimale)."""
    return f"{value:.{decimals}f}".replace(".", ",")


FR_AXIS = FuncFormatter(lambda v, _: fr(v, 1))


def _style() -> None:
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"],
        "font.size": 10,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "legend.frameon": False,
        "legend.labelcolor": INK_2,
        "figure.facecolor": SURFACE,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    })


def _bar_labels(ax, bars, fmt) -> None:
    """Valeur au bout de chaque barre, en encre de texte (jamais la couleur de la série)."""
    for bar in bars:
        h = bar.get_height()
        ax.annotate(fmt(h), (bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8.5, color=INK)


def figure_models(train: pd.DataFrame, out: Path) -> pd.DataFrame:
    """Fig. 1 : PR-AUC et F1 moyens en validation croisée (5 plis, train uniquement)."""
    cv = compare_models(train, random_state=DEFAULT_RANDOM_STATE)
    order = list(MODEL_LABELS)
    x = np.arange(len(order))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    b1 = ax.bar(x - width / 2, cv.loc["pr_auc", order], width, color=BLUE,
                edgecolor=SURFACE, linewidth=1.5, label="PR-AUC")
    b2 = ax.bar(x + width / 2, cv.loc["f1", order], width, color=ORANGE,
                edgecolor=SURFACE, linewidth=1.5, label="F1")
    _bar_labels(ax, b1, fr)
    _bar_labels(ax, b2, fr)
    prevalence = (train["y"] == "yes").mean()
    ax.axhline(prevalence, color=INK_2, linewidth=1, linestyle=(0, (4, 3)),
               label=f"PR-AUC d'un tirage au hasard ({fr(prevalence)} = part de « yes »)")
    ax.yaxis.set_major_formatter(FR_AXIS)
    ax.set_xticks(x, [MODEL_LABELS[m] for m in order])
    ax.set_ylim(0, 0.6)
    ax.set_ylabel("Score moyen (validation croisée, 5 plis)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    ax.set_title("Fig. 1 — Comparaison des modèles sur le jeu d'entraînement")
    fig.savefig(out)
    plt.close(fig)
    return cv


def _fit_and_predict(train: pd.DataFrame, test: pd.DataFrame):
    X_train, y_train = split_features_target(train)
    X_test, y_test = split_features_target(test)
    model = build_candidates(DEFAULT_RANDOM_STATE)["hist_gradient_boosting"].fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    groups = age_to_group(X_test["age"].to_numpy())
    thresholds = np.array([AGE_THRESHOLDS[g] for g in groups])
    return y_test.to_numpy(), proba, groups, thresholds


def figure_fairness(y, proba, groups, thresholds, out: Path) -> pd.DataFrame:
    """Fig. 2 : part de clients sélectionnés par tranche d'âge, avant et après correction."""
    frame = pd.DataFrame({
        "groupe": groups,
        "taux réel": y,
        "seuil unique 0,5": (proba >= 0.5).astype(int),
        "seuils par âge": (proba >= thresholds).astype(int),
    })
    rates = frame.groupby("groupe").mean().loc[AGE_LABELS] * 100

    x = np.arange(len(AGE_LABELS))
    width = 0.27
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    series = [("seuil unique 0,5", ORANGE, "Sélectionnés : seuil unique 0,5 (avant)"),
              ("seuils par âge", BLUE, "Sélectionnés : seuils par tranche d'âge (après)"),
              ("taux réel", AQUA, "Taux réel de souscription")]
    for i, (col, color, label) in enumerate(series):
        bars = ax.bar(x + (i - 1) * width, rates[col], width, color=color,
                      edgecolor=SURFACE, linewidth=1.5, label=label)
        _bar_labels(ax, bars, lambda v: f"{v:.0f} %")
    gap_before = rates["seuil unique 0,5"].max() - rates["seuil unique 0,5"].min()
    gap_after = rates["seuils par âge"].max() - rates["seuils par âge"].min()
    ax.set_xticks(x, [f"{g} ans" for g in AGE_LABELS])
    ax.set_xlabel("Tranche d'âge (jeu de test)")
    ax.set_ylabel("Part des clients (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    ax.set_title("Fig. 2 — Qui le modèle conseille-t-il d'appeler ?")
    ax.text(0.99, 0.97,
            f"Écart max de sélection : {fr(gap_before / 100)} → {fr(gap_after / 100)}\n"
            "(règle du Quality Gate : ≤ 0,30)",
            transform=ax.transAxes, ha="right", va="top", fontsize=9, color=INK)
    fig.savefig(out)
    plt.close(fig)
    return rates


def figure_pr_curve(y, proba, thresholds, out: Path) -> Dict[str, float]:
    """Fig. 3 : courbe précision-rappel et deux points de fonctionnement."""
    precision, recall, _ = precision_recall_curve(y, proba)
    pred_single = (proba >= 0.5).astype(int)
    pred_age = (proba >= thresholds).astype(int)
    points = {
        "single_precision": precision_score(y, pred_single), "single_recall": recall_score(y, pred_single),
        "age_precision": precision_score(y, pred_age), "age_recall": recall_score(y, pred_age),
    }
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.plot(recall, precision, color=BLUE, linewidth=2, label="HistGradientBoosting")
    ax.axhline(y.mean(), color=INK_2, linewidth=1, linestyle=(0, (4, 3)))
    ax.annotate(f"Tirage au hasard (précision = {fr(y.mean())})", (0.0, y.mean()),
                xytext=(4, 4), textcoords="offset points", ha="left", fontsize=8.5, color=INK_2)
    for key, color, label, offset in [
        ("single", ORANGE, "Seuil unique 0,5", (10, 8)),
        ("age", AQUA, "Seuils par tranche d'âge", (10, 8)),
    ]:
        r, p = points[f"{key}_recall"], points[f"{key}_precision"]
        ax.scatter([r], [p], s=70, color=color, edgecolor=SURFACE, linewidth=2, zorder=3)
        ax.annotate(f"{label}\nrappel {fr(r)} · précision {fr(p)}", (r, p), xytext=offset,
                    textcoords="offset points", fontsize=8.5, color=INK)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.xaxis.set_major_formatter(FR_AXIS)
    ax.yaxis.set_major_formatter(FR_AXIS)
    ax.set_xlabel("Rappel (part des souscripteurs trouvés)")
    ax.set_ylabel("Précision (part des appels utiles)")
    ax.set_title("Fig. 3 — Courbe précision-rappel (jeu de test)")
    fig.savefig(out)
    plt.close(fig)
    return points


def main() -> None:
    parser = argparse.ArgumentParser(description="Génère les figures du rapport.")
    parser.add_argument("--data-dir", required=True, help="Dossier contenant train.csv et test.csv")
    args = parser.parse_args()

    _style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")

    cv = figure_models(train, OUT_DIR / "fig1_comparaison_modeles.png")
    print("Fig. 1 (validation croisée) :\n", cv.loc[["pr_auc", "f1"]].round(4).to_string())
    y, proba, groups, thresholds = _fit_and_predict(train, test)
    rates = figure_fairness(y, proba, groups, thresholds, OUT_DIR / "fig2_equite_age.png")
    print("Fig. 2 (%, test) :\n", rates.round(1).to_string())
    points = figure_pr_curve(y, proba, thresholds, OUT_DIR / "fig3_courbe_pr.png")
    print("Fig. 3 :", {k: round(v, 4) for k, v in points.items()})
    print(f"Figures écrites dans {OUT_DIR}")


if __name__ == "__main__":
    main()
