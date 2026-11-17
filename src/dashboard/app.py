"""Interface Streamlit de supervision et d'approbation humaine (membre 3).

Lancement : python -m streamlit run src/dashboard/app.py
L'interface n'a aucune logique métier : les états viennent de data.py,
les règles d'approbation de src/qa/approval.py.
"""
import sys
from pathlib import Path

# Streamlit ajoute au chemin Python le dossier du script, pas la racine du dépôt.
RACINE = Path(__file__).resolve().parents[2]
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.dashboard.data import list_runs, load_run, reports_dir  # noqa: E402
from src.qa.approval import create_approval, save_approval, verify_approval  # noqa: E402

ETATS = {
    "EN_ATTENTE": ("info", "En attente de décision humaine"),
    "GATE_FAIL": ("error", "Refusé par le Quality Gate : seul un rejet est possible"),
    "QA_EN_ERREUR": ("error", "L'Agent QA a échoué : le pipeline doit être relancé"),
    "APPROUVE": ("success", "Approuvé pour ce modèle précis"),
    "REJETE": ("warning", "Rejeté par un humain"),
    "APPROBATION_INVALIDE": ("error", "Approbation invalide ou illisible"),
    "INCOMPLET": ("error", "Run incomplet : fichiers manquants ou illisibles"),
    "INCOHERENT": ("error", "Run incohérent : le rapport et la décision ne correspondent pas"),
}

METRIQUES = [("f1", "F1"), ("precision", "Precision"), ("recall", "Recall"),
             ("pr_auc", "PR-AUC"), ("roc_auc", "ROC-AUC")]


def _nombre(valeur) -> str:
    if isinstance(valeur, (int, float)) and not isinstance(valeur, bool):
        return f"{valeur:.3f}"
    return "n/a"


def _texte(valeur) -> str:
    return "" if valeur is None else str(valeur)


def afficher_metriques(rapport: dict) -> None:
    m = rapport.get("metrics")
    if not m:
        st.warning("Aucune métrique disponible (le rapport QA est en erreur).")
        return
    for colonne, (cle, nom) in zip(st.columns(len(METRIQUES)), METRIQUES):
        colonne.metric(nom, _nombre(m.get(cle)))
    st.caption(f"Seuil de décision utilisé : {m.get('decision_threshold')}")


def afficher_checks(decision: dict) -> None:
    lignes = [{
        "Vérification": c.get("name"),
        "Source": c.get("source"),
        "Valeur": _texte(c.get("value")),
        "Règle": f"{c.get('operator')} {c.get('threshold')}",
        "Résultat": "OK" if c.get("passed") else "ÉCHEC",
        "Erreur": _texte(c.get("error")),
    } for c in decision.get("checks", [])]
    st.dataframe(pd.DataFrame(lignes), hide_index=True)


def afficher_fuite(fuite) -> None:
    if not fuite:
        st.info("Pas de contrôle de fuite (rapport en erreur).")
    elif fuite.get("passed"):
        st.success("Aucune variable interdite trouvée (interdites : "
                   + ", ".join(fuite.get("forbidden_features", [])) + ").")
    else:
        st.error("Variables interdites utilisées par le modèle : "
                 + ", ".join(fuite.get("found", [])))


def afficher_regression(reg) -> None:
    if not reg:
        st.info("Pas de test de régression (rapport en erreur).")
    elif not reg.get("baseline_available"):
        st.info("Premier run : aucune baseline, donc aucune vraie comparaison "
                "(le test passe par défaut).")
    else:
        st.dataframe(pd.DataFrame([{"Métrique": k, "Écart vs baseline": v}
                                   for k, v in (reg.get("deltas") or {}).items()]),
                     hide_index=True)
        if reg.get("regressed_metrics"):
            st.error("Métriques en régression : " + ", ".join(reg["regressed_metrics"]))
        else:
            st.success("Aucune régression au-delà des tolérances.")


def afficher_equite(equite) -> None:
    if not equite:
        st.info("Pas d'analyse d'équité (rapport en erreur).")
        return
    dp = equite.get("demographic_parity_difference") or {}
    eo = equite.get("equal_opportunity_difference") or {}
    petits = equite.get("small_groups") or {}
    st.dataframe(pd.DataFrame([{
        "Variable": nom,
        "Écart de taux de sélection": dp.get(nom),
        "Écart de recall": eo.get(nom),
        "Groupes trop petits": ", ".join(petits.get(nom, [])),
    } for nom in equite.get("sensitive_features", [])]), hide_index=True)
    with st.expander("Détail par groupe"):
        st.json({k: equite.get(k) for k in
                 ("selection_rate_by_group", "recall_by_group", "group_sizes")})


def section_approbation(run: dict, base: Path) -> None:
    etat, rapport, decision = run["state"], run["report"], run["decision"]

    if run["approval"]:
        st.subheader("Décision enregistrée")
        st.json(run["approval"])
        if etat == "APPROUVE":
            sha = rapport["model"]["sha256"]
            verification = verify_approval(run["approval"], run["run_id"], sha)
            st.caption(f"Contrôle de l'Agent Release : {verification['reason']}")

    if etat not in ("EN_ATTENTE", "GATE_FAIL"):
        if not run["approval"]:
            st.info("Aucune décision humaine n'est possible dans cet état.")
        return

    st.subheader("Décision humaine")
    st.write("Votre décision est liée au modèle d'empreinte :")
    st.code(rapport["model"]["sha256"])
    if etat == "GATE_FAIL":
        st.caption("Le Quality Gate n'a pas rendu PASS : l'approbation est désactivée.")

    with st.form(f"decision-{run['run_id']}"):
        approbateur = st.text_input("Votre nom (approbateur)")
        commentaire = st.text_area("Commentaire (obligatoire pour un rejet)")
        colonne_a, colonne_b = st.columns(2)
        approuver = colonne_a.form_submit_button(
            "Approuver", type="primary", disabled=(etat != "EN_ATTENTE"))
        rejeter = colonne_b.form_submit_button("Rejeter")

    if approuver or rejeter:
        verdict = "APPROVED" if approuver else "REJECTED"
        try:
            approbation = create_approval(rapport, decision, verdict,
                                          approbateur, commentaire)
            save_approval(approbation, base)
        except (ValueError, FileExistsError) as exc:
            st.error(str(exc))
        else:
            st.session_state["flash"] = (
                f"Décision {verdict} enregistrée pour le run {run['run_id']}.")
            st.rerun()


st.set_page_config(page_title="Supervision MLOps - QA", layout="wide")
st.title("Supervision du pipeline MLOps : qualité et approbation")

if "flash" in st.session_state:
    st.success(st.session_state.pop("flash"))

base = reports_dir()
runs = list_runs(base)

with st.sidebar:
    st.header("Runs")
    st.caption(f"Dossier : {base}")
    st.button("Actualiser")

if not runs:
    st.info("Aucun run trouvé. Pour générer des runs de démonstration (données "
            "simulées) : python -m src.dashboard.demo")
    st.stop()

etat_par_run = {r["run_id"]: r["state"] for r in runs}
choix = st.sidebar.selectbox(
    "Run à examiner", list(etat_par_run),
    format_func=lambda rid: f"{rid}  [{etat_par_run[rid]}]")

st.subheader("Tous les runs")
st.dataframe(pd.DataFrame([{
    "Run": r["run_id"],
    "État": r["state"],
    "Gate": r["gate"] or "",
    "Modèle": r["model_name"] or "",
    "F1": r["f1"],
    "PR-AUC": r["pr_auc"],
    "Démo": "oui" if r["demo"] else "",
} for r in runs]), hide_index=True)

run = load_run(base, choix)
st.divider()
st.header(f"Run {run['run_id']}")

if run["demo"]:
    st.warning("RUN DE DÉMONSTRATION : données simulées, aucun résultat réel sur "
               "Bank Marketing. Ne jamais citer ces chiffres comme résultats.")

niveau, message = ETATS[run["state"]]
getattr(st, niveau)(f"État : {message}")
for probleme in run["problems"]:
    st.error(probleme)

rapport, decision = run["report"], run["decision"]
if rapport and decision:
    st.caption(f"Modèle : {(rapport.get('model') or {}).get('name')} | "
               f"créé le {rapport.get('created_at')}")
    st.code((rapport.get("model") or {}).get("sha256", ""), language=None)
    afficher_metriques(rapport)

    onglet_gate, onglet_qa, onglet_decision = st.tabs(
        ["Décision du gate", "Rapport QA", "Approbation"])
    with onglet_gate:
        st.write(f"Décision : **{decision.get('decision')}** "
                 f"(prise le {decision.get('decided_at')})")
        afficher_checks(decision)
        st.caption(f"Empreinte des seuils utilisés : {decision.get('config_sha256')}")
    with onglet_qa:
        st.subheader("Fuite de données")
        afficher_fuite(rapport.get("leakage_check"))
        st.subheader("Régression")
        afficher_regression(rapport.get("regression"))
        st.subheader("Équité")
        afficher_equite(rapport.get("fairness"))
        if rapport.get("error"):
            st.error(f"Erreur de l'Agent QA : {rapport['error']}")
    with onglet_decision:
        section_approbation(run, base)
else:
    st.info("Le détail n'est pas affichable : il manque le rapport QA ou la décision du gate.")