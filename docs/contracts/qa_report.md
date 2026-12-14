# Contrat n°1 : Rapport QA et décision du Quality Gate

Version du contrat : 1.0 (PROPOSITION du membre 3, à valider par les membres 1 et 2)

## 1. Entrées de l'Agent QA (fournies par les autres membres)

| Entrée | Producteur | Remarque |
|---|---|---|
| Modèle entraîné | Agent Training (membre 1) | Identifié par son SHA-256 |
| Jeu de test | Agent Data (membre 1) | Identifié par son SHA-256 |
| Liste des variables du modèle | Agent Training (membre 1) | Sert au contrôle de fuite |
| Rapport de référence (baseline) | Exécution précédente | Optionnel pour le premier run |

Le format exact de ces entrées sera fixé dans les contrats n°2 (dataset) et n°3 (résultat Training).

## 2. Sortie 1 : qa_report.json (produit par l'Agent QA)

```json
{
  "schema_version": "1.0",
  "run_id": "20261112T103000Z-ab12cd",
  "created_at": "2026-11-12T10:30:00Z",
  "status": "success",
  "error": null,
  "model": {
    "name": "bank_marketing_classifier",
    "sha256": "<empreinte du fichier modèle>"
  },
  "dataset": {
    "test_sha256": "<empreinte du jeu de test>"
  },
  "metrics": {
    "decision_threshold": 0.5,
    "f1": 0.0,
    "precision": 0.0,
    "recall": 0.0,
    "pr_auc": 0.0,
    "roc_auc": 0.0
  },
  "leakage_check": {
    "forbidden_features": ["duration"],
    "found": [],
    "passed": true
  },
    "regression": {
    "baseline_run_id": null,
    "baseline_available": false,
    "tolerances": {"f1": 0.02, "precision": 0.02, "recall": 0.02, "pr_auc": 0.02},
    "deltas": {},
    "regressed_metrics": [],
    "passed": true,
    "baseline_model_sha256": null,
    "baseline_note": "aucun modèle en production : premier déploiement"
  },
    "fairness": {
    "sensitive_features": ["age_group", "marital"],
    "min_group_size": 30,
    "demographic_parity_difference": {"age_group": 0.0, "marital": 0.0},
    "equal_opportunity_difference": {"age_group": 0.0, "marital": 0.0},
    "selection_rate_by_group": {},
    "recall_by_group": {},
    "group_sizes": {},
    "small_groups": {}
  },
  "robustness": {
    "seed": 42,
    "noise_scale": 0.1,
    "unseen_rate": 0.1,
    "perturbations": {
      "numeric_noise": {"f1": 0.0, "pr_auc": 0.0, "drop": {"f1": 0.0, "pr_auc": 0.0}},
      "unseen_categories": {"f1": 0.0, "pr_auc": 0.0, "drop": {"f1": 0.0, "pr_auc": 0.0}}
    },
    "max_pr_auc_drop": 0.0
  }
}
```

Les valeurs `0.0` ci-dessus sont des **espaces réservés** : aucun résultat réel n'a encore été calculé.

Règle : si l'Agent QA échoue, il écrit `"status": "error"` avec un message dans `error`, puis le pipeline s'arrête et une notification est produite.
Règle : en cas d'erreur, `metrics`, `leakage_check`, `regression` et `fairness` valent `null`. Le Quality Gate échoue alors automatiquement.
Règle : le SHA-256 d'un fichier binaire (modèle, jeu de données) est calculé sur ses octets bruts, sans normalisation.
Règle : au premier run, sans baseline, `regression.passed` vaut `true` et `baseline_available` vaut `false`.
Règle (ajout du 14/12, compatible avec la version 1.0) : la baseline est le **modèle en production** (`models/production.json`, écrit par l'Agent Release après un déploiement réussi). L'Agent QA le recharge, revérifie son SHA-256 et l'évalue sur le **même** `test.csv` que le nouveau modèle. Un SHA-256 différent arrête la QA. Un modèle en production incompatible avec les données (autre schéma) donne `baseline_available: false`, expliqué dans `baseline_note`.
Règle (ajout du 14/12) : `robustness` mesure la baisse de F1 et de PR-AUC sur des données perturbées (graine fixe). C'est une mesure, pas une règle du Quality Gate ; en cas d'erreur de la QA, il vaut `null` comme les autres blocs.

## 3. Sortie 2 : gate_decision.json (produit par le Quality Gate)

```json
{
  "schema_version": "1.0",
  "run_id": "20261112T103000Z-ab12cd",
  "model_sha256": "<même empreinte que dans qa_report.json>",
  "decision": "PASS",
  "decided_at": "2026-11-12T10:30:05Z",
  "config_sha256": "<empreinte de config/quality_gate.yaml>",
  "checks": [
    {
      "name": "f1",
      "source": "metrics.f1",
      "value": 0.0,
      "operator": ">=",
      "threshold": 0.0,
      "passed": true,
      "error": null
    }
  ]
}
  

```

Règle : `decision` vaut `PASS` seulement si **tous** les `checks` ont `passed: true`.
Règle : toute valeur absente ou invalide fait échouer son check (`passed: false`) et renseigne `error`.
Règle : `config_sha256` est calculé sur le contenu du YAML après normalisation des fins de ligne (`\r\n` en `\n`).

## 4. Chemins de stockage MinIO (PROPOSITION, à confirmer avec le membre 2)

- `reports/<run_id>/qa_report.json`
- `reports/<run_id>/gate_decision.json`


## 5. Approbation humaine : approval.json

Produit par l'interface de supervision (membre 3), lu par l'Agent Release (membre 2).

```json
{
  "schema_version": "1.0",
  "run_id": "20261112T103000Z-ab12cd",
  "model_sha256": "<même empreinte que dans qa_report.json>",
  "verdict": "APPROVED",
  "approver": "<nom de l'approbateur>",
  "comment": "",
  "decided_at": "2026-11-12T10:35:00Z",
  "gate_decision": "PASS",
  "gate_config_sha256": "<empreinte de config/quality_gate.yaml>"
}
```

Règles :
- Une approbation n'est valable que pour un couple (`run_id`, `model_sha256`). Si le modèle change, elle ne s'applique plus.
- On ne peut approuver que si `gate_decision` vaut `PASS` et que le rapport QA est en succès.
- Un rejet (`REJECTED`) est toujours possible et exige un commentaire.
- Une seule décision par run, non modifiable : pour revenir dessus, il faut un nouveau run.
- Chemin MinIO proposé : `reports/<run_id>/approval.json`.
- Avant tout déploiement, l'Agent Release doit appeler `verify_approval(approval, run_id, model_sha256)` (module `src/qa/approval.py`) avec le `model_sha256` **recalculé** sur le modèle qu'il déploie, et s'arrêter si `valid` vaut `false`.

## 6. Questions ouvertes

- Format exact de l'état partagé LangGraph (membre 2).
- Variables sensibles retenues pour l'analyse d'équité (à décider après l'exploration du dataset).