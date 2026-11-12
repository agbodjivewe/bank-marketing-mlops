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
    "passed": true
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
  }
}
```

Les valeurs `0.0` ci-dessus sont des **espaces réservés** : aucun résultat réel n'a encore été calculé.

Règle : si l'Agent QA échoue, il écrit `"status": "error"` avec un message dans `error`, puis le pipeline s'arrête et une notification est produite.
Règle : en cas d'erreur, `metrics`, `leakage_check`, `regression` et `fairness` valent `null`. Le Quality Gate échoue alors automatiquement.
Règle : le SHA-256 d'un fichier binaire (modèle, jeu de données) est calculé sur ses octets bruts, sans normalisation.
Règle : au premier run, sans baseline, `regression.passed` vaut `true` et `baseline_available` vaut `false`.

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

## 5. Lien avec l'approbation humaine

L'approbation ne s'applique qu'à un couple (`run_id`, `model_sha256`).
Si le modèle change, l'approbation précédente n'est plus valide.

## 6. Questions ouvertes

- Format exact de l'état partagé LangGraph (membre 2).
- Variables sensibles retenues pour l'analyse d'équité (à décider après l'exploration du dataset).