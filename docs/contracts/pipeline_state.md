# Contrat n°2 : état partagé du pipeline LangGraph

**Statut : PROPOSÉ (v0.1, 12/12/2026), par le membre 1 pour le membre 2. À discuter, rien n'est imposé.**

Ce document fixe les noms des champs que les agents s'échangent dans LangGraph, et la façon dont le
graphe s'arrête en cas d'échec. Il complète `docs/contracts/qa_report.md` (contrat n°1, membre 3).

---

## 1. Ce qui ne colle pas aujourd'hui

Dans `main`, le graphe (`src/orchestration/`) enchaîne Gate → Approbation → Release, mais il
n'appelle encore aucun agent réel. Pour brancher les agents Data, Training et QA, trois points bloquent.

| # | Constat | Conséquence | Vérifié |
|---|---|---|---|
| 1 | Les agents Data et Training renvoient `dataset_sha256` et `model_sha256` ; le membre 3 utilise `model_sha256` et `test_sha256`. `state.py` attend `dataset_hash`, `model_hash` et `approval_model_hash` | Les valeurs ne seraient jamais lues : la vérification du hash avant le déploiement comparerait des champs vides | Lecture du code |
| 2 | `errors` et `trace` n'ont pas de réducteur | Chaque nœud **remplace** la liste : seule la dernière erreur reste | Essai LangGraph 1.3.2 : `['Agent Training : erreur']`, l'erreur de l'Agent Data a disparu |
| 3 | Les nœuds renvoient `trace + [...]` | Si on ajoute un réducteur, les lignes sont **dupliquées** | Essai : `['start', 'start', 'A', 'B']` |

---

## 2. Les 5 règles proposées

1. **Un nœud renvoie seulement les champs qu'il modifie.** Il ne recopie jamais l'état entier.
2. **`errors` et `trace` ont un réducteur d'ajout** (`Annotated[list[str], operator.add]`). Un nœud renvoie
   **uniquement ses nouvelles lignes** : `{"trace": ["Agent Data : OK"]}` et non `trace + [...]`.
3. **Un agent ne lève jamais d'exception.** En cas d'échec, il renvoie `status="failed"` et un message dans
   `errors`. Après chaque agent, le graphe teste `status` : si `failed`, il va au nœud `notify_failure`,
   puis il s'arrête. C'est l'exigence du sujet : « un agent qui échoue arrête le pipeline et notifie ».
4. **Les empreintes s'appellent `*_sha256`**, comme dans les fichiers JSON des membres 1 et 3.
5. **L'Agent Release ne fait pas confiance à l'état seul.** Il relit `gate_decision.json` et
   `approval.json` dans MinIO, **recalcule** le SHA-256 du fichier modèle qu'il déploie, puis appelle
   `verify_approval(approval, pipeline_run_id, model_sha256)` du membre 3 (voir `qa_report.md`, section 5).

---

## 3. Deux identifiants différents

| Champ | Qui le crée | Format | Sert à |
|---|---|---|---|
| `pipeline_run_id` | Le lanceur du graphe, au début | `new_run_id()` de `src/agents/qa_agent.py`, ex. `20261212T100000Z-ab12cd` | Une exécution du pipeline : `run_id` du rapport QA, de la décision du Gate et de l'approbation ; dossier `reports/<pipeline_run_id>/` |
| `model_run_id` | Agent Training | Identifiant MLflow, ex. `9f22c7cc0e864c8aa8ac1683af48476d` | Retrouver le modèle dans MLflow ; dossier `models/<model_run_id>/` |

---

## 4. Les champs, qui les écrit, qui les lit

| Champ | Type | Écrit par | Lu par |
|---|---|---|---|
| `pipeline_run_id` | str | Lanceur | QA, Gate, Approbation, Release |
| `raw_data_path` | str (facultatif, défaut `data/raw/bank-full.csv`) | Lanceur | Data |
| `artifacts_dir` | str (facultatif, défaut `artifacts`) | Lanceur | Data, Training |
| `status` | `running` / `failed` / `gate_failed` / `awaiting_approval` / `rejected` / `released` | Tous les nœuds | Routage, interface |
| `current_step` | str | Chaque agent | `notify_failure`, interface |
| `errors` | list[str], réducteur d'ajout | Agent en échec | `notify_failure`, interface |
| `trace` | list[str], réducteur d'ajout | Tous les nœuds | Interface, rapport |
| `dataset_sha256` | str | Data | Training (vérification), QA |
| `dataset_uri` | str, `s3://datasets/processed/<sha>/` | Data | QA, interface |
| `data_report_uri` | str | Data | Interface |
| `data_local_dir` | str | Data | Training, QA |
| `model_run_id` | str | Training | QA, Release |
| `model_name` | str | Training | Interface |
| `model_sha256` | str | Training | QA, Approbation, Release |
| `model_uri` | str, `s3://models/<model_run_id>/model.joblib` | Training | QA, Release |
| `training_result_uri` | str | Training | Interface |
| `metrics` | dict (scores sur le test) | Training | Interface |
| `qa_report_uri` | str, `s3://reports/<pipeline_run_id>/qa_report.json` | QA | Interface, Release |
| `gate_decision` | `PASS` / `FAIL` | QA (appelle `evaluate_gate`) | Routage |
| `gate_decision_uri` | str, `s3://reports/<pipeline_run_id>/gate_decision.json` | QA | Release |
| `approval_uri` | str, `s3://reports/<pipeline_run_id>/approval.json` | API d'approbation (membre 3) | Release |
| `release_status` | `NOT_STARTED` / `RELEASED` / `FAILED` | Release | Interface |
| `image_tag` | str (ex. `bank-model:<model_sha256[:12]>`) | Release | Interface, rapport |

Les champs `quality_gate`, `human_approval`, `dataset_hash`, `model_hash` et `approval_model_hash`
de l'actuel `state.py` seraient remplacés par ceux-ci.

---

## 5. `state.py` proposé

```python
import operator
from typing import Annotated, Literal, TypedDict


class PipelineState(TypedDict, total=False):
    """État partagé entre les agents. Voir docs/contracts/pipeline_state.md."""

    # Exécution
    pipeline_run_id: str
    raw_data_path: str
    artifacts_dir: str
    status: Literal["running", "failed", "gate_failed",
                    "awaiting_approval", "rejected", "released"]
    current_step: str
    errors: Annotated[list[str], operator.add]   # chaque nœud renvoie SES nouvelles lignes
    trace: Annotated[list[str], operator.add]

    # Agent Data (membre 1)
    dataset_sha256: str
    dataset_uri: str
    data_report_uri: str
    data_local_dir: str

    # Agent Training (membre 1)
    model_run_id: str
    model_name: str
    model_sha256: str
    model_uri: str
    training_result_uri: str
    metrics: dict[str, float]

    # Agent QA + Quality Gate (membre 3)
    qa_report_uri: str
    gate_decision: Literal["PASS", "FAIL"]
    gate_decision_uri: str

    # Approbation humaine (membre 3) et Release (membre 2)
    approval_uri: str
    release_status: Literal["NOT_STARTED", "RELEASED", "FAILED"]
    image_tag: str
```

---

## 6. Déroulement du graphe

```
START → data ──ok──→ training ──ok──→ qa ──PASS──→ await_approval → END   (status = awaiting_approval)
          │               │            ├──FAIL──→ gate_failed → END       (status = gate_failed)
          └──failed──┬────┘            │
                     └─────────────────┴──failed──→ notify_failure → END  (status = failed)
```

Fonction de routage, la même après chaque agent :

```python
def route_after_agent(state: PipelineState) -> str:
    return "failed" if state.get("status") == "failed" else "ok"
```

### L'approbation humaine : deux phases (proposition)

Un humain peut mettre des heures à décider : le graphe ne doit pas attendre en mémoire.

- **Phase 1 (graphe ci-dessus)** : Data → Training → QA/Gate. Il s'arrête sur `awaiting_approval`.
- **Entre les deux** : l'interface React appelle l'API, qui écrit `reports/<pipeline_run_id>/approval.json`
  avec `create_approval` / `save_approval` (membre 3).
- **Phase 2 (Release)** : lancée par l'API après un APPROVED, avec `pipeline_run_id`. L'Agent Release relit
  tout dans MinIO (règle 5) et ne déploie que si `verify_approval` répond `valid: True`.

Une autre solution consisterait à mettre le graphe en pause avec `interrupt()` et un checkpointer
LangGraph. Elle est plus élégante, mais il faut alors stocker l'état du graphe : c'est au membre 2
de choisir.

---

## 7. Ce qui a été testé (PC A, 12/12/2026, LangGraph 1.3.2)

| Essai | Résultat |
|---|---|
| Prototype du graphe de la section 6 avec de faux agents, 3 scénarios | Normal → `awaiting_approval` · échec Training → `failed`, l'arrêt a lieu juste après, la trace conserve `data OK` · Gate FAIL → arrêt, sans approbation |
| **Vrais** agents Data et Training dans un `StateGraph` avec ce `PipelineState`, vrai MinIO | 15,7 s, 7 fichiers envoyés, `model_sha256` `90a32749…e93a` présent dans l'état final |
| Même graphe, fichier de données absent | Arrêt à l'étape `data` : `status=failed`, une erreur claire dans `errors`, Training jamais lancé |

Le code des prototypes n'est pas dans le dépôt : le graphe reste le travail du membre 2.

---

## 8. Qui fait quoi si la proposition est acceptée

| Membre | Travail |
|---|---|
| 2 | Adopter `state.py` (section 5) ; nœuds qui renvoient seulement leurs nouvelles lignes de `trace` ; `notify_failure` ; branchement des agents ; Release en phase 2 |
| 1 | Ajouter une ligne `trace` dans les retours des agents Data et Training ; aider à brancher le graphe ; tests du graphe avec pytest |
| 3 | Nœud `run_qa_agent(state)` : télécharger modèle et `test.csv`, appeler `run_qa` puis `evaluate_gate`, envoyer `qa_report.json` et `gate_decision.json` dans `reports/<pipeline_run_id>/`, renvoyer `qa_report_uri`, `gate_decision`, `gate_decision_uri` |

## 9. Questions ouvertes

1. Approbation : deux phases ou `interrupt()` ?
2. Notification d'échec : un message dans `trace` et un fichier `reports/<pipeline_run_id>/failure.json`
   suffisent-ils, ou faut-il un vrai canal (e-mail, webhook) ?
3. Le test du graphe (`src/orchestration/test_graph.py`) peut-il aller dans `tests/` pour être lancé par
   pytest et par GitHub Actions ?
