# bank-marketing-mlops

Pipeline MLOps multi-agents sur le dataset **Bank Marketing (UCI)** : prédire si un client souscrit
un dépôt à terme (`y` = yes/no). Chaque étape est un agent aux droits limités, orchestré par
**LangGraph**. Un modèle n'est déployé sur **Kubernetes** que s'il passe un **Quality Gate**
déclaratif **et** qu'un humain approuve ce modèle précis, identifié par son empreinte SHA-256.

> Résultat principal : notre meilleur modèle (HistGradientBoosting, F1 0,459, PR-AUC 0,463 sur le
> jeu de test) est **refusé par le Quality Gate** pour inéquité selon l'âge (écart de taux de
> sélection 0,635 > 0,30). Aucune correction n'a été retenue (décision D15) : le pipeline fait son
> travail en bloquant ce modèle. Le déploiement est démontré sur des **données simulées**.

## Architecture

```
Phase 1 :  Agent Data ──► Agent Training ──► Agent QA + Quality Gate ──► PASS : attente d'approbation
           (validation,    (4 modèles, CV,     (métriques, fuite,          FAIL : arrêt
            SHA-256,        MLflow)             régression, équité)       échec d'un agent : arrêt + failure.json
            split 80/20)

Approbation humaine :  interface React + API FastAPI  →  approval.json lié au SHA-256 du modèle

Phase 2 :  Contrôle de l'approbation ──► Agent Release ──► docker build → minikube → kubectl apply
           (SHA recalculé)               (Gate PASS, approbation, SHA revérifiés)

Stockage : MinIO (buckets datasets, models, reports) · Suivi : MLflow (./mlruns) · CI : GitHub Actions
```

| Membre | Rôle |
|---|---|
| Membre 1 | Données et ML : Agent Data, Agent Training, MLflow, équité, comparaison, intégration, déploiement (D16) |
| Membre 2 | Infrastructure : MinIO, orchestration LangGraph, Agent Release, API de pilotage |
| Membre 3 | Qualité : Agent QA, Quality Gate, approbation, interface React + API QA |

## Installation (Windows, PowerShell)

Prérequis : Python 3.11, Node.js (testé avec 24), Docker Desktop ; pour le déploiement : minikube et
kubectl (testés : minikube v1.39.0, Kubernetes v1.35.0, kubectl v1.36.1).

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

### Configuration et secrets

```powershell
Copy-Item .env.example .env   # puis remplacer les identifiants MinIO dans .env
```

`.env` est ignoré par Git : **ne jamais le commiter**. Variables principales :

| Variable | Rôle | Défaut |
|---|---|---|
| `MINIO_ROOT_USER`, `MINIO_ROOT_PASSWORD` | Identifiants MinIO | — (dans `.env`) |
| `MINIO_ENDPOINT` | Adresse de MinIO | `localhost:9000` |
| `MINIO_BUCKET_DATASETS` / `_MODELS` / `_REPORTS` | Noms des buckets | `datasets` / `models` / `reports` |
| `QA_REPORTS_DIR` | Dossier des runs lu par l'API QA | `artifacts/reports` |
| `VITE_API_URL` | Adresse de l'API utilisée par le frontend | `http://localhost:8000` |
| `RELEASE_TARGET` | `minikube` pour déployer ; sinon release seulement autorisée | `none` |
| `KUBE_CONTEXT` | Contexte kubectl utilisé par l'Agent Release | `minikube` |

### MinIO et données

```powershell
docker compose up -d                 # conteneur bank-mlops-minio (API :9000, console :9001)
python -m src.storage.init_buckets   # crée datasets, models, reports (sans effet s'ils existent)
```

Placer le fichier UCI `bank-full.csv` (séparateur `;`) dans `data/raw/`. Les données ne sont pas
versionnées dans Git : seul leur SHA-256 est tracé.

## Utilisation

### 1. Valider les données (facultatif)

```powershell
python -m src.data.data_validation --separator ";"
```

### 2. Phase 1 : données → entraînement → QA + Quality Gate

```powershell
python -m src.orchestration.run pipeline
```

Affiche la trace de chaque agent et l'identifiant du run. Les rapports sont écrits dans
`artifacts/reports/<run_id>/` et envoyés dans MinIO. Avec le vrai dataset, le Gate rend **FAIL**.

### 3. Approbation humaine (interface)

```powershell
python -m uvicorn src.api.main:app --port 8000      # terminal 1
cd frontend; npm install; npm run dev                # terminal 2 → http://localhost:5173
```

L'interface affiche chaque run (métriques, règles du Gate, fuite, régression, équité) et permet
**Approuver / Rejeter**. Toutes les règles sont appliquées par l'API : approbation impossible si le Gate
a rendu FAIL (400), décision définitive (409), SHA-256 et résultat du Gate relus par le serveur.

### 4. Phase 2 : contrôle de l'approbation → Agent Release → Kubernetes

```powershell
minikube start
$env:RELEASE_TARGET = "minikube"
python -m src.orchestration.run release --run-id <run_id>
kubectl --context minikube -n bank-mlops get deploy,pods,svc
```

Sans approbation valide : « Aucune approbation pour ce run : déploiement interdit ». Sans
`RELEASE_TARGET`, la release est seulement autorisée (aucun déploiement).

### Démonstration du déploiement sur données simulées

Le vrai modèle étant refusé, le déploiement se démontre avec un jeu **simulé** au format Bank Marketing
(cible indépendante de l'âge et du statut marital), dans le même pipeline et avec les mêmes seuils :

```powershell
python -m src.data.simulated_dataset                                # data/raw/simulated_bank.csv
python -m src.orchestration.run pipeline --raw data/raw/simulated_bank.csv
# approuver ce run (marqué DÉMO) dans l'interface, puis l'étape 4
```

Ces runs sont nommés `SIMULATED_…` et ne doivent jamais être cités comme des résultats.

### Autres commandes

| Commande | Rôle |
|---|---|
| `python -m mlflow ui --backend-store-uri ./mlruns --port 5000` | Interface MLflow |
| `python -m src.comparison.benchmark --repeats 5` | Comparaison orchestration classique / agentique |
| `python -m src.reporting.figures --data-dir artifacts/data/<sha256>` | Figures du rapport |
| `python -m src.dashboard.demo` | Runs de démonstration de l'interface (données simulées) |

## API

**API principale** (`src.api.main:app`, port 8000) :

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/api/health` | État de l'API |
| POST | `/api/pipeline` | Lance la phase 1 (dataset CSV obligatoirement sous `data/raw`) |
| GET | `/api/pipeline/{run_id}` | État sauvegardé d'un run |
| POST | `/api/release/{run_id}` | Lance la phase 2 |
| GET | `/api/runs` | Liste des runs (interface QA) |
| GET | `/api/runs/{run_id}` | Détail d'un run |
| POST | `/api/runs/{run_id}/approval` | Décision humaine (`verdict`, `approver`, `comment`) |

**Service de prédiction** (`src.serving.app`, déployé dans Kubernetes, port 8080) : `GET /health`,
`POST /predict` (15 colonnes client, sans `duration`). Il refuse de démarrer si le SHA-256 du modèle
diffère de l'empreinte approuvée (`MODEL_SHA256`).

## Tests et intégration continue

```powershell
python -m pytest -q          # 169 tests ; MinIO, Docker et kubectl sont simulés
cd frontend; npm test
```

GitHub Actions (`.github/workflows/ci.yml`, permissions en lecture seule) lance à chaque PR : tests
Python, `pip check`, lint + tests + compilation du frontend. Aucun push direct sur `main` : tout passe
par des Pull Requests.

## Structure

```
src/agents/         Agents Data, Training, QA, Release
src/orchestration/  Graphes LangGraph (phases 1 et 2), état partagé, ligne de commande
src/data/           Validation, préparation, versionnement SHA-256, données simulées
src/models/         Pipelines scikit-learn, entraînement
src/qa/             Métriques, fuite, régression, équité, Quality Gate, approbation
src/api/            API FastAPI (QA + pilotage du pipeline)
src/serving/        Service de prédiction déployé
src/release/        Déploiement Docker + Kubernetes
src/storage/        Client MinIO, création des buckets
src/comparison/     Pipeline classique vs agentique
frontend/           Interface React (Vite, TypeScript)
config/             Seuils du Quality Gate (quality_gate.yaml)
docker/, k8s/       Image du service et manifestes Kubernetes
docs/               Rapport, compte rendu des étapes, contrat d'état, script de démonstration
```

## Documentation

- [Rapport](docs/rapport/rapport.md)
- [Compte rendu des étapes et décisions](docs/compte_rendu_etapes.md)
- [Contrat d'état LangGraph](docs/contracts/pipeline_state.md)
- [Script de démonstration](docs/demo.md)

## Limites connues

- L'approbateur saisit son nom à la main : pas d'authentification.
- Une décision humaine est définitive pour un run : pour revenir dessus, il faut un nouveau run.
- Les agents partagent le même compte MinIO.
- Déploiement local uniquement (minikube, sans registre d'images ni HTTPS).
- Le modèle réel ne respecte pas la règle d'équité selon l'âge : il n'est pas déployé (D15).
