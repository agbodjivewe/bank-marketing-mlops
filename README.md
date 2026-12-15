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
Dépôt :   nouveau CSV dans MinIO (datasets/incoming/) · déclenchement : GitHub Actions ou CLI/API

Phase 1 :  Agent Data ──► Agent Training ──► Agent QA + Quality Gate ──► PASS : attente d'approbation
           (validation,    (4 modèles, CV,     (métriques, fuite,          FAIL : arrêt
            SHA-256,        MLflow, commit,     équité, robustesse,       échec d'un agent : arrêt + failure.json
            split 80/20)    auteur)             vs modèle en production)

Approbation humaine :  interface React + API FastAPI  →  approval.json lié au SHA-256 du modèle

Phase 2 :  Contrôle de l'approbation ──► Agent Release ──► build → push registre → déploiement progressif
           (SHA recalculé)               (Gate PASS, approbation,    (2 répliques, rollback automatique)
                                          SHA revérifiés)            → models/production.json

Stockage : MinIO (buckets datasets, models, reports) · Suivi : MLflow (./mlruns) · CI/CD : GitHub Actions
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
python -m src.orchestration.run pipeline                                   # data/raw/bank-full.csv
# ou : déposer un nouveau jeu de données dans MinIO, puis lancer le pipeline depuis MinIO
python -m src.data.deposit data/raw/bank.csv
python -m src.orchestration.run pipeline --raw s3://datasets/incoming/bank.csv
```

L'Agent QA compare le nouveau modèle au **modèle en production** (`models/production.json`) sur le
même jeu de test (règle `no_regression`) et mesure sa **robustesse** (données bruitées, catégories
inconnues). Affiche la trace de chaque agent et l'identifiant du run. Les rapports sont écrits dans
`artifacts/reports/<run_id>/` et envoyés dans MinIO. Avec le vrai dataset, le Gate rend **FAIL**.

### 3. Approbation humaine (interface)

```powershell
python -m uvicorn src.api.main:app --port 8000      # terminal 1
cd frontend; npm install; npm run dev                # terminal 2 → http://localhost:5173
```

L'interface affiche chaque run (métriques, règles du Gate, fuite, régression, équité) et permet
**Approuver / Rejeter**. Toutes les règles sont appliquées par l'API : approbation impossible si le Gate
a rendu FAIL (400), décision définitive (409), SHA-256 et résultat du Gate relus par le serveur.

**Pipeline en direct** (`http://localhost:5173/#/live`) : un voyant par étape (Agent Data, Agent Training,
Agent QA, Quality Gate, approbation humaine, Agent Release), mis à jour chaque seconde pendant que le
pipeline tourne dans le terminal : gris en attente, bleu en cours (avec chronomètre), vert réussi,
rouge échec ou refus, orange en attente d'un humain. Chaque étape écrit son état dans
`artifacts/reports/<run_id>/progress.json`, lu par `GET /api/live` (run le plus récent) et
`GET /api/pipeline/<run_id>/progress`. Ce fichier sert uniquement à l'affichage : aucune décision ne
le lit, et une erreur d'écriture n'arrête jamais un agent.

**Prédire** (`http://localhost:5173/#/predict`) : un formulaire envoie un client au modèle **déployé** sur
Kubernetes et affiche la probabilité de souscription. L'API relaie la requête (`POST /api/predict`,
`GET /api/serving/health`) vers `SERVING_URL` (par défaut `http://localhost:8090`), ouvert par
`kubectl --context minikube -n bank-mlops port-forward svc/bank-mlops-serving 8090:80`. La page indique
l'empreinte du modèle qui a répondu ; `duration` n'est pas demandée (fuite de données). Le fond animé et
les titres utilisent des composants [React Bits](https://reactbits.dev) (Waves, ShinyText, SpotlightCard),
copiés dans `frontend/src/components/reactbits/`.

### 4. Phase 2 : contrôle de l'approbation → Agent Release → Kubernetes

```powershell
minikube start
minikube addons enable registry          # une fois : registre d'images du cluster (localhost:5000)
$env:RELEASE_TARGET = "minikube"
python -m src.orchestration.run release --run-id <run_id>
kubectl --context minikube -n bank-mlops get deploy,pods,svc
kubectl --context minikube -n bank-mlops rollout history deployment/bank-mlops-serving
python -m src.orchestration.run rollback # retour manuel au modèle précédemment déployé
```

L'Agent Release construit l'image, la **pousse dans le registre** du cluster, puis la déploie
**progressivement** (2 répliques remplacées une à une). Si la nouvelle version n'est pas prête en
90 s : `kubectl rollout undo` automatique, arrêt et notification. Après un déploiement réussi, le
modèle est inscrit dans `models/production.json` (référence de l'Agent QA). `IMAGE_REGISTRY=` (vide)
désactive le registre.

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
| `python -m src.reporting.report_pdf` | Rapport en PDF (`docs/rapport/rapport.pdf`, avec Microsoft Edge ou Chrome). Le rapport n'est pas dans le dépôt : il est remis séparément |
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

**Release automatique (option)** : lancer l'API avec `AUTO_RELEASE=1` (et `RELEASE_TARGET=minikube`) pour
qu'un clic « Approuver » démarre aussitôt la phase 2 dans un processus séparé
(`src/orchestration/auto_release.py`, journal dans `reports/<run_id>/release.log`). Un rejet ne lance rien ;
la phase 2 revérifie l'approbation et l'empreinte du modèle ; un verrou `release.lock` empêche un double
déploiement. Sans la variable, rien ne change : la phase 2 se lance à la main.

```powershell
$env:AUTO_RELEASE="1"; $env:RELEASE_TARGET="minikube"; python -m uvicorn src.api.main:app --port 8000
```

**Service de prédiction** (`src.serving.app`, déployé dans Kubernetes, port 8080) : `GET /health`,
`POST /predict` (15 colonnes client, sans `duration`). Il refuse de démarrer si le SHA-256 du modèle
diffère de l'empreinte approuvée (`MODEL_SHA256`).

## Tests et intégration continue

```powershell
python -m pytest -q          # 194 tests ; MinIO, Docker et kubectl sont simulés
cd frontend; npm test
```

Trois workflows GitHub Actions, permissions en lecture seule :

| Workflow | Déclenchement | Rôle |
|---|---|---|
| `ci.yml` | Chaque PR et fusion vers `main` | Tests Python, `pip check`, lint + tests + compilation du frontend |
| `pipeline.yml` | Fusion dans `main` (code, config, dépendances) ou manuel | MinIO jetable, téléchargement du jeu UCI (SHA-256 vérifié), dépôt dans MinIO, phase 1 complète ; rapports joints au job |
| `pipeline-pc-a.yml` | Manuel uniquement | Sur le PC de démonstration (runner auto-hébergé) : `pipeline`, `release` (déploiement Kubernetes) ou `rollback` |

**Installer le runner sur le PC de démonstration** (une fois) : GitHub → Settings → Actions →
Runners → *New self-hosted runner* → Windows ; suivre les commandes affichées dans un dossier hors du
projet (par exemple `C:\actions-runner`) et ajouter l'étiquette `bank-mlops` lors de `config.cmd`.
Créer la variable de dépôt `BANK_MLOPS_HOME` (Settings → Secrets and variables → Actions →
Variables) avec le chemin du projet. Lancer `run.cmd` seulement pendant la démonstration (pas de
service Windows), avec Docker Desktop, MinIO et minikube démarrés.

Aucun push direct sur `main` : tout passe par des Pull Requests.

## Structure

```
src/agents/         Agents Data, Training, QA, Release
src/orchestration/  Graphes LangGraph (phases 1 et 2), état partagé, ligne de commande
src/data/           Validation, préparation, versionnement SHA-256, dépôt MinIO, données simulées
src/models/         Pipelines scikit-learn, entraînement, provenance, registre du modèle en production
src/qa/             Métriques, fuite, régression, équité, robustesse, Quality Gate, approbation
src/api/            API FastAPI (QA + pilotage du pipeline)
src/serving/        Service de prédiction déployé
src/release/        Déploiement Docker + registre + Kubernetes, rollback
src/storage/        Client MinIO, création des buckets
src/comparison/     Pipeline classique vs agentique
frontend/           Interface React (Vite, TypeScript)
config/             Seuils du Quality Gate (quality_gate.yaml)
docker/, k8s/       Image du service et manifestes Kubernetes
```

## Documentation

Le rapport, le compte rendu des étapes, les contrats d'intégration et le script de démonstration
sont des documents d'équipe : ils ne sont pas dans ce dépôt.

## Limites connues

- L'approbateur saisit son nom à la main : pas d'authentification.
- Une décision humaine est définitive pour un run : pour revenir dessus, il faut un nouveau run.
- Les agents partagent le même compte MinIO.
- Déploiement local uniquement (minikube à un nœud ; registre interne en HTTP sans authentification ; pas de HTTPS).
- La robustesse est mesurée mais n'est pas une règle du Quality Gate.
- Le runner auto-hébergé exécute du code venu de GitHub sur le PC de démonstration : ne le démarrer que pendant la démo.
- Le modèle réel ne respecte pas la règle d'équité selon l'âge : il n'est pas déployé (D15).

## Licence

Code sous licence [MIT](LICENSE). Le jeu de données Bank Marketing n'est pas inclus : il est
diffusé par l'UCI Machine Learning Repository sous licence CC BY 4.0 (Moro, Cortez et Rita, 2014)
et se télécharge sur https://archive.ics.uci.edu/dataset/222/bank+marketing.
