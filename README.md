# bank-marketing-mlops

## Lancer l'interface de supervision (React + FastAPI)

L'interface permet de consulter les runs de validation (métriques, décision du Quality Gate, fuite de données, régression, équité) et de prendre la décision humaine **Approuver / Rejeter**. Le navigateur ne contient aucune règle métier : toutes les règles d'approbation sont appliquées par l'API, en Python (`src/qa/approval.py`).

### Prérequis

- Python 3.11 et un environnement virtuel avec les dépendances installées (Windows, PowerShell) :

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

- Node.js et npm (version testée : Node 24.14.1).

### 1. Préparer des runs de démonstration (facultatif)

```powershell
python -m src.dashboard.demo
```

Cette commande crée quatre runs dans `artifacts/reports/` à partir de **données simulées**. Ils sont signalés « DÉMO » dans l'interface et ne doivent jamais être cités comme des résultats. Un run déjà présent n'est jamais modifié.

### 2. Lancer l'API (terminal 1, depuis la racine du dépôt)

```powershell
python -m uvicorn src.api.main:app --port 8000
```

L'API écoute sur `http://localhost:8000`. Elle n'accepte les appels du navigateur que depuis `http://localhost:5173` (CORS).

### 3. Lancer le frontend (terminal 2)

```powershell
cd frontend
npm install
npm run dev
```

Ouvrir ensuite `http://localhost:5173`.

### Routes de l'API

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/api/runs` | Liste des runs avec leur état |
| GET | `/api/runs/{run_id}` | Détail d'un run |
| POST | `/api/runs/{run_id}/approval` | Décision humaine (`verdict`, `approver`, `comment`) |

Le corps de la décision ne contient jamais le SHA-256 du modèle, le résultat du gate ni le `run_id` : le serveur les relit lui-même dans les fichiers du run.

### Configuration

| Variable | Rôle | Valeur par défaut |
|---|---|---|
| `QA_REPORTS_DIR` | Dossier des runs lu par l'API | `artifacts/reports` |
| `VITE_API_URL` | Adresse de l'API utilisée par le frontend | `http://localhost:8000` |

### Tests

```powershell
python -m pytest -q
cd frontend
npm test
```

### Limites connues

- L'identité de l'approbateur est saisie à la main : il n'y a pas d'authentification.
- Une décision est définitive pour un run : pour revenir dessus, il faut un nouveau run.