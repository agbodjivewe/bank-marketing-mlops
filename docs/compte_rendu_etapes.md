# Compte rendu de suivi — Projet 4 : Pipeline MLOps multi-agents

> Journal de bord commun aux trois membres. Chaque étape réalisée est consignée ici
> avec les **commandes réellement exécutées** et les **résultats réellement obtenus**.
> Règle : ne jamais inscrire un résultat qui n'a pas été observé. Un champ inconnu reste vide.

---

## 0. Informations générales

| Champ | Valeur |
|---|---|
| Intitulé | Projet 4 : Concevoir un pipeline MLOps multi-agents |
| Dataset | Bank Marketing — UCI (https://archive.ics.uci.edu/dataset/222/bank+marketing), fichier `bank-full.csv` |
| Objectif ML | Prédire `y` (souscription à un dépôt à terme : yes/no) |
| Dépôt | https://github.com/agbodjivewe/bank-marketing-mlops |
| Établissement / cours | ______________________ |
| Enseignant | ______________________ |
| Date de début | ______________________ |
| Date de soutenance | ______________________ |

---

## 1. Équipe, machines et branches

| | Membre 1 — PC A | Membre 2 — PC B | Membre 3 — PC C |
|---|---|---|---|
| Nom | ______________ | ______________ | ______________ |
| Rôle | Data & Machine Learning | Infrastructure & Orchestration | QA, Qualité & Interface |
| Branche | `feature/data-validation` | `feature/minio-setup` | `feature/qa-dashboard` |
| OS | Windows 11 | Windows | ______________ |
| Shell / IDE | PowerShell / VS Code | PowerShell / VS Code | ______________ |
| Python | 3.11.9 | 3.11.7 | ______________ |
| Docker / Compose | 29.9.3 / v5.7.1 | 29.8.1 / v5.5.1 | ______________ |
| `.venv` fonctionnel | ✅ (vérifié le 27/11/2026) | ☐ | ☐ |
| `pip check` OK | ✅ | ☐ | ☐ |
| `pytest` OK | ✅ 17 passed | ☐ | ☐ |

---

## 2. Feuille de route et avancement

| Phase | Tâche | Responsable | Dépend de | Statut | Date de validation |
|---|---|---|---|---|---|
| 0 | Environnement PC A | M1 | — | ✅ Validé | 27/11/2026 |
| 0 | Environnement PC B | M2 | — | ☐ | ____/____/____ |
| 0 | Environnement PC C | M3 | — | ☐ | ____/____/____ |
| 1 | Contrat d'intégration validé à trois | M1+M2+M3 | Phase 0 | ☐ Proposé | ____/____/____ |
| 2 | Agent Data (doublons, SHA-256, nettoyage, split, métadonnées) | M1 | Phase 1 | 🔄 Préparation terminée ; reste `run_data_agent` et l'envoi vers MinIO | ____/____/____ |
| 2 | MinIO + buckets `datasets`, `reports`, `models` vérifiés | M2 | Phase 0 | ☐ | ____/____/____ |
| 2 | Quality Gate sur rapport fictif (mock) | M3 | Phase 1 | ☐ | ____/____/____ |
| 3 | Agent Training + MLflow | M1 | Agent Data | 🔄 En cours | ____/____/____ |
| 3 | Agent QA (régression, métriques, fairness) | M3 | Agent Training | ☐ | ____/____/____ |
| 4 | Orchestration LangGraph (état partagé) | M2 | Phases 2–3 | ☐ | ____/____/____ |
| 5 | Interface React + API FastAPI + Approve/Reject | M3 | Quality Gate | ☐ | ____/____/____ |
| 5 | Agent Release (Docker + Kubernetes) | M2 | Approbation humaine | ☐ | ____/____/____ |
| 6 | FastAPI | ______ | ______ | ☐ | ____/____/____ |
| 6 | GitHub Actions (CI/CD) | ______ | ______ | ☐ | ____/____/____ |
| 6 | Tests d'intégration bout en bout | M1+M2+M3 | Phases 1–5 | ☐ | ____/____/____ |
| 6 | Comparaison classique vs agentique | M1+M2+M3 | Pipeline complet | ☐ | ____/____/____ |
| 6 | Rapport + démonstration | M1+M2+M3 | Tout | ☐ | ____/____/____ |

Légende : ☐ à faire · 🔄 en cours · ✅ validé · ❌ bloqué

---

## 3. Contrat d'intégration (statut : PROPOSÉ — à valider)

| Élément | Proposition | Validé par M1 | M2 | M3 |
|---|---|---|---|---|
| Dataset brut | `datasets/raw/<sha256>/bank-full.csv` | ☐ | ☐ | ☐ |
| Dataset traité | `datasets/processed/<sha256>/{train,test}.csv` | ☐ | ☐ | ☐ |
| Métadonnées dataset | `datasets/metadata/<sha256>.json` | ☐ | ☐ | ☐ |
| Modèle | `models/<mlflow_run_id>/model.joblib` | ☐ | ☐ | ☐ |
| Résultat Training | `models/<mlflow_run_id>/training_result.json` (contient `model_sha256`) | ☐ | ☐ | ☐ |
| Rapports | `reports/<pipeline_run_id>/{data_report,qa_report,gate_decision,approval}.json` | ☐ | ☐ | ☐ |
| Lien approbation ↔ modèle | `approval.json` contient `model_sha256` ; Release refuse si le hash diffère | ☐ | ☐ | ☐ |
| État LangGraph | `src/orchestration/state.py` — champs : ______________________ | ☐ | ☐ | ☐ |
| Seuils Quality Gate | `config/quality_gate.yaml` — seuils : ______________________ | ☐ | ☐ | ☐ |

Modifications apportées au contrat après discussion :

- ______________________________________________________________
- ______________________________________________________________

---

## 4. Journal détaillé des étapes

> Copier le modèle de l'annexe A pour chaque nouvelle étape.

### Membre 1 — PC A

#### Étape A-0 — Réparation de l'environnement Python

| Champ | Contenu |
|---|---|
| Date | 27/11/2026 |
| Branche | `feature/data-validation` |
| Objectif | Obtenir un `.venv` fonctionnel avec toutes les dépendances installées |
| Problème constaté | Le `.venv` pointait vers `C:\Users\agbod\AppData\Local\Programs\Python\Python311\python.exe`, qui n'existait plus ; le venv avait été créé dans un autre dossier avant le déplacement du projet. |
| Commandes exécutées | `winget install -e --id Python.Python.3.11` · `py -3.11 -m venv .venv` · `.\.venv\Scripts\Activate.ps1` · `pip install -r requirements.txt` · `pip check` |
| Résultat obtenu | Python 3.11.9 · `pip check` : « No broken requirements found » · versions : pandas 2.2.3, numpy 2.1.3, scikit-learn 1.5.2, matplotlib 3.11.2, mlflow 2.17.2 · `pytest` : 17 passed |
| Vérification sur données réelles | `python -m src.data.data_validation --separator ";"` → VALIDE, 45 211 lignes × 17 colonnes, 0 NaN, 4 avertissements |
| Observations | Valeurs `unknown` : job 288 (0,64 %), education 1 857 (4,11 %), contact 13 020 (28,80 %), poutcome 36 959 (81,75 %). Conservées comme catégorie à part entière. |
| Statut | ✅ Validé |

#### Étape A-1 — Finalisation du `.gitignore`

| Champ | Contenu |
|---|---|
| Date | 27/11/2026 |
| Branche | `feature/data-validation` |
| Objectif | Commiter le `.gitignore` simplifié et le modèle de compte rendu |
| Fichiers modifiés | `.gitignore`, `docs/compte_rendu_etapes.md` (création) |
| Commandes exécutées | `git config --global user.name/user.email` · `git add .gitignore docs/compte_rendu_etapes.md` · `git commit` · `git push origin feature/data-validation` |
| Hash du commit | `6a75d22` |
| Résultat de `git check-ignore -v ...` | ______________________________________________ |
| Reste à faire | Ajouter les règles `mlartifacts/`, `.streamlit/secrets.toml`, `.coverage`, `htmlcov/`, `*.log`, `.venv*/` |
| Équipe prévenue (M2, M3) | ☐ Oui — date : ____/____/____ |
| Statut | 🔄 Partiellement validé |

#### Étape A-2 — Agent Data : doublons et hash SHA-256

| Champ | Contenu |
|---|---|
| Date | 28/11/2026 |
| Fichiers créés / modifiés | `src/data/data_versioning.py` (création), `tests/test_data_versioning.py` (création) |
| SHA-256 du dataset brut (`bank-full.csv`) | `d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d` |
| Vérification indépendante du hash | `Get-FileHash -Algorithm SHA256` (Windows) → empreinte identique |
| Tests A-2.1 | 4 passed (`test_data_versioning.py`) · suite complète : 21 passed |
| Fichiers modifiés (A-2.2) | `src/data/data_validation.py` (champ `duplicate_rows`, détection, rapport), `tests/test_data_validation.py` (1 test) |
| Nombre de lignes dupliquées détectées | 0 (sur 45 211 lignes) |
| Tests A-2.2 | `test_duplicate_rows_detected` passed · suite complète : 22 passed |
| Statut | ✅ Validé |

#### Étape A-3 — Agent Data : nettoyage, split stratifié, métadonnées

| Champ | Contenu |
|---|---|
| Date | 28/11/2026 (A-3.1) et 03/12/2026 (A-3.2) |
| Fichiers créés (A-3.1) | `src/data/data_preparation.py`, `tests/test_data_preparation.py` |
| Nettoyage | 45 211 lignes avant → 45 211 après · 0 doublon supprimé |
| Colonnes supprimées (fuite de données) | `duration` — connue seulement après l'appel, alors que la prédiction se fait avant |
| Ratio train/test, seed | 80 % / 20 %, seed = 42, stratifié sur `y` |
| Taille train / test | 36 168 × 16 / 9 043 × 16 |
| Répartition de `y` (train / test) | train : yes 11,70 % (4 231) / no 88,30 % (31 937) — test : yes 11,70 % (1 058) / no 88,30 % (7 985) |
| Fichiers modifiés (A-3.2) | `src/data/data_preparation.py` (ajout de `prepare_dataset` et d'une CLI), `tests/test_data_preparation.py` (4 tests) |
| Commande | `python -m src.data.data_preparation` |
| Dossier produit | `artifacts/data/d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d/` |
| Fichiers produits | `train.csv` (2 828 078 octets), `test.csv` (707 274 octets), `metadata.json` (1 692 octets), `data_report.json` (628 octets) |
| SHA-256 des fichiers traités | train : `fd0c6897737355d9b581dc3c12dc1ac2bad946294b22f6899a82f1955953e2a5` · test : `2c6ecacff6870c64150840d82bf096b39343ab0286c4b25f8dd6b5d86830d5f3` |
| Vérification indépendante | `Get-FileHash` sur `train.csv` → empreinte identique |
| Chemin du fichier de métadonnées | `artifacts/data/<sha256>/metadata.json` (destination MinIO prévue : `datasets/processed/<sha256>/`) |
| Tests A-3.2 | 11 passed (`test_data_preparation.py`) · suite complète : 33 passed |
| Hash du commit | `5f2b1fc` |
| Statut | ✅ Validé |

#### Étape A-4 — Agent Training + MLflow

| Champ | Contenu |
|---|---|
| Date | 07/12/2026 (A-4.1, A-4.2 et A-4.3) |
| Fichiers créés (A-4.1) | `src/models/__init__.py`, `src/models/model_pipeline.py`, `tests/test_model_pipeline.py` |
| Modèles comparés | A-4.1 : baseline (classe majoritaire), régression logistique · A-4.2 : Random Forest, HistGradientBoosting |
| Méthode de comparaison | Validation croisée stratifiée à 5 parties sur `train.csv`, seed 42 ; `test.csv` non utilisé |
| Prétraitement (numérique / catégoriel) | `StandardScaler` / `OneHotEncoder(handle_unknown="ignore")`, dans un Pipeline scikit-learn |
| Gestion du déséquilibre de classes | `class_weight="balanced"` |
| Tests A-4.1 | 4 nouveaux tests · suite complète : 37 passed (16 avertissements SciPy non bloquants) |
| Tests A-4.2 | Suite complète : 37 passed · `scipy==1.17.1` fixé dans `requirements.txt` |
| Hash des commits | A-4.1 : `7bf25cc` · A-4.2 : `1270ea3` |
| Écart entre les deux meilleurs modèles (A-4.2) | PR-AUC presque identique. Moyennes Random Forest / HistGradientBoosting avec 3 découpages différents : 0,4418 / 0,4447 (seed 42), 0,4423 / 0,4425 (seed 1), 0,4398 / 0,4402 (seed 2) |
| Fichiers créés (A-4.3) | `src/models/train.py`, `tests/test_train.py` |
| Tests A-4.3 | 2 nouveaux tests · suite complète : 39 passed (45 avertissements non bloquants) |
| Modèle sélectionné | HistGradientBoosting (meilleure PR-AUC en validation croisée) |
| MLflow run_id retenu | `d8f7f337c3e944e38bcbf8f8f7a665fb` |
| SHA-256 du modèle | `26583749d7e398d9e4f9657f57d3b64efc81a1f1ce96a5ab15b2bab18967a110` |
| Reproductibilité vérifiée (2 runs identiques) | ✅ Oui sur le PC A : même SHA-256 et mêmes scores. Sur une machine avec un autre nombre de cœurs, le SHA-256 peut changer (le fichier enregistre le nombre de threads) ; prédictions identiques lors d'un essai avec 4, 8 et 22 threads |
| Statut | 🔄 Entraînement validé ; reste `run_training_agent` et l'envoi vers MinIO |

### Membre 2 — PC B

#### Étape B-___ — ______________________

| Champ | Contenu |
|---|---|
| Date | ____/____/____ |
| Objectif | ______________________________________________ |
| Fichiers créés / modifiés | ______________________________________________ |
| Commandes exécutées | ______________________________________________ |
| Résultat obtenu | ______________________________________________ |
| Vérification MinIO : conteneur / console web / buckets `datasets` `reports` `models` | ☐ / ☐ / ☐ ☐ ☐ |
| Statut | ☐ |

### Membre 3 — PC C

#### Étape C-1 — Environnement, branche et dépendances du PC C

| Champ | Contenu |
|---|---|
| Date | 12/11/2026 |
| Objectif | Disposer d'un environnement Python 3.11 isolé et d'une branche de travail |
| Fichiers créés / modifiés | `.venv/` (ignoré par Git), branche `feature/qa-dashboard` |
| Commandes exécutées | `py -3.11 -m venv .venv`, activation, `python -m pip install` des bibliothèques de la partie QA, `python -m pip check` |
| Résultat obtenu | Python 3.11.7 ; `pip check` : « No broken requirements found » ; importation des bibliothèques vérifiée ; branche poussée sur GitHub |
| Statut | ✅ Validé |

#### Étape C-2 — Modules de contrôle, Quality Gate, approbation et Agent QA

| Champ | Contenu |
|---|---|
| Date | 12/11/2026 au 17/11/2026 |
| Objectif | Mesurer un modèle (métriques, fuite de données, régression, équité), décider PASS/FAIL de façon déclarative et lier l'approbation humaine au SHA-256 du modèle |
| Fichiers créés / modifiés | `src/qa/` (`metrics`, `leakage`, `fairness`, `regression`, `quality_gate`, `approval`), `src/agents/qa_agent.py`, `config/quality_gate.yaml`, `docs/contracts/qa_report.md`, `tests/qa/` |
| Commandes exécutées | `python -m pytest tests\qa -v` à chaque étape |
| Résultat obtenu | Tests unitaires passants sur des données simulées (décompte aux versions de l'équipe : voir C-3). Seuils du Quality Gate provisoires. Aucun résultat sur le vrai modèle |
| Statut | ✅ Validé |

#### Étape C-3 — Alignement sur les versions de l'équipe et PR #4

| Champ | Contenu |
|---|---|
| Date | 11/12/2026 |
| Objectif | Vérifier que le code fonctionne avec les versions de `requirements.txt` et intégrer la partie QA dans `main` |
| Fichiers créés / modifiés | `requirements.txt` (ajout de `fairlearn==0.14.0` et `pyyaml==6.0.4`), branche `feature/qa-dashboard` |
| Commandes exécutées | Fusion de `main` dans la branche, résolution du conflit, environnement séparé installé avec `python -m pip install -r requirements.txt`, `python -m pip check`, `python -m pytest -q` |
| Résultat obtenu | `pip check` sans conflit ; 99 tests passent (82 dans `tests/qa`) ; PR #4 fusionnée le 11/12/2026 (voir section 8) |
| Statut | ✅ Validé |

#### Étape C-4 — API FastAPI de la partie QA

| Champ | Contenu |
|---|---|
| Date | 11/12/2026 |
| Objectif | Exposer la liste des runs, leur détail et la décision humaine, en appelant les fonctions Python existantes |
| Fichiers créés / modifiés | `src/api/__init__.py`, `src/api/main.py`, `src/api/qa_routes.py`, `tests/qa/test_api.py` |
| Commandes exécutées | `python -m pytest -q`, `python -m uvicorn src.api.main:app --port 8000`, `Invoke-RestMethod http://localhost:8000/api/runs` |
| Résultat obtenu | 8 tests de l'API passent ; 129 tests passent au total aux versions de `requirements.txt`. `GET /api/runs` : 200 ; run inexistant : 404 ; identifiant invalide : 400 (observés dans le journal d'uvicorn). `httpx`, nécessaire à `TestClient`, est déjà installé indirectement par `langgraph` (version 0.29.0) : aucun ajout à `requirements.txt` |
| Statut | ✅ Réalisé, fusion dans `main` en attente (PR à ouvrir) |

#### Étape C-5 — Frontend React

| Champ | Contenu |
|---|---|
| Date | 11/12/2026 au 12/12/2026 |
| Objectif | Interface de supervision : liste des runs, détail d'un run, formulaire Approuver / Rejeter |
| Fichiers créés / modifiés | `frontend/` (Vite, React, TypeScript : `App.tsx`, `RunDetail.tsx`, `RunDetail.css`, `api.ts`, `format.ts`, `types.ts`), `src/dashboard/demo.py` (quatrième run de démonstration `demo-en-attente`) |
| Commandes exécutées | `npm run build`, `npm run lint`, `npm run dev` avec l'API lancée |
| Résultat obtenu | Build réussi (21 modules), lint : 0 avertissement, 0 erreur. Liste et détail vérifiés à l'écran sur les runs de démonstration (données simulées). Boutons vérifiés : Approuver grisé sur un run refusé par le gate, Rejeter exige un nom et un commentaire. Approbation enregistrée depuis le formulaire sur `demo-en-attente` : `approval.json` avec `verdict: APPROVED` et le SHA-256 propre au modèle de ce run |
| Statut | ✅ Réalisé, fusion dans `main` en attente (PR à ouvrir) |

#### Étape C-6 — Tests du frontend

| Champ | Contenu |
|---|---|
| Date | 12/12/2026 |
| Objectif | Tester le formulaire : Approuver désactivé hors EN_ATTENTE, bandeau de démonstration, commentaire exigé pour un rejet, contenu de l'envoi, erreur du serveur |
| Fichiers créés / modifiés | `frontend/src/RunDetail.test.tsx`, `frontend/src/test-setup.ts`, `frontend/vite.config.ts`, `frontend/package.json`, `frontend/package-lock.json` |
| Commandes exécutées | `npm install --save-dev vitest jsdom @testing-library/react @testing-library/jest-dom @testing-library/user-event`, `npm test` |
| Résultat obtenu | 8 tests passent (Vitest 5.1.2, jsdom, React Testing Library) ; le build et le lint restent propres |
| Statut | ✅ Réalisé, fusion dans `main` en attente (PR à ouvrir) |

#### Étape C-7 — README

| Champ | Contenu |
|---|---|
| Date | 12/12/2026 |
| Objectif | Documenter comment lancer l'interface et l'API |
| Fichiers créés / modifiés | `README.md` |
| Commandes exécutées | Les commandes décrites sont celles exécutées aux étapes C-4 à C-6 |
| Résultat obtenu | Section « Lancer l'interface de supervision » ajoutée : prérequis, démonstration, API, frontend, routes, configuration, tests, limites |
| Statut | ✅ Réalisé, fusion dans `main` en attente (PR à ouvrir) |

---

## 5. Résultats expérimentaux (à remplir uniquement avec des valeurs mesurées)

Moyennes en validation croisée (5 parties) sur `train.csv`, seuil de décision par défaut. Ce ne sont pas les scores finaux sur `test.csv`.

| Modèle | run_id MLflow | F1 | Precision | Recall | PR-AUC | ROC-AUC | Balanced accuracy | Seuil de décision |
|---|---|---|---|---|---|---|---|---|
| Baseline (classe majoritaire) | — | 0,000 | 0,000 | 0,000 | 0,117 | 0,500 | 0,500 | 0,5 |
| Régression logistique | — | 0,3726 | 0,2660 | 0,6218 | 0,3985 | 0,7637 | 0,6972 | 0,5 |
| Random Forest | — | 0,4742 | 0,4369 | 0,5190 | 0,4418 | 0,7936 | 0,7152 | 0,5 |
| HistGradientBoosting | — | 0,4495 | 0,3539 | 0,6166 | 0,4447 | 0,7973 | 0,7336 | 0,5 |

Scores finaux sur `test.csv` (run `d8f7f337`) :

| Modèle | F1 | Precision | Recall | PR-AUC | ROC-AUC | Balanced accuracy | Seuil |
|---|---|---|---|---|---|---|---|
| HistGradientBoosting | 0,4592 | 0,3584 | 0,6389 | 0,4626 | 0,8060 | 0,7437 | 0,5 |

### Analyse d'équité

Essai local du 07/12/2026 avec le code de `feature/qa-dashboard` (commit `0beb5ff`) sur le modèle du run `d8f7f337`.

| Attribut sensible | Groupes | Métrique | Valeur par groupe | Écart max | Seuil accepté | Conclusion |
|---|---|---|---|---|---|---|
| `age` (tranches) | <30, 30-44, 45-59, 60+ | Taux de clients sélectionnés | 42,4 % / 16,6 % / 13,9 % / 77,4 % | 0,635 | 0,30 (provisoire) | ❌ Seuil dépassé. Taux réel de souscription : 17,8 % / 10,0 % / 9,8 % / 33,2 % |
| `marital` | divorced, married, single | Taux de clients sélectionnés | 18,0 % / 15,8 % / 32,7 % | 0,169 | 0,30 (provisoire) | ✅ Sous le seuil |

### Décision du Quality Gate

| pipeline_run_id | Modèle (sha256) | Décision PASS/FAIL | Règles en échec | Date |
|---|---|---|---|---|
| Essai local (pas d'exécution du pipeline) | `26583749…a110` | FAIL | `fairness_age_group` : 0,635 > 0,30 (8 règles sur 9 respectées) | 07/12/2026 |

### Approbation humaine

| pipeline_run_id | model_sha256 | Décision (Approve/Reject) | Approbateur | Motif | Date/heure |
|---|---|---|---|---|---|
| | | | | | |

### Comparaison approche classique vs agentique

| Critère | Classique (script séquentiel) | Agentique (LangGraph) |
|---|---|---|
| Temps d'exécution total | | |
| Traçabilité des décisions | | |
| Gestion des échecs | | |
| Contrôle des permissions | | |
| Effort de maintenance | | |
| Observations | | |

---

## 6. Décisions techniques

| # | Date | Décision | Alternatives envisagées | Justification | Décidé par |
|---|---|---|---|---|---|
| D1 | 27/11/2026 | Valeurs `unknown` conservées comme catégorie | Imputation, suppression des lignes | Information réelle (ex. client jamais contacté pour `poutcome` à 81,75 %), pas de perte de lignes | M1 |
| D2 | 28/11/2026 | Exclusion de `duration` | La conserver | Connue seulement après l'appel → fuite de données | M1 |
| D3 | ____/____/____ | Python 3.11 sur tous les PC | Autres versions | Compatibilité des dépendances, reproductibilité | ______ |
| D4 | 28/11/2026 | Lignes dupliquées signalées en avertissement (non bloquant), supprimées au nettoyage | Erreur bloquante ; ne pas vérifier | Un doublon n'empêche pas d'utiliser le dataset ; il risque en revanche une fuite train/test, d'où sa suppression avant le split | M1 |
| D5 | 28/11/2026 | Version du dataset = SHA-256 du fichier brut, lu en binaire | Numéro de version manuel, date | Identifiant unique, reproductible, vérifiable par un outil indépendant (`Get-FileHash`) | M1 |
| D6 | 28/11/2026 | Split stratifié 80/20, seed 42 | Split aléatoire simple | Classe `yes` minoritaire (11,70 %) : même proportion dans train et test ; seed fixe = reproductible | M1 |
| D7 | 28/11/2026 | Aucun encodage ni normalisation avant le split | Encoder tout le dataset avant le split | Éviter que des statistiques du jeu de test influencent l'entraînement | M1 |
| D8 | 03/12/2026 | CSV préparés : séparateur `,`, UTF-8, fins de ligne LF imposées | Format par défaut de pandas (CRLF sous Windows) | Même SHA-256 sous Windows et sous Linux | M1 |
| D9 | 03/12/2026 | Données hors de Git (`artifacts/` ignoré), seul le SHA-256 est tracé | Commiter les CSV | Le stockage des données est le rôle de MinIO | M1 |
| D10 | 07/12/2026 | Modèles comparés en validation croisée sur le train ; `test.csv` réservé à l'évaluation finale | Comparer directement sur le test | Choisir le modèle sur le test rendrait le score final trop optimiste | M1 |
| D11 | 07/12/2026 | Modèle choisi automatiquement selon la PR-AUC en validation croisée | F1, recall | La PR-AUC ne dépend pas du seuil de décision et convient aux classes déséquilibrées | M1 |
| D12 | 09/12/2026 | Interface de supervision et d'approbation en React (dossier `frontend/`), via une API FastAPI qui réutilise `src/qa/approval.py` ; Streamlit conservé tant que React n'est pas validé | Garder Streamlit (cité par le sujet) | Accord des 3 membres le 09/12/2026. Les règles d'approbation restent côté serveur : le navigateur ne peut pas les contourner. À confirmer auprès du professeur ; ajoute Node.js à installer | Équipe |
| D13 | 12/12/2026 | Le professeur a donné son accord pour l'interface React ; le code Streamlit est retiré de `main` (PR #4). `streamlit==1.40.1` reste dans `requirements.txt`, marqué temporaire | Conserver Streamlit tant que React n'est pas validé (D12) | Accord du professeur pour React, communiqué par M3. Le retrait de la dépendance dans `requirements.txt`, fichier partagé, reste à décider par l'équipe | Équipe |

## 7. Difficultés rencontrées et résolutions

| # | Date | Membre | Problème | Cause identifiée | Solution appliquée | Temps perdu |
|---|---|---|---|---|---|---|
| P1 | 27/11/2026 | M1 | Erreur « No Python at … Python311\python.exe » à l'activation du `.venv` | Interpréteur de base supprimé ; venv créé dans un autre dossier puis déplacé | Réinstallation de Python 3.11 via winget, recréation du `.venv` | ______ |
| P2 | 27/11/2026 | M1 | `git commit` refusé : « Author identity unknown » ; le push affichait « Everything up-to-date » sans rien envoyer | Aucun `user.name` / `user.email` configuré dans Git sur le PC A | Configuration de l'identité avec `git config --global`, puis nouveau commit (`6a75d22`) | ______ |
| P3 | 28/11/2026 | M1 | `test_duplicate_rows_detected` en échec (`assert 0 == 1`) | Fichier modifié dans VS Code mais non enregistré : Python exécutait l'ancienne version | Enregistrement (Ctrl+S) puis relance des tests : 22 passed | ______ |
| P4 | 11/12/2026 | M1 | Conflit Git sur `docs/compte_rendu_etapes.md` lors de la fusion de `main` dans `feature/data-validation`, puis marqueurs de conflit commités (commit `3d4312c`) | M1 et M3 avaient modifié la même ligne de la feuille de route ; le fichier a été enregistré avant le choix d'une version | Ligne de `main` conservée, marqueurs supprimés, nouveau commit ; vérification avec `Select-String` | ______ |
| P5 | 09/12/2026 | M3 | `Activate.ps1` refusé : « l'exécution de scripts est désactivée sur ce système » | Politique d'exécution PowerShell par défaut : tous les niveaux étaient `Undefined` | `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` (limité au compte utilisateur) | ______ |
| P6 | 11/12/2026 | M3 | `uvicorn --reload` : « [WinError 10013] … accès à un socket interdit » (constaté dans l'historique du terminal) | Cause non identifiée : le port 8000 n'était ni utilisé (`netstat`) ni réservé par Windows (plages exclues). Sans `--reload`, l'API démarre normalement | README : commande sans `--reload`, la seule vérifiée | ______ |
| P7 | 11/12/2026 | M3 | PR #4 en conflit avec `main` sur `requirements.txt` | Fichier rempli des deux côtés à partir d'une base vide | `main` fusionné dans la branche ; version de `main` conservée, puis ajout de `fairlearn==0.14.0` et `pyyaml==6.0.4` ; 99 tests passent aux versions de l'équipe | ______ |
| P8 | 11/12/2026 | M3 | Environnement local (pandas 3.1.1, scikit-learn 1.9.1) différent de `requirements.txt` (pandas 2.2.3, scikit-learn 1.5.2) | Dépendances installées sans versions fixées au départ | Second environnement installé avec `requirements.txt` ; tests rejoués : `pip check` sans conflit, 99 passent | ______ |
---

## 8. Pull Requests et intégration

| PR # | Branche source → cible | Contenu | Relue par | Tests CI | Fusionnée le |
|---|---|---|---|---|---|
| #1 | `feature/data-validation` → `main` | Module de validation, 17 tests, requirements.txt corrigé, .gitignore, compte rendu | Membre 2 | ☐ (pas encore de CI) | 28/11/2026 |
| #2 | `feature/data-validation` → `main` | SHA-256, doublons, nettoyage, split stratifié, métadonnées (33 tests) | Membre 2 (en attente) | ☐ (pas encore de CI) | |
| #3 | `feature/minio-setup` → `main` | `docker-compose.yml` (MinIO), `.env.example`, `src/storage/init_buckets.py`, règles `.gitignore` | | ☐ | 07/12/2026 |
| #4 | `feature/qa-dashboard` → `main` | Agent QA, Quality Gate (YAML), équité, approbation liée au SHA-256 ; Streamlit retiré ; versions alignées sur `requirements.txt` (fairlearn 0.14.0, pyyaml 6.0.4) | Membre 1 : modifications demandées, puis approuvée (99 tests passent avec `main`) | ☐ (pas encore de CI) | 11/12/2026 (squash, commit `d3adcff`) |
| #5 | `feature/minio-client` → `main` | Client MinIO : `upload_file`, `download_file`, `object_exists` (`src/storage/minio_client.py`) | | ☐ | ____/____/____ |

---

## 9. Réunions et coordination

| Date | Participants | Sujets abordés | Décisions | Actions (qui / quoi / quand) |
|---|---|---|---|---|
| | | | | |

---

## 10. Limites connues du système

- Interface de supervision (membre 3) : le nom de l'approbateur est saisi à la main, sans authentification. Une décision est définitive pour un run : pour la changer, il faut un nouveau run.
- Le Quality Gate utilise des seuils provisoires (`config/quality_gate.yaml`), à calibrer avec les résultats réels. Il juge l'équité sur l'écart de taux de sélection, sans tenir compte des groupes signalés « trop petits ».
- Les runs de démonstration utilisent des données simulées : ils ne présentent aucun résultat réel sur Bank Marketing.
- L'API de la partie QA lit un dossier local (`QA_REPORTS_DIR`) ; la lecture depuis MinIO n'est pas encore implémentée.
- Les tests du frontend simulent le serveur ; les règles d'approbation sont testées côté API (`tests/qa/test_api.py`).
- ______________________________________________________________

---

## Annexe A — Modèle vierge d'étape

```markdown
#### Étape X-n — <titre>

| Champ | Contenu |
|---|---|
| Date | ____/____/____ |
| Membre / PC / branche | ______ / ______ / ______ |
| Objectif | |
| Pourquoi | |
| Fichiers créés / modifiés | |
| Commandes exécutées | |
| Résultat obtenu (copier la sortie réelle) | |
| Erreurs rencontrées et correction | |
| Dépendances avec les autres membres | |
| Hash du commit | |
| Statut | ☐ |
```
