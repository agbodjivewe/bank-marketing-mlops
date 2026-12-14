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
| 0 | Environnement PC C | M3 | — | ✅ Validé | 12/11/2026 |
| 1 | Contrat d'intégration validé à trois | M1+M2+M3 | Phase 0 | ☐ Proposé | ____/____/____ |
| 2 | Agent Data (doublons, SHA-256, nettoyage, split, métadonnées) | M1 | Phase 1 | 🔄 Préparation terminée ; reste `run_data_agent` et l'envoi vers MinIO | ____/____/____ |
| 2 | MinIO + buckets `datasets`, `reports`, `models` vérifiés | M2 | Phase 0 | ☐ | ____/____/____ |
| 2 | Quality Gate sur rapport fictif (mock) | M3 | Phase 1 | ✅ Réalisé et fusionné (PR #4) | 11/12/2026 |
| 3 | Agent Training + MLflow | M1 | Agent Data | 🔄 En cours | ____/____/____ |
| 3 | Agent QA (régression, métriques, fairness) | M3 | Agent Training | 🔄 Réalisé et fusionné (PR #4) ; reste l'adaptation au seuil par tranche d'âge (D13) | ____/____/____ |
| 4 | Orchestration LangGraph (état partagé) | M2 | Phases 2–3 | ☐ | ____/____/____ |
| 5 | Interface React + API FastAPI + Approve/Reject | M3 | Quality Gate | 🔄 PR #8 ouverte ; reste l'intégration avec le pipeline | ____/____/____ |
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

#### Étape A-5 — Agents Data et Training (nœuds pour LangGraph)

| Champ | Contenu |
|---|---|
| Date | 11/12/2026 (A-5.1) et 12/12/2026 (A-5.2) |
| Fichiers créés | `src/agents/data_agent.py` (`run_data_agent`), `src/agents/training_agent.py` (`run_training_agent`), `tests/test_agents.py` |
| Contrat | Chaque agent reçoit l'état partagé et renvoie seulement les champs modifiés ; en cas d'échec : `status="failed"` et un message dans `errors` (liste, réducteur d'ajout côté LangGraph) |
| Chemins MinIO | `datasets/raw/<sha256>/bank-full.csv`, `datasets/processed/<sha256>/{train.csv,test.csv,metadata.json,data_report.json}`, `models/<run_id>/{model.joblib,training_result.json}` |
| Tests A-5.1 | 4 passed (envoi MinIO simulé) · suite complète : 125 passed · commit `052a371` |
| Essai avec un vrai serveur MinIO (A-5.2) | MinIO local démarré avec le `docker-compose.yml` du membre 2 (API et console : HTTP 200), 3 buckets créés par `init_buckets.py`. Les deux agents enchaînés sur le vrai dataset : Agent Data 0,7 s (5 fichiers envoyés), Agent Training 9,0 s (2 fichiers envoyés, run `b20a0f95c9774852a257e002d56507b1`, HistGradientBoosting, mêmes scores de test qu'en A-4.3) |
| Vérification de l'intégrité | Les 7 fichiers retéléchargés depuis MinIO ont le même SHA-256 que les originaux · `object_exists` renvoie bien False pour un objet absent |
| Preuve visuelle | Capture de la console MinIO (http://localhost:9001, Object Browser, 12/12/2026) : `datasets` 5 objets (7,8 MiB), `models` 2 objets (263,6 KiB), `reports` 0 objet. À joindre au rapport (annexe) |
| Statut | ✅ A-5.1 et A-5.2 validées ; reste le branchement dans LangGraph (membre 2) |

#### Étape A-4.4 — Équité selon l'âge (analyse exploratoire)

| Champ | Contenu |
|---|---|
| Date | 12/12/2026 |
| Problème | Quality Gate en FAIL : écart de taux de sélection entre tranches d'âge (parité démographique) 0,635 > 0,30 |
| Méthode | Choix fait uniquement sur des prédictions hors-pli (validation croisée 5 parties sur `train.csv`, seed 42), mesure avec `compute_fairness` du membre 3. Règle figée **avant** de regarder le test, puis **une seule** évaluation sur `test.csv` |
| Constat 1 : limite naturelle | Même des prédictions parfaites ont un écart de **0,244** sur le train, car les taux réels de souscription diffèrent (60+ : 33,7 %, 45-59 : 9,3 %). Le seuil de 0,30 ne laisse que 0,06 de marge |
| Constat 2 : seuil unique | Aucun seuil unique ne respecte toutes les règles. Exemples hors-pli : `balanced` + seuil 0,80 → écart 0,352, recall 0,351 ; sans pondération + seuil 0,40 → écart 0,307, recall 0,327 |
| Constat 3 : retirer `age` | Écart 0,516 (seuil 0,5) : l'âge se retrouve dans d'autres variables (`job=retired`, `marital`…) |
| Constat 4 : `ThresholdOptimizer` (fairlearn) | Parité démographique : écart 0,014 mais F1 0,372 et precision 0,262 (sous les seuils du Gate). Prédictions aléatoires, pas de `predict_proba` |
| Piste retenue | **Un seuil de décision par tranche d'âge**, choisi par recherche en grille (pas de 0,025 entre 0,30 et 0,95) : F1 maximal avec écart d'âge ≤ 0,25 (marge de 0,05) et precision ≥ 0,30, recall ≥ 0,40. Résultat : <30 : 0,65 · 30-44 : 0,60 · 45-59 : 0,575 · 60+ : 0,825 |
| Résultat sur `test.csv` | Voir section 5, « Analyse d'équité ». Toutes les règles du Gate passent. F1 0,4818 (au lieu de 0,4592), recall 0,5076 (au lieu de 0,6389) |
| Fichiers (A-4.4 code) | Créés : `src/models/group_thresholds.py` (`GroupThresholdClassifier`, `search_group_thresholds`), `tests/test_group_thresholds.py` (6 tests). Modifiés : `src/models/train.py` (fonction `choose_decision_policy`, option `group_thresholds=True`, bloc `decision_policy` dans `training_result.json`, seuils enregistrés dans MLflow), `tests/test_train.py` (+2 tests) |
| Fonctionnement | Après le choix du modèle, prédictions hors-pli sur le train (5 parties), recherche des seuils, puis entraînement final. Le modèle enregistré garde ses probabilités (`predict_proba` inchangé) ; `predict` applique le seuil de la tranche d'âge. Si aucune combinaison ne respecte les contraintes : seuil unique 0,5, avec la raison notée dans `decision_policy` |
| Tests | 8 nouveaux tests · suite complète : 133 passed |
| Entraînement réel | Run MLflow `9f22c7cc0e864c8aa8ac1683af48476d`, 11,5 s, HistGradientBoosting, SHA-256 modèle `90a32749…e93a`. Seuils trouvés identiques à l'analyse ; scores test identiques au tableau de la section 5 (balanced accuracy : 0,7141 au lieu de 0,7437) |
| Compatibilité avec l'Agent QA | `run_qa` actuel fonctionne avec ce modèle mais applique encore 0,5 → Gate FAIL. En simulant un seuil par client (métriques + `compute_fairness(threshold=tableau)`), `evaluate_gate` du membre 3 donne **PASS, 9 règles sur 9** |
| Seuil unique et égalité des chances (13/12/2026) | Question du membre 3 : « seuils par âge OU égalité des chances ? ». Mesure hors-pli sur le train : pour tous les seuils uniques qui respectent F1/precision/recall (0,45 à 0,75), l'écart de recall entre tranches d'âge vaut 0,37 à 0,45 (ex. seuil 0,60 : 60+ 90 %, 30-44 45 %). Avec les seuils par âge : 0,179. L'égalité des chances est donc une **mesure**, pas une alternative : sans seuils par âge, le modèle échoue aussi à cette mesure |
| Méthode sans règle liée à l'âge : ExponentiatedGradient (13/12/2026) | Demandée par le membre 2. Fairlearn, contrainte d'équité pendant l'entraînement (HistGB, `difference_bound=0.05`, 30 itérations), l'âge n'est utilisé qu'à l'entraînement. Hors-pli sur le train uniquement. **Parité démographique** : PR-AUC 0,286, F1 ≤ 0,388, et 0 % des 60+ sélectionnés au seuil 0,5 (écart inversé). **Égalité des chances** : meilleur point au seuil 0,7 → F1 0,407, précision 0,372, rappel 0,449, écart de sélection âge 0,226, écart de rappel 0,106, mais **PR-AUC 0,303 < 0,40** (le modèle mélange des classifieurs : ses scores sont grossiers). Aucune méthode sans règle liée à l'âge ne respecte toutes les règles du Gate |
| Points à décider en équipe | (1) Accepter qu'un seuil dépende explicitement de l'âge (traitement différencié). (2) Adapter `run_qa` du membre 3, qui applique aujourd'hui un seuil unique de 0,5. (3) Garder la parité démographique ou passer à l'égalité des chances (recall par groupe) |
| Statut | ❌ Non retenu (décision D15, 13/12/2026) : expérience documentée dans le rapport ; branche `feature/fairness-thresholds` conservée mais non fusionnée |

#### Étape A-6 — Proposition d'état partagé LangGraph (contrat n°2)

| Champ | Contenu |
|---|---|
| Date | 12/12/2026 |
| Constat | Graphe du membre 2 fusionné (PR #6, `feature/orchestration`) : squelette Gate → Approbation → Release sans agents réels. Noms différents (`dataset_hash`/`model_hash` contre `dataset_sha256`/`model_sha256`) ; `errors` et `trace` sans réducteur |
| Vérifications | LangGraph 1.3.2 installé sur le PC A (`pip check` : OK). Sans réducteur, la 2ᵉ erreur efface la 1ʳᵉ ; avec réducteur et `trace + [...]`, les lignes sont dupliquées |
| Fichier créé | `docs/contracts/pipeline_state.md` : champs, producteurs et lecteurs, `state.py` proposé, routage en cas d'échec, approbation en deux phases, répartition du travail |
| Prototype | Vrais agents Data + Training dans un `StateGraph` avec vrai MinIO : 15,7 s, `model_sha256` `90a32749…` dans l'état final ; fichier absent → arrêt à `data` avec `status=failed` |
| Statut | 🔄 Proposition envoyée au membre 2, en attente de sa réponse |

#### Étape A-7 — Intégration continue (GitHub Actions)

| Champ | Contenu |
|---|---|
| Date | 13/12/2026 |
| Fichier créé | `.github/workflows/ci.yml` |
| Déclencheurs | Chaque PR vers `main`, chaque push sur `main`, lancement manuel |
| Job « Tests Python » | Ubuntu, Python 3.11, `pip install -r requirements.txt`, `pip check`, `pytest` ; cache pip |
| Job « Frontend React » | Node 24, `npm ci`, lint, Vitest, build ; ignoré proprement si `frontend/` est absent de la branche |
| Sécurité | `permissions: contents: read` (le workflow ne peut rien écrire dans le dépôt) ; aucun secret ni serveur MinIO nécessaire |
| Vérification locale | Simulation dans des conteneurs Docker Linux vierges, sur le code de la PR #8 (commit `b830945`, qui contient `main`) : Python 3.11.18, `pip check` OK, **133 passed** ; Node 24.24.0 : lint 0 erreur, **8 tests Vitest passed**, build OK (3 exécutions). Lors de la 1ʳᵉ exécution, un message `errors: [Getter/Setter]` est apparu après le build, sans se reproduire ensuite (codes de sortie 0) : à surveiller au premier passage sur GitHub |
| Premier passage sur GitHub (PR #9, commit `dff0320`) | ✅ « All checks have passed » : Tests Python réussi en 1 min ; Frontend React réussi en 5 s, car `frontend/` n'est pas encore sur `main` (étapes sautées comme prévu). Le job frontend sera réellement exercé quand la PR #8 contiendra le workflow |
| Statut | ✅ CI active sur la PR #9 ; reste la fusion et le premier vrai passage du job frontend |

#### Étape A-8 — Comparaison classique vs agentique (mesures)

| Champ | Contenu |
|---|---|
| Date | 13/12/2026 |
| Fichiers créés | `src/comparison/steps.py` (étape QA + Gate commune), `classic_pipeline.py` (script séquentiel), `agentic_pipeline.py` (graphe LangGraph **temporaire**, contrat n°2), `benchmark.py` (mesure), `tests/test_comparison.py` (3 tests) |
| Méthode | Même code métier pour les deux approches, seule l'orchestration change. 5 exécutions nominales par approche, en alternance ; 3 incidents provoqués (fichier absent, `train.csv` modifié entre Data et Training, MinIO injoignable) ; un dossier de travail par exécution ; vrai dataset et vrai MinIO |
| Tests | 3 nouveaux tests · suite complète sur `main` : 128 passed |
| Résultats | Voir section 5, « Comparaison approche classique vs agentique » |
| Mesure avec le graphe officiel (13/12/2026) | `src/comparison/agentic_pipeline.py` utilise désormais `build_pipeline_graph` (paramètre facultatif `data_agent` pour simuler l'incident). Nominal, médiane (min-max) : classique 9,42 s (9,35-9,76), agentique 9,38 s (9,28-11,28 ; une seule exécution à 11,28 s). Incidents : identiques à la 1ʳᵉ série (plante / arrêt propre + notification ; MinIO 18,46 s / 18,49 s). Code : 44 lignes / 194 lignes (graph + state + nodes, phases 1 et 2). Détail : `artifacts/comparison/20261213T141718Z/` |
| Statut | ✅ Mesure définitive faite avec le graphe officiel |

#### Étape A-9 — Brouillon du rapport final

| Champ | Contenu |
|---|---|
| Date | 13/12/2026 |
| Fichier créé | `docs/rapport/rapport.md` |
| Contenu | Résumé, introduction, état de l'art (11 références à vérifier), architecture, méthodologie et résultats Données / Modèles / Équité, comparaison classique vs agentique, limites, conclusion, reproduction |
| Règle | Tous les chiffres viennent de ce compte rendu ; parties des membres 2 et 3 marquées « 🟡 À compléter » |
| Figures (13/12/2026) | `src/reporting/figures.py` recalcule tout à partir des données : Fig. 1 comparaison des modèles (validation croisée), Fig. 2 sélection par tranche d'âge avant/après, Fig. 3 courbe précision-rappel (test). Valeurs recalculées identiques au compte rendu (ex. PR-AUC HistGB 0,4447 ; sélection 60+ 77,4 % → 34,4 % ; points rappel/précision 0,639/0,358 et 0,508/0,459). Palette validée par script (daltonisme : PASS) ; images relues pour les chevauchements |
| Statut | 🔄 Brouillon ; à compléter par les membres 2 et 3, puis relecture commune |

#### Étape A-10 — Intégration des agents dans le graphe LangGraph

| Champ | Contenu |
|---|---|
| Date | 13/12/2026 |
| Branche | `feature/integration` (à fusionner seulement avec l'accord du membre 2 : nouvelle répartition proposée pour finir le projet le jour même) |
| Fichiers | `src/orchestration/state.py` (état du contrat n°2), `graph.py` (phase 1 `build_pipeline_graph`, phase 2 `build_release_graph` ; `build_graph` conservé), `nodes.py` (QA + Gate, notification d'échec, contrôle d'approbation, release), `run.py` (ligne de commande) ; `src/orchestration/test_graph.py` remplacé par `tests/test_orchestration.py` (7 tests, qui reprennent ses 5 scénarios) |
| Phase 2 | Relit `pipeline_state.json`, `gate_decision.json` et `approval.json`, **recalcule** le SHA-256 du modèle, appelle `verify_approval`, envoie `approval.json` dans MinIO. Release : appelle `src/agents/release_agent.run_release_agent` dès que le membre 2 le livre ; sinon « autorisé » seulement |
| Tests | 7 nouveaux · suite complète : 135 passed |
| Essai réel (vrai dataset, vrai MinIO) | `python -m src.orchestration.run pipeline` → run `20261213T140010Z-42638f` : Data 0,61 s, Training 11,04 s, QA + Gate 0,42 s, **Gate FAIL** (équité, attendu sans les seuils par âge), modèle `bfc0508e…` |
| Statut | ✅ Code prêt et testé ; accord du membre 2 obtenu. Gate FAIL conservé volontairement (D15) |

#### Étape A-11 — Script de démonstration de la soutenance

| Champ | Contenu |
|---|---|
| Date | 13/12/2026 |
| Branche | `feature/integration` |
| Fichier | `docs/demo.md` : préparation, 12 séquences (≈ 11 min), plan B, répartition de la parole |
| Vérifications réelles | `data_validation` : 0 erreur bloquante, 4 avertissements · pipeline phase 1 : Gate FAIL, 8 contrôles sur 9 (équité âge 0,635 > 0,30) · pipeline avec fichier absent : `failed` + `failure.json`, code de sortie 1 · `release --run-id 20261213T140010Z-42638f` : « Aucune approbation pour ce run : déploiement interdit » (PENDING) · `tests/test_orchestration.py` : 7 passed (9 après A-12) |
| Dépendances | Séquence 5 (React) → PR #8 ; séquence 9 (Docker/K8s) → agent Release du membre 2 ; sinon plan B (captures) |
| Statut | ✅ Script prêt ; répétition chronométrée à faire |

#### Étape A-12 — Intégration de l'Agent Release (PR #12) et notification d'échec en phase 2

| Champ | Contenu |
|---|---|
| Date | 13/12/2026 |
| Branche | `feature/integration` (PR #12 du membre 2 fusionnée dedans, commit `34c8483`) |
| Relecture de la PR #12 (membre 1) | `src/agents/release_agent.py` : télécharge depuis MinIO `models/<model_run_id>/model.joblib`, `reports/<run_id>/gate_decision.json` et `approval.json` (mêmes noms que ceux déposés par nos agents), recalcule le SHA-256, vérifie run + modèle + PASS du Gate, puis `verify_approval`. Toute erreur → `failed` / `FAILED`. Suite complète sur sa branche : 135 passed ; aucun conflit |
| Manque corrigé (membre 1) | En phase 2, un échec (contrôle d'approbation ou Release) terminait le graphe sans notification. Ajout de `notify_release_failure` dans `nodes.py` : écrit `failure.json` **sans réécrire** `pipeline_state.json` (sinon le résumé de phase 1 serait écrasé et une nouvelle tentative impossible). Le nœud Release est chronométré dans la trace comme les autres agents |
| Tests | +2 dans `tests/test_orchestration.py` : MinIO injoignable pendant le Release → `failed`, `failure.json` (étape `release`), résumé intact ; résumé de phase 1 absent → `failed`, `failure.json` (étape `approval`). Suite complète : **137 passed** |
| Vérification réelle | `python -m src.orchestration.run release --run-id 20261213T140010Z-42638f` → toujours « Aucune approbation pour ce run : déploiement interdit » (PENDING) |
| Statut | ✅ ; déploiement Docker/Kubernetes effectif encore à brancher par le membre 2 (la trace dit « déploiement non exécuté ») |

#### Étape A-13 — Fusion de l'intégration et run réel dans l'interface

| Champ | Contenu |
|---|---|
| Date | 13/12/2026 |
| Branche | `docs/final` (depuis `main`) |
| Fusion | PR #11 fusionnée dans `main` par le membre 2 (merge commit `bba6da8`), après résolution des conflits avec #8 et #13 (`412c2b3`) ; suite complète : 145 passed |
| Interface sur le run réel | API (`uvicorn src.api.main:app --port 8000`) + React (`npm run dev`) lancés sur le PC A, sans changer de code : l'API lit `artifacts/reports/<run_id>/` où le pipeline écrit. Run `20261213T140010Z-42638f` affiché en GATE_FAIL (« seul un rejet est possible »), F1 0,459, PR-AUC 0,463, `fairness_age_group` 0,6352 en ÉCHEC, 8 règles sur 9 OK |
| Rapport | Fig. 7 et 8 ajoutées en 4.5 (captures du membre 1, à la place du 🟡 du membre 3, car le run réel n'existe que sur le PC A ; membre 3 prévenu) ; légendes des Fig. 4 à 6 corrigées (« données simulées ») |
| Statut | ✅ ; les seuls 🟡 restants du rapport sont ceux du membre 2 (orchestration, stockage, déploiement, limites) |

#### Étape A-14 — Service de prédiction (base du déploiement)

| Champ | Contenu |
|---|---|
| Date | 14/12/2026 |
| Branche | `feature/serving` (depuis `main`) |
| Pourquoi | Rien n'existait pour le déploiement (ni service, ni Dockerfile, ni manifeste). Le service de prédiction est utile quelle que soit la répartition décidée avec le membre 2 pour Docker/K8s |
| Fichiers | `src/serving/app.py` : FastAPI, `GET /health`, `POST /predict` ; lancement `uvicorn src.serving.app:create_app --factory` · `tests/test_serving.py` (7 tests) |
| Garde-fous | SHA-256 du modèle recalculé au démarrage et comparé à `MODEL_SHA256` (empreinte approuvée) : différent ou absent → le service refuse de démarrer, et le modèle (pickle) n'est chargé qu'après ce contrôle · `duration` refusée (fuite) · colonnes manquantes ou inconnues refusées (422) · 1 à 1000 clients par requête |
| Vérification réelle | Modèle `bfc0508e…` servi en local (port 8090, hors Kubernetes : simple essai, pas un déploiement) : `/health` OK ; 2 clients de `test.csv` → probabilités 0,179 et 0,230 ; requête avec `duration` → HTTP 422 ; démarrage avec une mauvaise empreinte → `ModelIntegrityError … démarrage refusé` |
| Tests | Suite complète : 152 passed |
| Statut | ✅ PR #16 fusionnée (`c9e071e`) |

#### Étape A-15 — Reprise de l'API de pilotage du membre 2

| Champ | Contenu |
|---|---|
| Date | 14/12/2026 |
| Branche | `feature/pipeline-api` (depuis `main`) |
| Origine | Passation du membre 2 (archive de son dépôt, PC B). Inspection en lecture seule : sa branche et ses 2 stashs sont déjà dans `main` ou obsolètes (anciens `qa_node.py`/`state.py`) ; seul `src/api/main.py`, jamais poussé, était nouveau. Son `.env` n'a été ni ouvert ni copié |
| Intégration | Son code devient un routeur ajouté (`src/api/pipeline_routes.py`), sans remplacer l'API du membre 3 : `GET /api/health`, `POST /api/pipeline` (phase 1), `GET /api/pipeline/{run_id}`, `POST /api/release/{run_id}` (phase 2). Chemin renommé (`/runs/{id}` → `/api/pipeline/{id}`) pour ne pas se confondre avec `/api/runs/{id}` (QA). Garde-fous conservés : identifiant de run validé, dataset CSV obligatoirement sous `data/raw` |
| Tests | `tests/test_pipeline_api.py` : 8 tests (graphes simulés). Suite complète : 160 passed |
| Vérification réelle | API lancée sur le PC A : `/api/health` OK ; `/api/pipeline/20261213T140010Z-42638f` → `gate_failed`, FAIL, `bfc0508e…` ; `/api/release/…` → « Aucune approbation pour ce run : déploiement interdit » ; dataset hors `data/raw` → 400 ; `/api/runs` (QA) toujours servi |
| Statut | ✅ |

#### Étape A-16 — Déploiement Docker + Kubernetes par l'Agent Release

| Champ | Contenu |
|---|---|
| Date | 14/12/2026 |
| Branche | `feature/deployment` (depuis `main`, décision D16) |
| Fichiers | `docker/serving.Dockerfile`, `requirements-serving.txt`, `.dockerignore` (liste blanche) · `k8s/namespace.yaml`, `k8s/serving.yaml` · `src/release/deploy.py` · `src/agents/release_agent.py` (déploiement si `RELEASE_TARGET=minikube`) · `src/comparison/steps.py` (runs sur données simulées nommés `SIMULATED_…` → « DÉMO » dans l'interface) · `src/data/simulated_dataset.py` |
| Sécurité | Seul l'Agent Release appelle docker/minikube/kubectl, sans shell, contexte `minikube` imposé · pod non root (uid 10001), lecture seule, `capabilities: drop ALL`, pas d'escalade, pas de jeton de compte de service, limites CPU/mémoire, sonde `/health` · le service refuse de démarrer si l'empreinte du modèle diffère |
| Environnement | Docker 29.9.3, minikube v1.39.0 (Kubernetes v1.35.0, pilote docker, runtime containerd), kubectl v1.36.1 |
| Contrôle de l'image | Image 694 Mo ; `docker run --read-only --cap-drop ALL` : `/health` OK, `uid=10001(app)` ; avec `MODEL_SHA256=0000` → `ModelIntegrityError … démarrage refusé` |
| Données simulées | `python -m src.data.simulated_dataset` : 8 000 lignes, 15,3 % de « yes », cible indépendante de l'âge et du statut marital. Pipeline, mêmes seuils : run `20261214T131359Z-271d7a`, Gate PASS (F1 0,427 ; précision 0,311 ; rappel 0,686 ; PR-AUC 0,506 ; parité âge 0,028 ; marital 0,054) |
| Approbation | Par le membre 1 dans l'interface React (« Run sur données SIMULÉES : démonstration du déploiement Kubernetes »), empreinte `6e36c227…` |
| Déploiement réel | `RELEASE_TARGET=minikube python -m src.orchestration.run release --run-id 20261214T131359Z-271d7a` → `released` / `RELEASED`, image `bank-mlops-serving:6e36c2271f6c`, 23,14 s. `kubectl -n bank-mlops get deploy,pods,svc` : Deployment 1/1, pod `Running`, Service ClusterIP. Prédiction via `kubectl port-forward` : 2 clients simulés → 0,576 (oui) et 0,488 (non) |
| Contre-épreuve | Même configuration, run réel `20261213T140010Z-42638f` → « Aucune approbation pour ce run : déploiement interdit » ; l'image déployée reste celle du run simulé |
| Tests | +11 (`tests/test_deploy.py`, `tests/test_simulated_dataset.py`, 3 dans `tests/test_orchestration.py`, dont « modèle rejeté jamais déployé » et « échec de kubectl → arrêt + notification »). Suite complète : 169 passed |
| Statut | ✅ |

#### Étape A-17 — README et vérification des références du rapport

| Champ | Contenu |
|---|---|
| Date | 14/12/2026 |
| Branche | `docs/readme` |
| README | Réécrit pour tout le projet : résultat principal (Gate FAIL, D15), architecture, installation, `.env`, MinIO, phases 1 et 2, déploiement, données simulées, API, tests, CI, structure, limites. Partie interface du membre 3 conservée |
| Références | Les 15 références sont réelles et bien attribuées ; chacune est citée dans le texte. Complétées : auteurs, volumes, pages, DOI du jeu UCI, URL et versions des documentations MLflow et LangGraph. Ajout de [16] Agarwal et al. (ICML 2018), origine d'`ExponentiatedGradient` ; `ThresholdOptimizer` rattaché à Hardt et al. [9]. La remarque sur `duration` est attribuée à la description du jeu de données (UCI), pas à l'article de 2014 |
| Statut | ✅ |

#### Étape A-18 — Test des agents sur un second fichier UCI ; cas d'utilisation

| Champ | Contenu |
|---|---|
| Date | 14/12/2026 |
| Source | Archive officielle UCI (`archive.ics.uci.edu/static/public/222/bank+marketing.zip`), téléchargée et extraite hors du dépôt. Contient `bank-full.csv` (SHA-256 `d1513ec6…`, **identique au nôtre**), `bank.csv`, `bank-additional*.csv` |
| Fichier testé | `bank.csv` : 4 521 clients, même schéma (échantillon de 10 % de `bank-full.csv`, donc pas indépendant), SHA-256 `dc8d576e…`. Validation : 0 erreur bloquante, avertissements `unknown` (job 38, education 187, contact 1 324, poutcome 3 705) |
| Run | `python -m src.orchestration.run pipeline --raw data/raw/bank.csv` → `20261214T134143Z-e25135` : Data 0,40 s, Training 6,48 s (meilleur : random_forest, PR-AUC CV 0,371), QA 0,38 s. Train 3 616 / test 905 (104 « yes ») |
| Gate | **FAIL** : F1 0,375 ; précision 0,375 (OK) ; rappel 0,375 ; PR-AUC 0,359 ; écart de sélection âge 0,728 ; marital 0,077 (OK) ; fuite et régression OK |
| Format différent | `bank-additional-full.csv` (41 188 lignes, 21 colonnes) : Agent Data **ÉCHEC** en 0,12 s, « Colonnes obligatoires manquantes : ['balance', 'day'] » → arrêt + `failure.json`, code de sortie 1 (run d'essai rangé dans `artifacts/_archive/`) |
| Conclusion | Les agents fonctionnent sans modification sur un autre fichier du même format ; avec 10 fois moins de données, le modèle est plus faible et le Gate le refuse |
| Documents | Rapport : section 3.0 « Cas d'utilisation » et paragraphe « Second fichier » en 4.5 ; notes : section 1 bis |
| Statut | ✅ |

#### Étape A-19 — Rapport final et préparation de la soutenance

| Champ | Contenu |
|---|---|
| Date | 14/12/2026 |
| Branche | `docs/report-final`, puis `feature/cahier-des-charges` (même PR que A-20) |
| Rapport | Plus de 🟡 : 2.3 (tableau Airflow / Kubeflow / LangGraph et raisons du choix), 3.6 (MinIO, organisation des objets, identifiants, moindre privilège), limites du stockage et du déploiement, résumé et contributions à jour (déploiement, médianes 9,38 / 9,42 s), conclusion et perspectives, section 8 « Reproduire ». Bloc « brouillon » retiré. Restent à remplir par l'équipe : noms, établissement, enseignant |
| Soutenance | `docs/soutenance_equipe.md` : fil rouge, chiffres communs, répartition de la parole, une fiche par membre (questions probables et réponses), questions transverses, faiblesses à assumer, liens des jeux UCI, check-list |
| Point à signaler à M2 | Ses sections du rapport (2.3, 3.6, limites du déploiement) ont été rédigées par M1 à partir du code, faute de temps : à relire par M2 avant la remise |
| Statut | ✅ |

#### Étape A-20 — Mise en conformité avec le cahier des charges (PDF « Projet 4 »)

| Champ | Contenu |
|---|---|
| Date | 14/12/2026 |
| Branche | `feature/cahier-des-charges` |
| Écarts trouvés en relisant le PDF | (1) pipeline non déclenché par la CI/CD ; (2) règle `no_regression` sans modèle de référence (toujours vraie) ; (3) registre sans commit ni auteur ; (4) ni déploiement progressif ni rollback ; (5) pas de test de robustesse ; (6) pas de push vers un registre d'images ; (7) jeu de données non déposé dans MinIO |
| (3) Provenance | `src/models/provenance.py` : `git_commit`, `code_modified`, `author` (`PIPELINE_AUTHOR`, `GITHUB_ACTOR` ou `git config user.name`), `trained_at` dans `training_result.json` et en tags MLflow |
| (2) Modèle en production | `src/models/registry.py` : l'Agent Release écrit `models/production.json` (+ copie locale) après un déploiement réussi, avec le modèle remplacé dans `previous`. L'Agent QA recharge ce modèle, revérifie son SHA-256 (sinon arrêt) et l'évalue sur le **même** `test.csv` ; `regression.baseline_model_sha256` et `baseline_note` ajoutés au rapport QA (contrat mis à jour, ajout compatible) |
| (5) Robustesse | `src/qa/robustness.py` : bruit gaussien 10 % de l'écart-type sur les numériques, 10 % de catégories inconnues ; graine 42 ; baisse de F1 et PR-AUC. **Mesure seulement, pas une règle du Gate** (D17) |
| (4) Progressif + rollback | `k8s/serving.yaml` : 2 répliques, `RollingUpdate` `maxSurge 1` / `maxUnavailable 0`, `minReadySeconds 5`, `progressDeadlineSeconds 90`, `revisionHistoryLimit 5`. `deploy.py` : `rollout undo` automatique si la nouvelle version n'est pas prête (`RolledBackError`), `rollback()` manuel ; `python -m src.orchestration.run rollback` (registre remis au modèle précédent) |
| (6) Registre d'images | Add-on `registry` de minikube (`localhost:5000` vu du nœud) : `ctr tag` + `ctr push --plain-http`, copie locale retirée, `imagePullPolicy: Always` ; `IMAGE_REGISTRY=` désactive |
| (7) Dépôt MinIO | `python -m src.data.deposit <csv>` → `datasets/incoming/` ; l'Agent Data accepte `--raw s3://datasets/incoming/<fichier>.csv` (bucket et dossier imposés, CSV seulement) |
| (1) CI/CD | `.github/workflows/pipeline.yml` (fusion dans `main` ou manuel) : MinIO jetable aux identifiants générés, jeu UCI téléchargé et SHA-256 vérifié, dépôt dans MinIO, phase 1. `.github/workflows/pipeline-pc-a.yml` (manuel) : runner auto-hébergé sur PC A, phases `pipeline` / `release` / `rollback` ; option `--require-release` (code 3 si rien n'est déployé) |
| Vérifications réelles | **Tests** : 192 passent. **Phase 1 réelle** `20261214T141232Z-b93e0c` : comparée au modèle en production `6e36c227…` sur le même test → pas de régression (F1 +0,102 ; P +0,105 ; R +0,033 ; PR-AUC +0,140) ; robustesse : PR-AUC −0,020 (bruit) / −0,022 (catégories inconnues) ; Gate FAIL (équité âge seule), F1 0,4592 identique au 13/12 ; fiche : commit `27e1174`, `code_modified: true`, auteur `agbodjivewe`. **Dépôt MinIO** : `bank.csv` déposé puis lu par l'Agent Data, run `20261214T141459Z-6dc22f` : **régression du rappel (−0,125) détectée**, Gate FAIL (archivé). **CI répétée en local** avec un MinIO jetable (port 9100) : extraction + SHA-256 OK, dépôt, phase 1 complète, « aucun modèle en production » |
| Vérifications Kubernetes | Redéploiement du run approuvé `20261214T131359Z-271d7a` : 2/2 répliques, `production.json` écrit. **Rollback automatique réel** : version cassée (empreinte attendue fausse) → pod en erreur, `rollout status` échoue après 90 s, `rollout undo`, anciennes répliques toujours servies, `/health` OK avec `6e36c227…` (révision 3). **Registre** : image `localhost:5000/bank-mlops-serving:6e36c2271f6c` poussée, événement « Successfully pulled image » (révision 4). **Rollback manuel** sans modèle précédent : refusé, cluster intact. `release --require-release` sur le run réel : code 3 |
| Incidents | Caractère « ↳ » non affichable par la console Windows (cp1252) → remplacé par « · ». Un redéploiement du même modèle écrasait le vrai « previous » du registre → corrigé et testé |
| Publication | Dépôt destiné à devenir public : historique vérifié (aucun secret, seul `.env.example` factice) ; licence **MIT** ajoutée (`LICENSE`, titulaires : les trois membres) ; jeu UCI non inclus (CC BY 4.0). Avant le passage en public : accord de M2 et M3 (adresses e-mail visibles dans les commits) et approbation obligatoire des workflows de forks (runner auto-hébergé) |
| Statut | ✅ — à relire par M2 (Release, CI/CD) et M3 (QA : comparaison, robustesse) |

#### Étape A-21 — Publication du dépôt et premier pipeline lancé par la CI/CD

| Champ | Contenu |
|---|---|
| Date | 14/12/2026 |
| Branche | `docs/publication` |
| Publication | Dépôt public (D18) ; GitHub reconnaît la licence MIT (API : `visibility: public`, `license: MIT`). Adresse e-mail de M1 passée en privé pour les prochains commits |
| Pipeline par la CI/CD | Workflow « Pipeline MLOps », run `49311423619`, déclenché par la fusion de la #20 dans `main` : **succès**. Étapes : dépendances 40 s, MinIO jetable + buckets 11 s, téléchargement UCI + vérification SHA-256 1 s, dépôt dans MinIO, **pipeline multi-agents 35 s**, rapports joints (`pipeline-reports-1`, 4 064 octets) |
| Non vérifié d'ici | Contenu de la trace (journal réservé aux comptes connectés) : décision attendue Gate FAIL (équité selon l'âge), à lire dans le résumé du job |
| Statut | ✅ |

#### Étape A-22 — Runner auto-hébergé sur PC A : pipeline lancé depuis GitHub

| Champ | Contenu |
|---|---|
| Date | 14/12/2026 |
| Branche | `docs/runner-test` |
| Installation | Runner GitHub v2.338.2 dans `C:\actions-runner` (hors du projet), archive vérifiée par SHA-256 ; nom `AGBODJIVE_AWJ`, étiquettes `self-hosted, Windows, X64, bank-mlops` ; **pas de service Windows** (lancé à la main par `run.cmd`, arrêté après usage). Variable de dépôt `BANK_MLOPS_HOME` = dossier du projet. Workflows de forks soumis à approbation |
| Test | Actions → « Pipeline sur PC A (déploiement) », phase `pipeline`, dataset par défaut, sur `main` `2986aca` : run GitHub `49319300122` **succès** ; job exécuté en 28 s sur PC A |
| Run produit | `20261214T151552Z-849cad` : Data 0,83 s, Training 12,38 s, QA 0,61 s ; comparé au modèle en production `6e36c227…` → pas de régression ; robustesse PR-AUC −0,020 / −0,022 ; Gate **FAIL** (équité selon l'âge), F1 0,4592 (identique aux runs précédents) |
| Traçabilité | Fiche du modèle : `git_commit` `2986aca`, **`code_modified: false`**, auteur `agbodjivewe` (`GITHUB_ACTOR`) : le code exécuté est exactement celui du commit déclencheur |
| Reste à tester par la CI | Phase `release` (sur un nouveau run simulé approuvé) et `rollback`, pendant la répétition |
| Statut | ✅ |

#### Étape A-23 — Rapport final en PDF

| Champ | Contenu |
|---|---|
| Date | 14/12/2026 |
| Branche | `docs/runner-test` |
| En-tête | Université Mundiapolis — Cloud & IA ; Pr. Mohammed AMEKSA (orthographe du sujet) ; M1 Wilfried AGBODJIVE, M2 Freddy ADZABA, M3 Mouhamed DIAGNE |
| Figures | Renumérotées dans l'ordre d'apparition (1 à 8) ; « Fig. N » retiré des titres dessinés dans les images (sinon contradiction avec la légende). Fig. 4 à 6 régénérées par `src.reporting.figures` : valeurs identiques (PR-AUC CV 0,117 / 0,3985 / 0,4418 / 0,4447 ; 60+ : 77,4 % → 34,4 % ; précision 0,3584, rappel 0,6389) |
| PDF | `python -m src.reporting.report_pdf` : Markdown → HTML A4 (page de titre, une section par page, numéros de page) → Microsoft Edge sans fenêtre ; 30 pages, relues page par page en image. Fichier `docs/rapport/rapport.pdf` non versionné (`*.pdf` dans `.gitignore`) |
| Tests | 194 passent (+2 : mise en page du PDF) |
| Statut | ✅ |

#### Étape A-24 — Fiches individuelles de soutenance

| Champ | Contenu |
|---|---|
| Date | 14/12/2026 |
| Branche | `docs/fiches-individuelles` |
| Contenu | `docs/soutenance/fiche_membre1_wilfried.md`, `fiche_membre2_freddy.md`, `fiche_membre3_mouhamed.md` : pitch d'une minute, preuves Git (commits et PR de chacun), travail des autres dans sa partie (D16, D17 : à relire, à ne pas s'attribuer), notions à comprendre, chiffres mesurés, questions probables, pièges |
| Source des chiffres | Uniquement des valeurs déjà mesurées dans ce compte rendu et le rapport (ex. Gate 8 règles sur 9, équité âge 0,635, F1 0,459, robustesse −0,020 / −0,022) |
| PDF | `python -m src.reporting.report_pdf --source <fiche.md> --compact` (nouvelle option : pas de page de titre, sections à la suite) ; 4 pages par fiche, relues en image ; PDF non versionnés |
| Tests | 195 passent (+1 : mode compact) |
| Statut | ✅ — chaque membre relit sa fiche et corrige ce qui ne correspond pas à son souvenir |

#### Étape A-25 — Retrait des documents écrits de GitHub (D19)

| Champ | Contenu |
|---|---|
| Date | 14/12/2026 |
| Branche | `docs/retrait-documents` |
| Fichiers retirés de l'index Git (conservés sur le PC A) | `docs/rapport/` (rapport.md + 8 figures), `docs/soutenance/` (3 fiches), `docs/notes_soutenance.md`, `docs/soutenance_equipe.md` |
| Modifications | `.gitignore` (nouvelle section D19) ; README sans lien vers le rapport ; test du PDF du rapport ignoré si le fichier est absent |
| Attention | Après le `git pull`, Git **supprime** ces fichiers sur les autres PC : M2 et M3 doivent les copier ailleurs avant de tirer, ou les recevoir hors de Git |
| Limite | Les anciennes versions restent visibles dans l'historique public |
| Statut | ✅ |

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
| Statut | ✅ Réalisé, fusion dans `main` en attente (PR #8 ouverte) |

#### Étape C-5 — Frontend React

| Champ | Contenu |
|---|---|
| Date | 11/12/2026 au 12/12/2026 |
| Objectif | Interface de supervision : liste des runs, détail d'un run, formulaire Approuver / Rejeter |
| Fichiers créés / modifiés | `frontend/` (Vite, React, TypeScript : `App.tsx`, `RunDetail.tsx`, `RunDetail.css`, `api.ts`, `format.ts`, `types.ts`), `src/dashboard/demo.py` (quatrième run de démonstration `demo-en-attente`) |
| Commandes exécutées | `npm run build`, `npm run lint`, `npm run dev` avec l'API lancée |
| Résultat obtenu | Build réussi (21 modules), lint : 0 avertissement, 0 erreur. Liste et détail vérifiés à l'écran sur les runs de démonstration (données simulées). Boutons vérifiés : Approuver grisé sur un run refusé par le gate, Rejeter exige un nom et un commentaire. Approbation enregistrée depuis le formulaire sur `demo-en-attente` : `approval.json` avec `verdict: APPROVED` et le SHA-256 propre au modèle de ce run |
| Statut | ✅ Réalisé, fusion dans `main` en attente (PR #8 ouverte) |

#### Étape C-6 — Tests du frontend

| Champ | Contenu |
|---|---|
| Date | 12/12/2026 |
| Objectif | Tester le formulaire : Approuver désactivé hors EN_ATTENTE, bandeau de démonstration, commentaire exigé pour un rejet, contenu de l'envoi, erreur du serveur |
| Fichiers créés / modifiés | `frontend/src/RunDetail.test.tsx`, `frontend/src/test-setup.ts`, `frontend/vite.config.ts`, `frontend/package.json`, `frontend/package-lock.json` |
| Commandes exécutées | `npm install --save-dev vitest jsdom @testing-library/react @testing-library/jest-dom @testing-library/user-event`, `npm test` |
| Résultat obtenu | 8 tests passent (Vitest 5.1.2, jsdom, React Testing Library) ; le build et le lint restent propres |
| Statut | ✅ Réalisé, fusion dans `main` en attente (PR #8 ouverte) |

#### Étape C-7 — README

| Champ | Contenu |
|---|---|
| Date | 12/12/2026 |
| Objectif | Documenter comment lancer l'interface et l'API |
| Fichiers créés / modifiés | `README.md` |
| Commandes exécutées | Les commandes décrites sont celles exécutées aux étapes C-4 à C-6 |
| Résultat obtenu | Section « Lancer l'interface de supervision » ajoutée : prérequis, démonstration, API, frontend, routes, configuration, tests, limites |
| Statut | ✅ Réalisé, fusion dans `main` en attente (PR #8 ouverte) |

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

Essai A-4.4 du 12/12/2026 : même modèle (HistGradientBoosting, `class_weight="balanced"`, seed 42) réentraîné sur `train.csv`, seuils par tranche d'âge choisis en validation croisée sur le train, évaluation unique sur `test.csv` (9 043 lignes) :

| Mesure sur `test.csv` | Seuil unique 0,5 | Seuils par âge (0,65 / 0,60 / 0,575 / 0,825) | Seuil du Gate |
|---|---|---|---|
| F1 | 0,4592 | 0,4818 | ≥ 0,40 ✅ |
| Precision | 0,3584 | 0,4586 | ≥ 0,30 ✅ |
| Recall | 0,6389 | 0,5076 | ≥ 0,40 ✅ |
| PR-AUC (ne dépend pas du seuil) | 0,4626 | 0,4626 | ≥ 0,40 ✅ |
| Écart de sélection, âge | 0,635 | **0,239** | ≤ 0,30 ✅ |
| Écart de sélection, `marital` | 0,169 | 0,094 | ≤ 0,30 ✅ |
| Écart de recall, âge (égalité des chances, non contrôlé par le Gate) | 0,391 | 0,157 | — |
| Taux sélectionnés <30 / 30-44 / 45-59 / 60+ | 42,4 / 16,6 / 13,9 / 77,4 % | 23,4 / 10,7 / 10,5 / 34,4 % | — |
| Recall <30 / 30-44 / 45-59 / 60+ | 78,2 / 55,6 / 56,9 / 94,6 % | 62,0 / 46,3 / 49,5 / 55,4 % | — |

Tailles des groupes dans le test : <30 : 1 003 · 30-44 : 4 823 · 45-59 : 2 880 · 60+ : 337 (aucun groupe trop petit).

### Décision du Quality Gate

| pipeline_run_id | Modèle (sha256) | Décision PASS/FAIL | Règles en échec | Date |
|---|---|---|---|---|
| Essai local (pas d'exécution du pipeline) | `26583749…a110` | FAIL | `fairness_age_group` : 0,635 > 0,30 (8 règles sur 9 respectées) | 07/12/2026 |
| Essai A-4.4 (calcul manuel des règles, pas encore via `run_qa`) | non enregistré | PASS attendu | Aucune : F1, precision, recall, PR-AUC et les 2 écarts d'équité respectent les seuils | 12/12/2026 |

### Approbation humaine

| pipeline_run_id | model_sha256 | Décision (Approve/Reject) | Approbateur | Motif | Date/heure |
|---|---|---|---|---|---|
| | | | | | |

### Comparaison approche classique vs agentique

| Critère | Classique (script séquentiel) | Agentique (LangGraph) |
|---|---|---|
| Temps d'exécution total (nominal, 5 exécutions, médiane, graphe officiel) | 9,42 s (9,35 à 9,76) | 9,38 s (9,28 à 11,28) : pas d'écart mesurable, le coût de LangGraph est négligeable devant l'entraînement (~8,6 s). 1ʳᵉ série (graphe provisoire) : 9,55 s / 9,47 s |
| Traçabilité des décisions | Quelques `print` ; en cas d'échec, seulement l'exception Python. L'étape en cause se devine d'après le dernier message affiché | État final structuré : `status`, `current_step`, `errors` attribués à un agent, `trace` avec la durée de chaque agent (ex. Data 0,55 s, Training 8,56 s, QA + Gate 0,34 s) |
| Gestion des échecs (fichier absent, `train.csv` modifié, MinIO injoignable) | Les 3 incidents sont détectés, mais le script **plante** (exception non gérée) ; aucune notification | Les 3 incidents sont détectés au même endroit ; arrêt **propre** (`status=failed`), étape identifiée, `failure.json` écrit (notification) |
| Contrôle des permissions | Un seul processus qui détient tous les accès | Non mesuré : dans notre version, les agents utilisent encore le même compte MinIO. Le découpage en agents rend possible un compte par agent (travail sécurité du membre 2) |
| Effort de maintenance | 44 lignes de code d'orchestration (phase 1) | 194 lignes (graphe officiel, phases 1 et 2 avec approbation et release) ; ajouter une étape = 1 nœud + 1 arête, sans toucher aux autres |
| Observations | MinIO injoignable : 18,5 s d'attente (nouvelles tentatives du client MinIO) avant l'échec, dans les **deux** approches. Piste : vérifier MinIO au démarrage pour échouer tout de suite | Mesures avec un graphe temporaire (`src/comparison/agentic_pipeline.py`) ; à refaire avec le graphe officiel du membre 2. Gate FAIL dans tous les essais nominaux (équité, seuils par âge pas encore dans `main`) |

Détail : `artifacts/comparison/20261213T113244Z/` (`results.json`, `summary.md`), commande `python -m src.comparison.benchmark --repeats 5`, PC A, 13/12/2026.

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
| D13 | 12/12/2026 | NON RETENU (voir D15) — proposition : seuil de décision par tranche d'âge, choisi sur le train (hors-pli) pour respecter la règle d'équité du Gate | Relever le seuil du Gate ; seuil unique ; retirer `age` ; `ThresholdOptimizer` | Seule piste qui respecte toutes les règles sans les modifier ; contexte de prospection (pas de refus de service) ; prix : recall 0,639 → 0,508 | Équipe (non retenu, D15) |
| D14 | 12/12/2026 | Le professeur a donné son accord pour l'interface React ; le code Streamlit est retiré de `main` (PR #4). `streamlit==1.40.1` reste dans `requirements.txt`, marqué temporaire | Conserver Streamlit tant que React n'est pas validé (D12) | Accord du professeur pour React, communiqué par M3. Le retrait de la dépendance dans `requirements.txt`, fichier partagé, reste à décider par l'équipe | Équipe |
| D15 | 13/12/2026 | **Option B** : aucune correction d'équité retenue ; le modèle reste refusé par le Quality Gate ; les expériences (seuils par âge, ExponentiatedGradient, ThresholdOptimizer, retrait de `age`, seuil unique) sont présentées dans le rapport | A : seuils par âge (D13) | Membre 2 : règle de décision dépendant directement de l'âge, baisse du recall (0,639 → 0,508), aucune méthode sans âge n'atteint la PR-AUC de 0,40. Pas d'unanimité pour A (M1 et M3 favorables) → option prudente. `run_qa` n'est pas modifié ; la PR brouillon `feature/fairness-thresholds` n'est pas fusionnée | Équipe |
| D16 | 14/12/2026 | Le déploiement Docker/Kubernetes, non commencé, est repris par M1 sur le PC A ; M2 garde ses sections du rapport et présentera le déploiement à la soutenance. M2 et M3 étant indisponibles, les PR sont fusionnées par M1 dès que la CI est verte, avec relecture par les pairs après fusion | Attendre M2 ; supprimer le déploiement du périmètre | Passation écrite de M2 (état d'avancement du 14/12, « à reprendre ») ; le déploiement est exigé par le sujet ; rendu imminent. Les PR restent obligatoires (pas de push sur `main`) | M1, sur passation de M2 |
| D17 | 14/12/2026 | Mise en conformité avec le PDF (A-20) réalisée par M1, y compris dans les domaines de M2 (Release, CI/CD) et M3 (QA). La robustesse est **mesurée** mais n'est **pas** une règle du Gate ; aucun seuil existant n'est modifié. Le déploiement depuis la CI passe par un runner auto-hébergé sur PC A, déclenché à la main | Laisser ces points en « limites » ; ajouter une règle de robustesse ; tout exécuter sur les machines de GitHub | Le PDF les exige (livrables : « pipeline déclenché par la CI/CD », comparaison au modèle en production, rollback, push registre). Modifier les critères du Gate demande l'accord de l'équipe. GitHub n'a pas accès au cluster ni à l'approbation de PC A | M1 ; à valider par M2 et M3 |
| D18 | 14/12/2026 | Dépôt GitHub rendu **public**, sous licence MIT | Rester privé | Historique vérifié : aucun secret (seul `.env.example` factice), aucune donnée ni modèle. Accord de M2 et M3, dont les adresses e-mail figurent dans les anciens commits (non réécrits : pas de `push --force`). Workflows de forks soumis à approbation (runner auto-hébergé) | Équipe |
| D19 | 14/12/2026 | Documents écrits du rendu retirés de GitHub : `docs/rapport/` (rapport et figures), `docs/soutenance/`, `notes_soutenance.md`, `soutenance_equipe.md`. Ignorés par Git, gardés sur les PC | Repasser le dépôt en privé ; réécrire l'historique | Demande de M1. **Limite assumée** : les versions déjà poussées restent lisibles dans l'historique public (anciens commits, PR fermées) ; pas de réécriture ni de `push --force`. Le rapport circule hors de Git entre les membres. Le test du PDF sur le vrai rapport est ignoré quand le fichier est absent (CI) | M1 |
| D20 | | | | | |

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
| #2 | `feature/data-validation` → `main` | Agent Data (SHA-256, doublons, nettoyage, split stratifié, métadonnées) + Agent Training (4 modèles, MLflow, `training_result.json`) ; 121 tests passent avec `main` | Membre 2 | ☐ (pas encore de CI) | 11/12/2026 (merge commit `4dd2a00`) |
| #3 | `feature/minio-setup` → `main` | `docker-compose.yml` (MinIO), `.env.example`, `src/storage/init_buckets.py`, règles `.gitignore` | | ☐ | 07/12/2026 |
| #4 | `feature/qa-dashboard` → `main` | Agent QA, Quality Gate (YAML), équité, approbation liée au SHA-256 ; Streamlit retiré ; versions alignées sur `requirements.txt` (fairlearn 0.14.0, pyyaml 6.0.4) | Membre 1 : modifications demandées, puis approuvée (99 tests passent avec `main`) | ☐ (pas encore de CI) | 11/12/2026 (squash, commit `d3adcff`) |
| #5 | `feature/minio-client` → `main` | Client MinIO : `upload_file`, `download_file`, `object_exists` (`src/storage/minio_client.py`) | | ☐ | ____/____/____ |
| #6 | `feature/orchestration` → `main` | Graphe LangGraph : Gate → Approbation → autorisation de Release (squelette, sans agents réels) ; `langgraph==1.3.2` | | ☐ (pas encore de CI) | 12/12/2026 (merge commit `72c90ed`) |
| #7 | `feature/data-validation` → `main` | Agents Data et Training (nœuds LangGraph, testés avec MinIO), analyse d'équité A-4.4, contrat n°2 `pipeline_state.md` | | ☐ (pas encore de CI) | 12/12/2026 (merge commit `51aed0b`) |
| #8 | `feature/react-frontend` → `main` | Interface React + API FastAPI (approbation humaine), 8 tests API + 8 tests Vitest | Membre 1 : approuvée (133 tests Python, build, lint, essai réel de l'API) | ✅ 2/2 | 13/12/2026 (squash, commit `8dd988f`) |
| #9 | `feature/ci` → `main` | GitHub Actions : tests Python + frontend React, `permissions: contents: read` | | ✅ 2/2 | 13/12/2026 (squash, commit `8f34786`) |
| #10 | `feature/comparison` → `main` | Comparaison classique vs agentique, brouillon du rapport, figures | | ✅ | 13/12/2026 (merge commit `854677f`, par le membre 2) |
| #11 | `feature/integration` → `main` | Graphe LangGraph officiel avec les vrais agents (2 phases), D15, script de démo, Agent Release ; `main` fusionné dedans (conflits résolus, commit `412c2b3`) : 145 tests | Membre 2 : approuvée | ✅ 2/2 | 13/12/2026 (merge commit `bba6da8`, par le membre 2) |
| #12 | `feature/release-agent` → `feature/integration` | Agent Release (vérification SHA-256 + Gate + approbation) | Membre 1 : approuvée (135 tests) | ✅ 2/2 | 13/12/2026 (merge commit `34c8483`) |
| #13 | `feature/rapport-membre3` → `main` | Rapport : sections du membre 3 (2.6, 3.4, 4.5, 6), références 12 à 15, captures de l'interface (Fig. 4 à 6) | Membre 1 : modifications demandées (mise en page des figures, mention « données simulées ») ; corrigées par M1 dans la #11 | ✅ 2/2 | 13/12/2026 (squash, commit `c70d74e`) |
| #14 | `docs/final` → `main` | Captures de l'interface sur le run réel (Fig. 7 et 8, section 4.5), fusion de la #11 notée, étape A-13 | Membre 3 : approuvée | ✅ 2/2 | 13/12/2026 (squash, commit `0812912`) |
| #15 | `docs/demo-ui` → `main` | Script de démo : séquence 5 (interface), préparation | | ✅ 2/2 | 13/12/2026 (squash, `356178b`) |
| #16 | `feature/serving` → `main` | Service de prédiction (vérification du SHA-256 au démarrage) | Relecture après fusion (D16) | ✅ 2/2 | 14/12/2026 (squash, `c9e071e`) |
| #17 | `feature/pipeline-api` → `main` | API de pilotage du pipeline (reprise du travail du membre 2) | Relecture après fusion (D16) | ✅ 2/2 | 14/12/2026 (squash, `30869e3`) |
| #18 | `feature/deployment` → `main` | Déploiement Docker + Kubernetes par l'Agent Release, données simulées | Relecture après fusion (D16) | ✅ 2/2 | 14/12/2026 (squash, `f842d56`) |
| #19 | `docs/readme` → `main` | README réécrit pour tout le pipeline ; PR #15 à #18 notées | Relecture après fusion (D16) | ✅ 2/2 | 14/12/2026 (squash, `27e1174`) |
| #20 | `feature/cahier-des-charges` → `main` | Rapport final, guide de soutenance (A-19) ; conformité au PDF : CI/CD qui lance le pipeline, modèle en production, robustesse, provenance, registre d'images, déploiement progressif, rollback, dépôt MinIO (A-20) | À relire par M2 et M3 (D17) | ✅ | 14/12/2026 (squash, `a0ed211`) |
| #21 | `docs/license` → `main` | Licence MIT (`LICENSE`), section « Licence » du README ; commit resté hors de la #20, fusionnée avant son push | | ✅ | 14/12/2026 (squash, `fb6e492`) |
| #22 | `docs/publication` → `main` | Passage en public (D18), premier run réel du workflow « Pipeline MLOps » (A-21) | | ✅ | 14/12/2026 (squash, `2986aca`) |
| #23 | `docs/runner-test` → `main` | Premier pipeline lancé depuis GitHub sur PC A via le runner auto-hébergé (A-22) ; rapport final en PDF (A-23) | | ✅ | 14/12/2026 (squash, `4cc21bc`) |
| #24 | `docs/fiches-individuelles` → `main` | Fiches individuelles de soutenance, option `--compact` du générateur PDF (A-24) | | ✅ | 14/12/2026 (squash, `d0f18e7`) |
| #__ | `docs/retrait-documents` → `main` | Documents écrits retirés de GitHub (D19, A-25) | | ☐ | |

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
- La robustesse est mesurée mais n'est pas une règle du Gate (D17). Le modèle en production est le modèle simulé : la comparaison sur données réelles démontre le mécanisme.
- Registre d'images interne à minikube, en HTTP, sans authentification ; registre du modèle en production limité à un niveau d'historique.
- Runner auto-hébergé sur PC A : du code venu de GitHub s'y exécute ; ne le démarrer que pendant la démonstration.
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
