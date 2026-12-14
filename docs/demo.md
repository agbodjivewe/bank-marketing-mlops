# Script de démonstration — soutenance

Durée visée : **10 à 12 minutes**. Toutes les sorties citées ici ont été obtenues réellement sur le PC A le 13/12/2026. Si une sortie diffère le jour J (identifiant de run, durées), on montre la vraie, **on ne lit pas celle-ci**.

Légende : 🟢 prêt et vérifié · 🟡 dépend d'un travail pas encore fusionné (à confirmer la veille) · M1 / M2 / M3 = membre qui parle.

---

## 0. Préparation (30 min avant, sur le PC qui projette)

Dans PowerShell, à la racine du projet, environnement activé (`.venv\Scripts\Activate.ps1`).

| # | Action | Commande / vérification | État |
|---|---|---|---|
| 1 | Docker Desktop lancé, MinIO démarré | `docker compose up -d` puis `docker ps` → conteneur `bank-mlops-minio` « Up » | 🟢 |
| 2 | Buckets présents | `python -m src.storage.init_buckets` (sans risque si déjà créés) | 🟢 |
| 3 | `.env` présent | **Ne jamais l'ouvrir à l'écran** (identifiants MinIO) | 🟢 |
| 4 | Dataset en place | `data\raw\bank-full.csv` | 🟢 |
| 5 | Un run complet déjà fait (filet de sécurité) | `python -m src.orchestration.run pipeline` → noter le `pipeline_run_id` | 🟢 |
| 6 | MLflow | Terminal dédié : `python -m mlflow ui --backend-store-uri ./mlruns --port 5000` | 🟢 |
| 7 | API + interface React | Runs de démonstration : `python -m src.dashboard.demo` (crée seulement ceux qui manquent) · Terminal 1 : `python -m uvicorn src.api.main:app --port 8000` · Terminal 2 : `cd frontend; npm install; npm run dev` | 🟢 |
| 8 | Kubernetes | Docker Desktop lancé, puis `minikube start` et `minikube addons enable registry` ; vérifier `kubectl --context minikube get nodes` → `Ready`. Préparer un run simulé PASS **non approuvé** : `python -m src.data.simulated_dataset` puis `python -m src.orchestration.run pipeline --raw data/raw/simulated_bank.csv` (noter son identifiant) | 🟢 |
| 8 bis | Runner GitHub (CI/CD) | Dans `C:\actions-runner` : `.\run.cmd` → « Listening for Jobs ». Variable de dépôt `BANK_MLOPS_HOME` = chemin du projet. Le dossier du projet doit être sur `main` à jour | 🟢 |
| 9 | Onglets ouverts | MinIO `http://localhost:9001` · MLflow `http://localhost:5000` · React `http://localhost:5173` · GitHub (onglet *Actions* et liste des PR) · `docs/rapport/figures/fig2_equite_age.png` | — |
| 10 | Terminal lisible | Police agrandie (Ctrl + molette), fenêtre plein écran | — |

---

## 1. Introduction et architecture — 1 min — M1

> « Notre sujet : prédire si un client souscrit un dépôt à terme (dataset Bank Marketing UCI). Mais le vrai sujet, c'est le **pipeline** : chaque étape est un agent, avec un rôle et des droits limités, orchestrés par LangGraph. Un modèle ne peut partir en production que si un Quality Gate déclaratif l'accepte **et** qu'un humain approuve ce modèle précis, identifié par son empreinte SHA-256. »

Montrer le schéma d'architecture du rapport : Data → Training → QA + Gate → Approbation humaine → Release, plus MinIO, MLflow, React et la CI.

---

## 2. Agent Data — 1 min — M1 🟢

```powershell
python -m src.data.data_validation --separator ";"
```

Résultat attendu : **0 erreur bloquante, 4 avertissements**. Ce sont les valeurs `unknown` de job (288), education (1857), contact (13020) et poutcome (36959).

> « Les avertissements sont signalés mais ne bloquent pas : `unknown` est une vraie modalité du dataset. La colonne `duration` est retirée, car elle n'est connue qu'après l'appel : la garder serait une fuite de données. Le découpage 80/20 est stratifié avec une graine fixe, et chaque fichier est versionné par SHA-256. »

---

## 3. Pipeline complet, phase 1 — 2 min — M1 (moment fort) 🟢

```powershell
python -m src.orchestration.run pipeline
```

Durée : environ 12 s. Pendant l'exécution :

> « LangGraph enchaîne trois agents. Chacun ne renvoie que ce qu'il a produit, et le graphe décide de la suite selon le statut. »

Trace réelle obtenue (run `20261213T140010Z-42638f`) :
- Data 0,61 s → Training 11,04 s → QA + Gate 0,42 s
- **Gate FAIL**, statut final `gate_failed`, modèle `bfc0508e…`

Détail des contrôles (`artifacts\reports\<run_id>\gate_decision.json`) : **8 sur 9 passent**.

| Contrôle | Valeur | Seuil | Résultat |
|---|---|---|---|
| F1 | 0,459 | ≥ 0,40 | ✅ |
| Précision | 0,358 | ≥ 0,30 | ✅ |
| Rappel | 0,639 | ≥ 0,40 | ✅ |
| PR-AUC | 0,463 | ≥ 0,40 | ✅ |
| Pas de fuite, pas de régression | — | — | ✅ |
| Équité situation maritale (écart de parité) | 0,169 | ≤ 0,30 | ✅ |
| **Équité par âge (écart de parité)** | **0,635** | ≤ 0,30 | ❌ |

> « Le modèle est bon sur les métriques, mais il est inéquitable selon l'âge. Le Gate le refuse donc, et c'est le comportement voulu. »

---

## 4. Traçabilité : MinIO et MLflow — 1 min — M2 / M1 🟢

- **MinIO** (`localhost:9001`) : bucket `datasets` (train/test + `metadata.json` avec les SHA-256), bucket `models`, et bucket `reports/<run_id>/` (`qa_report.json`, `gate_decision.json`, `pipeline_state.json`). M2 explique les comptes séparés s'ils sont livrés 🟡.
- **MLflow** (`localhost:5000`) : expérience du projet, run d'entraînement avec ses paramètres, ses métriques en validation croisée et le modèle enregistré.

> « On peut toujours répondre à la question : quel modèle, entraîné sur quelles données, évalué comment, décidé par qui. »

---

## 5. Interface React — 1 min 30 — M3 🟢

1. Liste des runs : le run réel (GATE_FAIL) à côté des runs marqués DÉMO.
2. Ouvrir le run réel : bandeau « Refusé par le Quality Gate : seul un rejet est possible », règle `fairness_age_group` en ÉCHEC (0,635), **bouton Approuver grisé**. Les règles sont appliquées par le serveur : même une requête envoyée sans l'interface reçoit une erreur 400.
3. Ouvrir `demo-en-attente` (données simulées, Gate PASS) : remplir le nom et le commentaire, puis **Approuver**. Montrer la décision enregistrée avec l'empreinte SHA-256 du modèle.

⚠️ **Ne jamais cliquer sur « Rejeter » sur le run réel**, ni pendant la démo ni en répétition : une décision est définitive (409 ensuite), et la séquence 8a afficherait « rejeté » au lieu de « aucune approbation ». Après une répétition, pour retrouver `demo-en-attente` en attente : déplacer son dossier hors de `artifacts/reports/`, puis relancer `python -m src.dashboard.demo`.

> Plan B : Fig. 4 à 8 du rapport.

---

## 6. Décision d'équité D15 — 1 min — M1 🟢

Montrer la figure `docs/rapport/figures/fig2_equite_age.png`.

> « Nous avons testé cinq corrections : un seuil unique, des seuils par âge et ExponentiatedGradient sous deux contraintes. Les seuils par âge passaient le Gate (écart de parité 0,239), mais traiter les clients différemment selon leur âge pose un problème de légitimité. Les autres méthodes faisaient chuter la PR-AUC sous 0,40. L'équipe a décidé (D15) de **ne retenir aucune correction** : le modèle reste bloqué. Un pipeline MLOps ne doit pas pousser un modèle à tout prix. »

Point clé si le jury demande : toutes les décisions ont été prises en validation croisée sur `train.csv`. **Le jeu de test n'a jamais servi à choisir.**

---

## 7. Incident : l'agent échoue, le pipeline s'arrête et notifie — 1 min — M2 🟢

```powershell
python -m src.orchestration.run pipeline --raw data/raw/absent.csv
```

Résultat réel :
- trace « Agent Data : ÉCHEC »
- `status: failed`, `current_step: data`
- notification écrite dans `artifacts\reports\<run_id>\failure.json`
- code de sortie 1

> « Aucun agent suivant n'est lancé. L'erreur, l'étape et la trace sont conservées. Dans le script classique, la même panne donne une exception Python brute, sans notification. »

---

## 8. Approbation et Release : les garde-fous — 1 min 30 — M2 🟢

**a) Release sur le vrai modèle (refusé au Gate) :**

```powershell
python -m src.orchestration.run release --run-id 20261213T140010Z-42638f
```

Remplacer l'identifiant par celui du jour. Résultat réel : « Aucune approbation pour ce run : déploiement interdit », avec `approval_status: PENDING`. **Rien n'est déployé.**

**b) Preuve des scénarios d'approbation par les tests :**

```powershell
python -m pytest tests/test_orchestration.py -v
```

Résultat réel : **9 passed**. À commenter :
- approbation valide → l'Agent Release (membre 2) retélécharge le modèle depuis MinIO, recalcule son SHA-256, revérifie le Gate et l'approbation → release autorisée
- approbation refusée → arrêt
- **modèle remplacé après approbation → refusé** (le SHA-256 est recalculé et ne correspond plus)
- Gate FAIL → impossible à approuver
- MinIO injoignable pendant le Release → `failed` + `failure.json`, comme en phase 1

> « Ces scénarios sont prouvés par des tests, parce qu'aucun vrai modèle conforme n'existe à approuver (D15). Fabriquer une fausse approbation devant vous serait contraire à notre règle. »

---

## 9. Release Docker / Kubernetes — 1 min 30 — M2 🟢

1. Dans l'interface, approuver le run **simulé** préparé (marqué DÉMO), avec un commentaire « données simulées ».
2. Lancer la phase 2 avec le déploiement activé :

```powershell
$env:RELEASE_TARGET = "minikube"
python -m src.orchestration.run release --run-id <run simulé>
```

Variante CI/CD (à privilégier si le runner tourne) : onglet *Actions* → « Pipeline sur PC A (déploiement) » → *Run workflow* → phase `release`, `run_id` du run simulé.

Résultat réel (14/12/2026, run `20261214T131359Z-271d7a`) : trace « image localhost:5000/bank-mlops-serving:6e36c2271f6c déployée progressivement sur Kubernetes (… 2 répliques prêtes) », puis « registre mis à jour (models/production.json) », `status: released`.

3. Montrer le cluster : `kubectl --context minikube -n bank-mlops get deploy,pods,svc` → `2/2`, puis `kubectl --context minikube -n bank-mlops rollout history deployment/bank-mlops-serving` (une révision par déploiement, avec l'image du registre).
3 bis. Rollback manuel : `python -m src.orchestration.run rollback` → le modèle précédent est rétabli dans le cluster puis dans le registre (`artifacts\models\production.json`). Sans modèle précédent, il est refusé.
4. Montrer le refus sur le vrai modèle, **avec le déploiement toujours activé** : `python -m src.orchestration.run release --run-id 20261213T140010Z-42638f` → « Aucune approbation pour ce run : déploiement interdit ».

> « Seul l'Agent Release touche Kubernetes, et seulement après Gate PASS, approbation humaine et empreinte vérifiée. L'image passe par un registre, les deux répliques sont remplacées une à une, et si la nouvelle version ne démarre pas, l'agent revient seul à l'ancienne : nous l'avons testé avec une version volontairement cassée. Le pod revérifie lui-même l'empreinte au démarrage. Ce qui tourne ici est un modèle entraîné sur des **données simulées** : notre vrai modèle, lui, est bloqué par le Gate. »

---

## 10. Classique vs agentique — 1 min — M1 🟢

Ouvrir `artifacts\comparison\20261213T141718Z\summary.md`, ou la section 5 du rapport.

| | Classique | Agentique (LangGraph) |
|---|---|---|
| Temps médian (5 exécutions) | 9,42 s | 9,38 s |
| Fichier absent / données modifiées / MinIO injoignable | exception non gérée, aucune notification | `status=failed`, étape identifiée, notification |
| Lignes d'orchestration | 44 | 194 (dont approbation et release, absentes du classique) |

> « Le surcoût en temps est négligeable. Le gain porte sur la sûreté : arrêt propre, trace et notification. Le coût est davantage de code. »

---

## 11. CI/CD GitHub — 30 s — M3 🟢

Onglet *Actions* :
- `CI` : checks verts sur les PR (tests Python, `pip check`, frontend), permissions en lecture seule ;
- `Pipeline MLOps` : à chaque fusion dans `main`, GitHub démarre un MinIO jetable, télécharge le jeu UCI (SHA-256 vérifié), le dépose dans MinIO et lance la phase 1 ; ouvrir le résumé du dernier job (trace des agents, décision du Gate) ;
- `Pipeline sur PC A` : le même pipeline jusqu'au déploiement, lancé à la main (séquence 9).

> « Le pipeline est déclenché par la CI/CD, comme le demande le sujet. Sur les machines de GitHub, il s'arrête au Gate, car l'approbation et le cluster sont sur notre PC. »

---

## 12. Conclusion — 30 s — M1

> « Un pipeline MLOps ne garantit pas qu'un bon modèle existe ; il garantit qu'un modèle non conforme ne part pas en production. C'est exactement ce que vous venez de voir. »

---

## Plan B (à préparer la veille)

| Problème le jour J | Solution |
|---|---|
| Docker ou MinIO ne démarre pas | Captures de la console MinIO. Le run pré-exécuté et ses fichiers locaux dans `artifacts\reports\` |
| Pipeline trop lent ou bloqué | Montrer la sortie du run pré-exécuté (étape 0.5) |
| MLflow ne s'ouvre pas | Captures de l'interface MLflow |
| React / API indisponibles | Captures du membre 3 (GATE_FAIL, approbation refusée, run simulé approuvé) |
| Pas de réseau (GitHub) | Captures des checks verts |

Toutes les captures sont rangées dans un dossier `captures/` hors du dépôt, ou en annexe du rapport.

## Répartition de la parole

| Membre | Parties | Durée approx. |
|---|---|---|
| M1 (Data / ML) | 1, 2, 3, 4 (MLflow), 6, 10, 12 | ≈ 6 min |
| M2 (Infra / orchestration / Release) | 4 (MinIO), 7, 8, 9 | ≈ 3 min 30 |
| M3 (QA / Gate / interface) | 5, 11 + questions sur le Gate | ≈ 2 min |

## Répétition

Faire au moins **une répétition complète chronométrée** sur le PC qui projettera, avec les commandes exactes de ce document.
