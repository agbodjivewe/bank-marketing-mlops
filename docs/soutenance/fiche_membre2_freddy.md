# Fiche individuelle — Freddy ADZABA (membre 2)

**Infrastructure, stockage, orchestration, Release — Projet 4, pipeline MLOps multi-agents**

| | |
|---|---|
| Rôle prévu | Membre 2 : Docker, MinIO, orchestration LangGraph, Agent Release, Kubernetes |
| Rôle réellement tenu | MinIO et son client, premier graphe LangGraph, Agent Release (vérifications), API de pilotage, relecture et fusion de PR. Le déploiement Docker/Kubernetes et la CI/CD qui lance le pipeline ont été réalisés par Wilfried sur ta passation écrite du 14/12 (décisions D16 et D17) |
| PC / compte GitHub | PC B / `Dyfred12` |
| À présenter | Séquences 4 (avec Wilfried), 7, 8 et 9 de `docs/demo.md` |

---

## 1. Ta partie en une minute (à savoir par cœur)

> « J'ai mis en place le stockage : **MinIO**, compatible S3, lancé par Docker Compose, avec trois
> buckets : `datasets`, `models` et `reports`. Tous les agents y déposent leurs fichiers, rangés sous
> leur empreinte. J'ai écrit le client MinIO et le premier graphe **LangGraph**. J'ai écrit l'**Agent
> Release** : il retélécharge le modèle depuis MinIO, recalcule son SHA-256, vérifie que le Gate a dit
> PASS pour ce modèle et que l'approbation humaine porte sur ce modèle précis. Sans ces trois preuves,
> il refuse. C'est le seul agent autorisé à toucher au cluster Kubernetes. »

## 2. Ce que tu as fait — les preuves dans Git

| Date | Travail | Preuve (commit / PR) |
|---|---|---|
| 28/11 | Mise en place de MinIO (Docker Compose), règles `.gitignore`, résolution de conflits | `425aa64`, `7f435e0` |
| 07/12 | MinIO : `docker-compose.yml`, `.env.example`, création des buckets (`init_buckets.py`) | PR #3 (`884ebc0`) |
| 11/12 | Client MinIO : `upload_file`, `download_file`, `object_exists` | `5bff66b`, PR #5 |
| 11/12 | Premier graphe LangGraph : Gate → approbation → autorisation de release, état partagé | `307e4b0`, PR #6 |
| 13/12 | **Agent Release** : vérification du Gate, de l'approbation et du SHA-256 recalculé ; tests | `5563f77`, PR #12 |
| 13/12 | Fusion des PR #10, #11 (intégration) et #12 après relecture | merges `854677f`, `bba6da8`, `34c8483` |
| 14/12 | Routes de l'API de pilotage (`POST /api/pipeline`, `GET /api/pipeline/{id}`, `POST /api/release/{id}`) | Écrites par toi, intégrées par Wilfried dans la PR #17 (tu es co-auteur) |
| 14/12 | Passation écrite « état d'avancement » : ce qui était fait, ce qui restait, précautions | Message à l'équipe, cité dans D16 |

## 3. Ce que les autres ont fait dans ton domaine — à connaître, sans te l'attribuer

Le sujet attribuait ces points à ton rôle. Faute de temps, Wilfried les a réalisés à partir de ta
passation (D16, D17). **Tu dois savoir les expliquer, puisque tu présentes la séquence 9**, mais si on
te demande qui les a codés, dis-le : « réalisé par Wilfried sur ma passation, je l'ai relu ».

| Élément | Fichiers |
|---|---|
| Image Docker du service de prédiction, manifestes Kubernetes, déploiement par l'Agent Release | `docker/serving.Dockerfile`, `k8s/`, `src/release/deploy.py` (PR #18) |
| Registre d'images, 2 répliques remplacées une par une, rollback automatique et manuel | `k8s/serving.yaml`, `src/release/deploy.py` (PR #20) |
| Registre du modèle en production (`models/production.json`) | `src/models/registry.py` (PR #20) |
| Graphe officiel à deux phases avec les vrais agents ; notification d'échec en phase 2 | `src/orchestration/graph.py`, `nodes.py` (PR #11) |
| Workflows qui lancent le pipeline (GitHub et runner sur PC A) | `.github/workflows/pipeline.yml`, `pipeline-pc-a.yml` (PR #20) |
| Sections du rapport 2.3, 3.6 et 4.6 | Rédigées par Wilfried à partir du code : **à relire par toi** |

⚠️ **Avant la soutenance, relis ces fichiers et ces sections**, et signale à Wilfried tout ce qui ne
te convient pas. C'est la condition posée par D16 et D17 (relecture par les pairs après fusion).

## 4. Comprendre ta partie

**MinIO.** Un stockage d'objets compatible S3 (même interface qu'Amazon S3), qui tourne en local dans
un conteneur. Port 9000 pour l'API, 9001 pour la console web, données sur un volume Docker. Les
identifiants sont dans `.env`, jamais commité ; seul `.env.example` (valeurs factices) est dans Git.

**L'organisation des objets.**

| Bucket | Contenu |
|---|---|
| `datasets` | `incoming/` (nouveau fichier déposé), `raw/<sha>/` (fichier versionné), `processed/<sha>/` (train, test, métadonnées) |
| `models` | `<id MLflow>/model.joblib` et `training_result.json` ; `production.json` (modèle déployé) |
| `reports` | `<run_id>/qa_report.json`, `gate_decision.json`, `approval.json` |

**LangGraph.** Un graphe dont les nœuds sont les agents et dont les arêtes conditionnelles décident de
la suite selon l'**état partagé** (un dictionnaire typé, `src/orchestration/state.py`). Chaque agent
renvoie seulement ce qu'il modifie ; en cas d'erreur, il renvoie `status = failed` (jamais
d'exception), et le graphe va vers `notify_failure`, qui écrit `failure.json`.

**Pourquoi deux phases.** L'approbation humaine peut prendre des heures. La phase 1 s'arrête au Gate ;
la phase 2 est lancée après l'approbation et relit tout sur disque (`pipeline_state.json`).

**L'Agent Release (ton code).** Dans `src/agents/release_agent.py` :
1. télécharge depuis MinIO le modèle, la décision du Gate et l'approbation ;
2. recalcule le SHA-256 du modèle téléchargé et le compare à celui de l'état ;
3. vérifie que la décision du Gate concerne ce run et ce modèle, et vaut PASS ;
4. vérifie l'approbation (`verify_approval`) sur l'empreinte recalculée ;
5. seulement ensuite, si `RELEASE_TARGET=minikube`, déploie.

**Le déploiement, étape par étape (séquence 9).**
1. `docker build` : image `python:3.11-slim` avec le modèle approuvé, étiquetée avec le début de son
   empreinte (`bank-mlops-serving:6e36c2271f6c`).
2. Push dans le registre du cluster (`localhost:5000`) : Kubernetes tire l'image de là.
3. `kubectl apply` : namespace `bank-mlops`, Deployment (2 répliques), Service.
4. Déploiement progressif : une nouvelle réplique doit être prête avant qu'une ancienne s'arrête
   (`maxUnavailable: 0`) ; le service ne s'interrompt jamais.
5. Si la nouvelle version n'est pas prête en 90 s : `kubectl rollout undo` automatique, arrêt,
   notification. Testé pour de vrai avec une version cassée.
6. Le pod tourne sans privilège (non root, lecture seule, aucune capacité Linux, pas de jeton
   Kubernetes) et **refuse de démarrer** si l'empreinte du modèle ne correspond pas.

## 5. Chiffres à connaître

| Élément | Valeur |
|---|---|
| Buckets | 3 : `datasets`, `models`, `reports` |
| MinIO en panne | Le client réessaie pendant 18,5 s, puis l'agent échoue proprement et le pipeline notifie |
| Déploiement démontré | Run simulé `20261214T131359Z-271d7a`, Gate PASS, approuvé, 2 répliques prêtes |
| Contrôles d'empreinte avant de servir un modèle | 3 : contrôle d'approbation, Agent Release, démarrage du pod |
| Rollback | Version cassée → retour automatique après 90 s, service jamais interrompu |

## 6. Questions probables et réponses

- **Pourquoi LangGraph plutôt qu'Airflow ou Kubeflow ?** → Pipeline piloté par des décisions (arêtes
  conditionnelles sur un état typé), état partagé qui sert de contrat entre nous, aucune infrastructure
  à installer. Limite : pas de planification ni de reprise automatique, d'où les deux phases.
- **Que se passe-t-il si un agent échoue ?** → Il renvoie `status=failed`, le graphe va vers
  `notify_failure` qui écrit `failure.json`, rien d'autre ne s'exécute. En CI, le job devient rouge.
- **Comment être sûr que c'est le modèle approuvé qui est déployé ?** → Trois contrôles d'empreinte,
  dont un dans le pod lui-même au démarrage.
- **Pourquoi le vrai modèle n'est-il pas déployé ?** → Le Gate le refuse (équité) ; le déployer
  annulerait l'intérêt du pipeline. On montre la chaîne sur des données simulées.
- **Moindre privilège ?** → Seul l'Agent Release touche Kubernetes ; CI en lecture seule ; pod sans
  privilège. **Limite assumée :** les agents utilisent le compte administrateur de MinIO.
- **Comment marche le rollback ?** → Kubernetes garde les anciennes versions ; `rollout undo` revient
  à la précédente. L'Agent Release le fait seul si la nouvelle version n'est pas prête.
- **Le pipeline est-il déclenché par la CI/CD ?** → Oui : `pipeline.yml` à chaque fusion dans `main`
  (MinIO jetable, dépôt du dataset, phase 1). Le déploiement depuis la CI passe par un runner GitHub
  sur le PC de démonstration, parce que l'approbation et le cluster y sont.
- **Qui a fait le déploiement ?** → « Wilfried, sur ma passation (décision D16), quand j'étais
  indisponible. J'ai écrit l'Agent Release et ses vérifications ; je présente et j'ai relu le
  déploiement. » (Ne le dis que si tu l'as effectivement relu.)

## 7. Pièges à éviter

- Ne pas dire « déployé en production » : c'est un cluster local à un nœud (minikube).
- Ne pas présenter une simulation comme un déploiement réel du vrai modèle : c'était ta propre règle
  de passation.
- Ne pas t'attribuer le déploiement ni la CI/CD : l'historique Git montre qui les a codés, et la note
  est individuelle.
- Si l'on te demande si vous avez utilisé des outils d'IA : réponds honnêtement.
- Si tu ne sais pas : « Nous ne l'avons pas mesuré ». Jamais un chiffre inventé.
