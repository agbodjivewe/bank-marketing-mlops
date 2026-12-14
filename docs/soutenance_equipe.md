# Préparation de la soutenance — équipe (3 membres)

Chacun lit **tout** le document, puis travaille **sa** fiche (sections 3 à 5). Le déroulé exact de
la démonstration, avec les commandes, est dans `docs/demo.md`. Tous les chiffres ci-dessous sont des
mesures réelles, consignées dans `docs/compte_rendu_etapes.md` : on ne cite rien d'autre.

---

## 1. Le fil rouge (à connaître par cœur, tous les trois)

> Une banque veut appeler en priorité les clients susceptibles de souscrire un dépôt à terme. Nous
> avons construit un pipeline où chaque étape est un **agent** au rôle unique et aux droits limités :
> Data, Training, QA + Quality Gate, approbation humaine, Release. LangGraph les enchaîne et arrête
> tout à la moindre anomalie. Notre meilleur modèle est performant (PR-AUC 0,463) mais **inéquitable
> selon l'âge** : le Gate l'a refusé, et nous avons choisi de ne pas contourner ce refus. Le
> déploiement fonctionne : nous le montrons sur des données simulées.

**Phrase de conclusion :** « Un pipeline MLOps ne garantit pas qu'un bon modèle existe ; il
garantit qu'un modèle non conforme ne part pas en production. »

### Les chiffres que tout le monde doit connaître

| Élément | Valeur |
|---|---|
| Dataset | `bank-full.csv` (UCI) : 45 211 clients, 17 colonnes, 11,70 % de « yes » |
| Découpage | 80/20 stratifié, graine 42 : 36 168 / 9 043 lignes ; `duration` retirée (fuite) |
| Meilleur modèle (test) | HistGradientBoosting : F1 0,459 · précision 0,358 · rappel 0,639 · PR-AUC 0,463 |
| Quality Gate | **FAIL** : 8 règles sur 9 ; écart de sélection selon l'âge **0,635** > 0,30 |
| Run réel | `20261213T140010Z-42638f`, modèle `bfc0508e…` |
| Décision d'équité | **D15** : aucune correction retenue (5 testées), le modèle reste bloqué |
| Classique vs agentique | 9,42 s vs 9,38 s (médianes) ; le script plante, le graphe s'arrête et notifie |
| Déploiement | Run simulé `20261214T131359Z-271d7a` : Gate PASS, approuvé, déployé sur minikube (registre, 2 répliques, rollback automatique testé) |
| Modèle en production | Comparé à chaque nouveau modèle sur le même test : run réel `20261214T141232Z-b93e0c` → pas de régression ; `bank.csv` → régression du rappel (−0,125) détectée |
| Robustesse (modèle réel) | PR-AUC −0,020 (bruit numérique) et −0,022 (10 % de catégories inconnues) : stable |
| Tests | 192 tests Python + tests du frontend ; CI/CD GitHub Actions qui lance aussi le pipeline |

---

## 2. Organisation de la soutenance

| Séquence (`docs/demo.md`) | Qui | Durée |
|---|---|---|
| 1. Introduction, architecture | M1 | 1 min |
| 2. Agent Data | M1 | 1 min |
| 3. Pipeline phase 1 en direct → Gate FAIL | M1 | 2 min |
| 4. Traçabilité MinIO / MLflow | M2 / M1 | 1 min |
| 5. Interface React, approbation | M3 | 1 min 30 |
| 6. Équité et décision D15 | M1 | 1 min |
| 7. Incident : un agent échoue, arrêt et notification | M2 | 1 min |
| 8. Garde-fous de l'approbation (tests) | M2 | 1 min 30 |
| 9. Déploiement Docker + Kubernetes | M2 (M1 en appui) | 1 min 30 |
| 10. Classique vs agentique | M1 | 1 min |
| 11. CI GitHub | M3 | 30 s |
| 12. Conclusion | M1 | 30 s |

**Règle d'équipe pour les questions :** celui dont c'est la partie répond en premier ; un autre ne
complète que s'il apporte un fait précis. Si personne ne sait : « Nous ne l'avons pas mesuré », jamais
un chiffre inventé.

---

## 3. Fiche Membre 1 — Données, modèle, équité, comparaison

**Ta partie en 1 minute.** L'Agent Data valide le fichier (schéma, types, doublons), l'identifie par
son SHA-256, retire `duration` et fait un découpage stratifié reproductible. L'Agent Training compare
4 modèles en validation croisée à 5 plis, choisit selon la PR-AUC (adaptée au déséquilibre), et trace
tout dans MLflow. Tu as mené l'analyse d'équité (5 corrections) et la comparaison classique/agentique.
Avec la décision D16, tu as aussi intégré et réalisé le déploiement.

**Fichiers à connaître :** `src/agents/data_agent.py`, `src/data/`, `src/agents/training_agent.py`,
`src/models/`, `src/comparison/`, `src/data/simulated_dataset.py`, `src/serving/app.py`.

**Questions probables :**
- *Pourquoi retirer `duration` ?* → Elle n'est connue qu'après l'appel : la garder donnerait de bons
  scores en test mais un modèle inutilisable avant l'appel (fuite de données).
- *Pourquoi la PR-AUC et pas l'accuracy ?* → Avec 11,7 % de « yes », dire « non » à tout le monde
  donne 88 % d'accuracy. La PR-AUC mesure la qualité sur la classe rare, sans choisir de seuil.
- *Le jeu de test a-t-il servi à choisir ?* → Non. Modèle et corrections d'équité choisis en
  validation croisée sur le train ; le test n'est utilisé qu'une fois, à la fin.
- *Pourquoi ne pas avoir gardé les seuils par âge ?* → Ils passaient le Gate (écart 0,239), mais la
  décision dépendait explicitement de l'âge et le rappel baissait (0,639 → 0,508). Pas d'accord
  unanime : l'équipe a pris l'option prudente (D15).
- *Pourquoi le modèle est-il inéquitable ?* → Il conseille d'appeler 77 % des 60 ans et plus contre
  14 % des 45-59 ans : l'âge et les variables liées pèsent fortement dans la prédiction.
- *Le SHA-256 sert à quoi concrètement ?* → Si un octet change, l'empreinte change : l'Agent Training
  refuse un `train.csv` modifié, et le Release refuse un modèle remplacé.
- *Votre comparaison est-elle fiable ?* → 5 répétitions, un seul PC, médianes ; on mesure surtout le
  comportement face à 3 incidents (fichier absent, données modifiées, MinIO en panne).
- *Avez-vous testé d'autres données ?* → `bank.csv` (UCI, 4 521 clients, échantillon de bank-full) :
  les agents fonctionnent sans modification, Gate FAIL (PR-AUC 0,359). Et un jeu simulé : Gate PASS.

**Piège à éviter :** ne jamais présenter les résultats des données simulées comme des résultats sur
la banque.

---

## 4. Fiche Membre 2 — Infrastructure, orchestration, Release, déploiement

**Ta partie en 1 minute.** MinIO stocke tous les artefacts dans 3 buckets (`datasets`, `models`,
`reports`), lancé par Docker Compose ; les identifiants sont dans `.env`, jamais versionné. LangGraph
enchaîne les agents autour d'un état partagé (contrat n°2) : après chaque agent, une arête
conditionnelle choisit entre continuer, s'arrêter et notifier, ou attendre l'humain. Le pipeline est
coupé en deux phases, car l'approbation peut prendre des heures. L'Agent Release, seul autorisé à
toucher à Kubernetes, retélécharge le modèle depuis MinIO, recalcule son SHA-256, revérifie le Gate et
l'approbation, puis déploie. Ton API REST pilote le pipeline (`/api/pipeline`, `/api/release/{id}`).

**Le déploiement (réalisé avec M1, décisions D16 et D17) — ce que tu dois savoir expliquer :**
1. `docker build` : image `python:3.11-slim`, mêmes versions que l'entraînement, modèle copié
   dedans, étiquette = début du SHA-256 (`bank-mlops-serving:6e36c2271f6c`).
2. **Push** dans le registre d'images du cluster (add-on `registry` de minikube,
   `localhost:5000`) ; Kubernetes **tire** l'image depuis ce registre.
3. `kubectl apply` : namespace `bank-mlops`, Deployment (2 répliques), Service.
4. **Déploiement progressif** : les répliques sont remplacées une par une (`maxUnavailable: 0`) ;
   le service ne s'interrompt jamais.
5. **Rollback** : si la nouvelle version n'est pas prête en 90 s, `kubectl rollout undo`
   automatique, puis arrêt et notification. Testé pour de vrai avec une version cassée.
   Rollback manuel : `python -m src.orchestration.run rollback`.
6. Après un succès, le modèle est inscrit dans `models/production.json` : c'est la référence de
   l'Agent QA pour les runs suivants.
- Sécurité du pod : non root (uid 10001), système de fichiers en lecture seule, `drop ALL`, pas de
  jeton Kubernetes, limites CPU/mémoire. Le service **refuse de démarrer** si l'empreinte du modèle
  diffère de `MODEL_SHA256`.
- Activé seulement avec `RELEASE_TARGET=minikube` ; sinon (et en CI) la release est juste autorisée.

**Fichiers à connaître :** `docker-compose.yml`, `src/storage/`, `src/orchestration/graph.py`,
`nodes.py`, `state.py`, `src/agents/release_agent.py`, `src/release/deploy.py`,
`src/models/registry.py`, `k8s/`, `docker/serving.Dockerfile`, `src/api/pipeline_routes.py`,
`.github/workflows/pipeline.yml` et `pipeline-pc-a.yml`.

**Questions probables :**
- *Pourquoi LangGraph plutôt qu'Airflow ou Kubeflow ?* → Pipeline dirigé par des décisions (arêtes
  conditionnelles sur un état typé), état partagé qui sert de contrat entre nous, aucune
  infrastructure. Limite : pas de planification ni de reprise automatique (d'où les deux phases).
- *Que se passe-t-il si un agent échoue ?* → Il renvoie `status=failed` (jamais d'exception), le
  graphe va vers `notify_failure` qui écrit `failure.json`, rien d'autre ne s'exécute.
- *Comment garantissez-vous que c'est le modèle approuvé qui est déployé ?* → Trois contrôles
  d'empreinte : au contrôle de l'approbation, dans l'Agent Release après téléchargement depuis MinIO,
  et au démarrage du pod.
- *Pourquoi le vrai modèle n'est-il pas déployé ?* → Il est refusé par le Gate (équité) : le déployer
  annulerait tout l'intérêt du pipeline. On démontre la chaîne sur des données simulées.
- *Moindre privilège ?* → Seul le Release touche Kubernetes, CI en lecture seule, pod sans privilège.
  **Limite assumée :** les agents utilisent le compte administrateur MinIO, et le Release utilise les
  droits de l'utilisateur sur le cluster.
- *MinIO en panne ?* → L'agent échoue proprement après les tentatives du client (18,5 s mesurées),
  le pipeline s'arrête et notifie.
- *Le pipeline est-il déclenché par la CI/CD ?* → Oui : `pipeline.yml` à chaque fusion dans `main`
  (MinIO jetable, jeu UCI vérifié par SHA-256, dépôt dans MinIO, phase 1). Le déploiement depuis la
  CI passe par un runner GitHub installé sur le PC de démonstration (`pipeline-pc-a.yml`), parce que
  l'approbation et le cluster y sont. Risque : du code de GitHub s'exécute sur ce PC → déclenchement
  manuel uniquement, runner arrêté hors démonstration.
- *Comment marche le rollback ?* → Kubernetes garde les révisions (`revisionHistoryLimit: 5`) ;
  `rollout undo` revient à la précédente. L'Agent Release le fait seul si la nouvelle version
  n'est pas prête, et met à jour le registre seulement si le cluster a suivi.

**Piège à éviter :** ne pas dire « déployé en production » : c'est un cluster local (minikube).

---

## 5. Fiche Membre 3 — QA, Quality Gate, approbation, interface, CI

**Ta partie en 1 minute.** L'Agent QA évalue le modèle sur le jeu de test : métriques, fuite de
données (`duration` interdite), régression par rapport au **modèle en production** (rechargé, empreinte
revérifiée, évalué sur le même jeu de test), robustesse (données bruitées, catégories inconnues),
équité par groupe d'âge
(<30, 30-44, 45-59, 60+) et par situation maritale. Le Quality Gate applique des règles déclarées
dans `config/quality_gate.yaml`, les évalue **toutes**, et n'est PASS que si toutes passent ; il
enregistre l'empreinte de sa configuration. L'approbation est liée au SHA-256 du modèle ; l'API
applique les règles côté serveur, l'interface React n'en contient aucune.

**Fichiers à connaître :** `src/agents/qa_agent.py`, `src/qa/` (metrics, leakage, regression,
robustness, fairness, quality_gate, approval), `src/comparison/steps.py` (modèle en production), `config/quality_gate.yaml`, `src/api/qa_routes.py`, `frontend/`,
`.github/workflows/ci.yml`.

**Questions probables :**
- *Pourquoi des règles dans un YAML ?* → Changer un seuil ne demande pas de modifier le code, et le
  fichier est versionné : chaque décision garde l'empreinte de la configuration utilisée.
- *Quelles règles d'approbation ?* → Gate FAIL → approbation refusée (400) ; seconde décision →
  refusée (409) ; le serveur relit lui-même SHA-256 et décision du Gate ; le Release revérifie tout.
- *Pourquoi les règles côté serveur ?* → Le navigateur est contournable (on peut appeler l'API
  directement) ; le serveur ne l'est pas.
- *Parité démographique ou égalité des chances ?* → Le Gate juge la parité (écart de taux de
  sélection). Les deux ne peuvent pas être satisfaites ensemble quand les taux réels diffèrent entre
  groupes ; l'écart de rappel est aussi affiché dans l'interface.
- *Biais d'automatisation ?* → L'interface affiche chaque règle et son résultat, pour que
  l'approbateur ne valide pas à l'aveugle (Parasuraman et Manzey).
- *Que fait la CI ?* → À chaque PR : tests Python, `pip check`, lint + tests + build du frontend ;
  permissions en lecture seule ; aucun push direct sur `main`. À chaque fusion, `pipeline.yml` lance
  aussi le pipeline (voir fiche M2).
- *Comparaison au modèle en production ?* → Le modèle déployé est rechargé et évalué sur le **même**
  `test.csv` que le nouveau : comparaison juste même si le jeu change. Baisse > 0,02 sur F1,
  précision, rappel ou PR-AUC → `no_regression` en échec. Exemple réel : `bank.csv`, rappel −0,125.
- *Et la robustesse ?* → Bruit de 10 % de l'écart-type sur les numériques, 10 % de catégories jamais
  vues, graine fixe ; PR-AUC −0,020 / −0,022 sur le vrai modèle. C'est une mesure, pas encore une
  règle du Gate (D17) : changer les critères se décide en équipe.

**Piège à éviter :** **ne jamais cliquer sur « Rejeter » sur le run réel**, même en répétition : la
décision est définitive et casserait la séquence 8.

---

## 6. Questions transverses (n'importe qui peut répondre)

- *Où est l'intelligence des agents ?* → Dans les vérifications et le routage, pas dans un LLM :
  rôle unique, droits limités, contrôle de ce qu'on reçoit ; LangGraph choisit la suite. Décisions
  reproductibles.
- *Qu'avez-vous appris ?* → Un contrôle qualité n'a de valeur que si l'on accepte son verdict, même
  quand il refuse notre meilleur modèle.
- *Que feriez-vous avec plus de temps ?* → Un modèle qui respecte performance **et** équité ; un
  compte MinIO par agent ; authentification de l'approbateur ; registre authentifié, HTTPS et
  surveillance du modèle déployé ; règle de robustesse dans le Gate ; découpage chronologique.
- *Qui a fait quoi ?* → Voir le tableau des rôles ; le déploiement a été réalisé par M1 sur
  passation écrite de M2 (D16), toutes les PR sont tracées dans GitHub.

## 7. Faiblesses à assumer (le dire avant qu'on nous le reproche)

1. Le vrai modèle n'est pas déployable (équité) ; le déploiement est démontré sur données simulées.
2. Comptes MinIO non séparés (compte administrateur).
3. Pas d'authentification de l'approbateur.
4. Cluster local à un nœud ; registre interne en HTTP sans authentification ; pas de HTTPS.
5. Données d'une seule banque (2008-2010), découpage aléatoire et non chronologique.
6. Le modèle en production est le modèle simulé : la comparaison sur données réelles montre le
   mécanisme, pas un gain réel. La robustesse n'est pas une règle du Gate.
7. Le runner GitHub du PC de démonstration exécute du code venu de GitHub : lancé à la main, et
   seulement pendant la démo.

---

## 8. Tester soi-même avec les jeux de données officiels

- Page officielle : https://archive.ics.uci.edu/dataset/222/bank+marketing
- Archive directe : https://archive.ics.uci.edu/static/public/222/bank+marketing.zip
  (contient `bank.zip` et `bank-additional.zip`, à extraire **hors du dépôt**)

| Fichier | Format | Ce qui se passe dans notre pipeline |
|---|---|---|
| `bank-full.csv` | 45 211 lignes, 17 colonnes | Notre jeu de référence (SHA-256 `d1513ec6…`) : Gate FAIL (équité) |
| `bank.csv` | 4 521 lignes, même format (échantillon de 10 %) | Testé : agents OK, Gate FAIL (PR-AUC 0,359, âge 0,728) |
| `bank-additional-full.csv` | 41 188 lignes, 21 colonnes, autre format | Refusé par l'Agent Data (schéma différent) : arrêt + `failure.json` |

```powershell
Copy-Item <dossier extrait>\bank.csv data\raw\bank.csv
python -m src.orchestration.run pipeline --raw data/raw/bank.csv
```

Ne pas approuver ni rejeter ces runs dans l'interface : ils servent seulement à tester les agents.

---

## 9. Check-list

**La veille**
- [ ] Une répétition complète chronométrée sur le PC A, avec `docs/demo.md`.
- [ ] Chacun relit sa fiche et répond à voix haute à ses questions probables.
- [ ] Captures de secours (Fig. 4 à 8 du rapport, sorties de commandes) dans un dossier hors du dépôt.
- [ ] Noms, établissement et enseignant remplis en tête du rapport.

**Le jour J (30 min avant)**
- [ ] Docker Desktop, `docker compose up -d`, `minikube start` → `kubectl get nodes` : `Ready`.
- [ ] Un run simulé PASS **non approuvé** prêt pour la séquence 9 (voir `docs/demo.md`).
- [ ] API, interface et MLflow lancés ; onglets ouverts (MinIO, MLflow, interface, GitHub).
- [ ] `.env` jamais affiché à l'écran.
