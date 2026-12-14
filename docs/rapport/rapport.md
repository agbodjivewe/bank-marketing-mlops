# Concevoir un pipeline MLOps multi-agents : prédiction de la souscription bancaire (Bank Marketing)

**Projet 4 — Rapport final**

| | |
|---|---|
| Établissement / cours | Université Mundiapolis — Cloud & IA |
| Enseignant | Pr. Mohammed AMEKSA |
| Membre 1 — Données et apprentissage automatique | Wilfried AGBODJIVE |
| Membre 2 — Infrastructure, orchestration, déploiement | Freddy ADZABA |
| Membre 3 — Qualité, Quality Gate, interface | Mouhamed DIAGNE |
| Dépôt | https://github.com/agbodjivewe/bank-marketing-mlops |
| Date | Décembre 2026 |

---

## Résumé

Nous avons conçu un pipeline MLOps dans lequel chaque étape du cycle de vie d'un modèle est confiée
à un agent spécialisé : préparation et versionnement des données, entraînement, contrôle qualité,
puis déploiement. Un graphe LangGraph orchestre ces agents, et le stockage repose sur MinIO. Le cas
d'étude est la prédiction de la souscription à un dépôt à terme, sur le jeu Bank Marketing de l'UCI
(45 211 clients, 11,70 % de souscriptions).

Le meilleur modèle, un HistGradientBoosting, obtient sur le jeu de test une PR-AUC de 0,463 et un
F1 de 0,459. Le Quality Gate a pourtant refusé ce modèle : il conseillait d'appeler 77 % des clients
de 60 ans et plus, contre 14 % des 45-59 ans. Nous avons testé cinq corrections. Des seuils de
décision par tranche d'âge respectent toutes les règles (écart ramené à 0,239), mais au prix d'un
rappel plus bas (0,508 au lieu de 0,639) et d'une règle de décision qui dépend explicitement de l'âge.
Aucune méthode sans règle liée à l'âge ne satisfait toutes les règles. L'équipe a donc choisi de **ne
retenir aucune correction** : le modèle reste refusé par le Gate. Le pipeline a joué son rôle en
bloquant automatiquement un modèle performant mais inéquitable.

Le déploiement est assuré par l'Agent Release, seul autorisé à toucher à Kubernetes : après avoir
revérifié la décision du Gate, l'approbation humaine et l'empreinte du modèle, il construit une image
Docker, la pousse dans le registre d'images du cluster et la déploie progressivement sur un cluster
local (minikube), avec retour arrière automatique si la nouvelle version ne démarre pas. Notre vrai
modèle n'étant jamais approuvable, cette chaîne a été démontrée sur un jeu de données **simulé** au
même format, qui passe le Gate avec les mêmes seuils : le modèle approuvé a été déployé et sert des
prédictions, et un rollback réel a été provoqué et réussi. Le pipeline est déclenché par GitHub
Actions ; chaque nouveau modèle est comparé au modèle en production sur le même jeu de test, et sa
robustesse est mesurée sur des données perturbées.

Nous avons aussi mesuré l'approche agentique face à un script séquentiel classique. Les temps
d'exécution sont équivalents (médianes 9,38 s contre 9,42 s). La différence tient à la gestion des
échecs : le script plante, alors que le graphe s'arrête proprement, identifie l'étape fautive et
notifie.

---

## 1. Introduction

### 1.1 Contexte

Une banque portugaise mène des campagnes de télémarketing pour vendre des dépôts à terme. Appeler un
client coûte du temps de conseiller, et la grande majorité des appels n'aboutit pas : dans les
données, seuls 11,70 % des clients souscrivent. Un modèle qui indique, **avant l'appel**, quels
clients ont le plus de chances de souscrire permet de mieux répartir les appels.

Entraîner un modèle une fois ne suffit pourtant pas. En production, il faut pouvoir répondre à des
questions comme : sur quelles données ce modèle a-t-il été entraîné ? A-t-il été vérifié ? Par qui
a-t-il été approuvé ? Est-ce bien ce modèle-là qui est déployé ? C'est l'objet du MLOps.

### 1.2 Problématique

Comment organiser le cycle de vie d'un modèle en **agents spécialisés**, chacun limité à son rôle,
de façon que :
- chaque artefact (données, modèle, rapport) soit **versionné et vérifiable** ;
- un modèle ne puisse être déployé qu'après un **contrôle qualité automatique** et une
  **approbation humaine** portant sur ce modèle précis ;
- l'échec d'un agent **arrête** le pipeline et **notifie**, au lieu de laisser passer un artefact
  défectueux ?

### 1.3 Contributions

1. Un Agent Data qui valide le schéma, détecte les doublons, versionne le jeu de données par son
   empreinte SHA-256, retire la variable qui provoque une fuite (`duration`) et produit un découpage
   stratifié reproductible.
2. Un Agent Training qui compare quatre modèles en validation croisée, trace tout dans MLflow et
   vérifie qu'il entraîne bien sur les données annoncées.
3. Un Agent QA et un Quality Gate déclaratif (fichier YAML) qui contrôlent les performances, la
   fuite de données, la non-régression par rapport au **modèle en production** et l'équité, et qui
   mesurent la robustesse ; puis une approbation humaine liée à l'empreinte exacte du modèle.
4. Une analyse d'équité comparant cinq corrections, et la décision argumentée de n'en retenir aucune.
5. Une comparaison mesurée entre l'orchestration agentique et un script classique.
6. Un Agent Release qui déploie le modèle approuvé sur Kubernetes (image Docker poussée dans un
   registre, déploiement progressif sur deux répliques, rollback automatique, pod sans privilège) et
   tient le registre du modèle en production ; un service de prédiction qui revérifie l'empreinte du
   modèle au démarrage, et une API FastAPI qui pilote le pipeline.
7. Une CI/CD (GitHub Actions) qui teste chaque modification (194 tests Python, plus les tests du
   frontend) et **déclenche le pipeline** : phase 1 sur les machines de GitHub à chaque fusion, et
   pipeline complet jusqu'au déploiement sur le PC de démonstration.

### 1.4 Organisation du rapport

La section 2 présente l'état de l'art. La section 3 décrit l'architecture et la méthodologie, et la
section 4 les résultats. La section 5 compare les approches classique et agentique. La section 6
discute les limites, avant la conclusion (section 7).

---

## 2. État de l'art

### 2.1 MLOps

Le MLOps applique au machine learning les pratiques du DevOps : automatisation, tests, traçabilité,
déploiement continu. Sculley et al. [2] ont montré que, dans un système de ML réel, le code du
modèle ne représente qu'une petite partie de l'ensemble : collecte et validation des données,
configuration, surveillance et infrastructure de service génèrent une « dette technique » propre au
ML. Kreuzberger et al. [3] décrivent les composants d'une architecture MLOps : versionnement des
données et des modèles, suivi des expériences, registre de modèles, CI/CD, surveillance. Breck et
al. [4] proposent une grille de tests pour juger si un système de ML est prêt pour la production.
Notre projet en reprend plusieurs : tests du schéma des données, reproductibilité de l'entraînement,
contrôle avant déploiement.

### 2.2 Versionnement des données et suivi des expériences

Un modèle n'est reproductible que si l'on sait exactement sur quelles données il a été entraîné.
Des outils comme DVC identifient un jeu de données par une empreinte cryptographique de son
contenu. Nous appliquons le même principe avec SHA-256, sans outil supplémentaire. MLflow [5]
enregistre pour chaque entraînement les paramètres, les métriques et les fichiers produits.

### 2.3 Orchestration et systèmes multi-agents

Les orchestrateurs de pipelines (Airflow, Kubeflow Pipelines) enchaînent des tâches définies à
l'avance dans un graphe orienté. LangGraph [6] reprend cette idée de graphe d'étapes, avec un **état
partagé typé** que chaque nœud complète, et des **arêtes conditionnelles** qui choisissent l'étape
suivante selon cet état. Nous l'utilisons pour router le pipeline après chaque agent : continuer,
s'arrêter sur échec, ou attendre l'approbation.

| | Airflow | Kubeflow Pipelines | LangGraph |
|---|---|---|---|
| Nature | Planificateur de tâches (DAG), avec serveur, base et interface | Pipelines dont chaque étape est un conteneur sur Kubernetes | Bibliothèque Python : graphe d'étapes autour d'un état partagé |
| Passage de données entre étapes | Petits messages (XCom) ; les données vont dans un stockage externe | Fichiers et paramètres entre conteneurs | État typé en mémoire, complété par chaque nœud |
| Branchement selon le résultat | Possible (opérateurs de branchement) | Possible (conditions) | Au cœur du modèle : arêtes conditionnelles lues dans l'état |
| Infrastructure requise | Lourde (ordonnanceur, base, workers) | Lourde (cluster Kubernetes dès le début) | Aucune : s'exécute dans le processus Python |
| Points forts | Planification, reprises, supervision de nombreux pipelines | Passage à l'échelle, isolation des étapes | Légèreté, routage expressif, adapté aux agents |

Nous avons retenu LangGraph pour trois raisons. Notre pipeline est **dirigé par des décisions** :
après chaque agent, il faut choisir entre continuer, s'arrêter et notifier, ou attendre un humain ;
les arêtes conditionnelles sur un état typé expriment ce routage directement. Ensuite, l'état partagé
sert de **contrat** entre les trois membres (`docs/contracts/pipeline_state.md`) : chaque agent ne
renvoie que les champs qu'il modifie. Enfin, LangGraph ne demande aucune infrastructure, ce qui
convient à un projet exécuté sur des PC personnels. En contrepartie, il n'offre ni planification, ni
reprise automatique, ni exécution distribuée : nous avons découpé le pipeline en deux phases et
sauvegardé l'état de la phase 1 dans `pipeline_state.json`, pour que la phase 2 puisse reprendre
après une approbation qui peut prendre des heures. En production, un planificateur comme Airflow
pourrait déclencher ce graphe à intervalles réguliers.

### 2.4 Évaluation sur classes déséquilibrées et fuite de données

Avec 11,70 % de classe positive, l'accuracy est trompeuse : prédire « non » pour tout le monde donne
88,3 %. Saito et Rehmsmeier [7] montrent que la courbe précision-rappel est plus informative que la
courbe ROC dans ce cas. Nous sélectionnons donc les modèles par la PR-AUC (précision moyenne).
Kaufman et al. [8] définissent la fuite de données (*leakage*) : utiliser une information qui ne
serait pas disponible au moment de la prédiction. La description du jeu de données par ses auteurs [1]
signale que `duration` (durée de l'appel) n'est connue qu'après l'appel. Cette variable doit donc
être retirée pour un modèle réaliste.

### 2.5 Équité algorithmique

La **parité démographique** demande que la part de personnes sélectionnées soit la même dans chaque
groupe. L'**égalité des chances** (Hardt et al. [9]) demande plutôt le même taux de vrais positifs,
c'est-à-dire le même rappel, dans chaque groupe. Quand les taux réels diffèrent entre groupes,
ces deux critères ne peuvent pas être satisfaits ensemble par un classifieur parfait. Fairlearn [10]
fournit les mesures par groupe que nous utilisons, ainsi que des méthodes de correction, dont le
post-traitement par seuils.

### 2.6 Validation humaine (*human-in-the-loop*)

Pour les décisions à risque, on garde un humain dans la boucle avant la mise en production.
L'approbation n'a de valeur que si elle porte sur l'artefact exact qui sera déployé. Nous la lions
donc à l'empreinte SHA-256 du modèle.

Cette exigence est aussi réglementaire : l'article 14 du règlement européen sur l'IA [14] demande, pour
les systèmes à haut risque, un contrôle humain effectif. Elle a pourtant des limites. Green [12]
soutient que les politiques qui imposent une supervision humaine supposent que la personne repère les
erreurs, ce qui est rarement le cas en pratique. Parasuraman et Manzey [13] décrivent le biais
d'automatisation : un opérateur tend à suivre la recommandation d'un système automatique sans la
vérifier. Pour réduire ce risque, notre interface ne laisse pas l'approbateur juger sans repère : elle
affiche le résultat de chaque règle du Gate et refuse l'approbation d'un modèle que le Gate a refusé.

Côté ingénierie, Humble et Farley [15] décrivent le *deployment pipeline* : une suite d'étapes
automatiques avec des points de contrôle qui bloquent le passage vers la production. Un *quality gate*
est un de ces points de contrôle : un ensemble de règles mesurables, évaluées automatiquement, dont
l'échec arrête la suite. Le *ML Test Score* [4] propose de même des tests à passer avant la mise en
production. Notre Gate applique cette idée au ML, avec des règles sur les performances, la fuite de
données, la régression et l'équité.

---

## 3. Architecture et méthodologie

### 3.0 Cas d'utilisation

**Contexte.** Une banque prépare une campagne d'appels pour proposer des dépôts à terme. Un modèle
classe les clients selon leur probabilité de souscrire, afin d'appeler d'abord les plus prometteurs.
Comme ce modèle décide qui est contacté, il doit être performant, sans fuite de données et équitable,
et un responsable humain doit le valider avant toute mise en service.

**Acteurs.** Le *data scientist* fournit un nouveau fichier clients et lance le pipeline ; le
*responsable de validation* (risque, conformité) approuve ou rejette le modèle ; les cinq agents font
le travail technique ; l'*application de campagne* interroge le modèle déployé (`POST /predict`).

**Scénario nominal.**
1. Le data scientist dépose le fichier dans MinIO (`datasets/incoming/`) et déclenche la phase 1
   depuis GitHub Actions (ou en ligne de commande, ou par `POST /api/pipeline`). Une fusion dans
   `main` déclenche aussi le pipeline.
2. L'Agent Data valide le fichier, calcule son SHA-256, retire `duration`, découpe train/test et
   range tout dans MinIO.
3. L'Agent Training compare quatre modèles, garde le meilleur selon la PR-AUC et l'enregistre dans
   MLflow et MinIO avec son empreinte.
4. L'Agent QA mesure performances, fuite, équité et robustesse, et compare le nouveau modèle au
   modèle en production sur le même jeu de test ; le Quality Gate rend PASS ou FAIL d'après des
   règles déclarées dans `config/quality_gate.yaml`.
5. Sur PASS, le pipeline s'arrête et attend une décision humaine.
6. Le responsable consulte chaque règle dans l'interface et approuve ce modèle précis (son SHA-256).
7. L'Agent Release revérifie Gate, approbation et empreinte, construit l'image, la pousse dans le
   registre et la déploie progressivement sur Kubernetes ; le modèle devient la référence du registre.
8. L'application de campagne obtient, pour chaque client, une probabilité de souscription.

**Scénarios alternatifs.**

| Situation | Réaction du système |
|---|---|
| Fichier absent ou invalide | L'Agent Data échoue : arrêt, notification `failure.json` |
| Fichier modifié entre deux étapes | L'Agent Training constate que l'empreinte ne correspond plus : arrêt |
| Modèle insuffisant ou inéquitable (notre cas réel) | Gate FAIL : approbation impossible, aucun déploiement |
| Rejet par le responsable | Arrêt ; décision définitive pour ce run |
| Modèle remplacé après approbation | L'Agent Release recalcule l'empreinte et refuse |
| Nouveau modèle moins bon que celui en production | Règle `no_regression` : Gate FAIL |
| Nouvelle version qui ne démarre pas sur Kubernetes | Rollback automatique vers la version précédente, arrêt, notification |
| MinIO ou Kubernetes indisponible | L'agent concerné échoue proprement : arrêt, notification |

Les agents ne sont pas des modèles de langage : ce sont des programmes à responsabilité unique, aux
droits limités, qui vérifient ce qu'ils reçoivent. LangGraph décide de la suite selon l'état partagé :
continuer, attendre l'humain, ou s'arrêter et notifier. Les décisions sont donc reproductibles et
vérifiables.

### 3.1 Vue d'ensemble

```
                     ┌──────────── MinIO : datasets · models · reports ────────────┐
                     │                        ▲              ▲              ▲      │
START → Agent Data ──┼──→ Agent Training ─────┼──→ Agent QA ─┼──→ Quality Gate     │
          │          │          │             │       │      │       │ PASS        │
          │ échec    │          │ échec       │       │ échec│       ▼             │
          └──────────┴──────────┴─────→ notify_failure → FIN  │  Approbation humaine (React)
                                                             │       │ APPROVED + même SHA-256
                                                             │       ▼
                                                             └── Agent Release → Docker → Kubernetes
```

Chaque agent reçoit l'état partagé, fait son travail, dépose ses fichiers dans MinIO et ne renvoie
que les champs qu'il a modifiés. En cas d'erreur, il ne lève pas d'exception : il renvoie
`status="failed"` et un message dans `errors`, et le graphe se dirige vers `notify_failure`.
Le contrat qui fixe ces champs est décrit dans `docs/contracts/pipeline_state.md`.

| Agent | Responsable | Lit | Écrit | Seul autorisé à |
|---|---|---|---|---|
| Data | Membre 1 | Fichier brut | `datasets/raw/<sha>/`, `datasets/processed/<sha>/` | — |
| Training | Membre 1 | Données préparées | `models/<run_id>/`, MLflow | — |
| QA + Quality Gate | Membre 3 | Modèle, `test.csv`, modèle en production | `reports/<pipeline_run_id>/` | Rendre PASS/FAIL |
| Approbation | Humain, via l'interface | Rapport QA, décision du Gate | `approval.json` | Approuver ou rejeter |
| Release | Membre 2 (déploiement : membre 1, D16) | Modèle approuvé, depuis MinIO | Image (registre), déploiement Kubernetes, `models/production.json` | Toucher à Kubernetes |

### 3.2 Données (Agent Data)

**Jeu de données.** `bank-full.csv` [1] : 45 211 clients, 17 colonnes (âge, métier, situation
familiale, formation, solde, prêts, informations sur le dernier contact et la campagne précédente),
et la cible `y` (souscription : yes/no). Aucune valeur manquante. En revanche, la valeur `unknown`
est fréquente : `poutcome` 81,75 %, `contact` 28,80 %, `education` 4,11 %, `job` 0,64 %.

**Validation.** Avant tout traitement, l'agent vérifie la présence des 17 colonnes, leur type, les
valeurs de la cible et l'absence de valeurs manquantes. Une erreur de schéma arrête le pipeline. Un
doublon produit seulement un avertissement : il ne rend pas le jeu inutilisable, mais il est
supprimé avant le découpage pour éviter qu'une même ligne se retrouve à la fois dans le train et le
test (0 doublon trouvé).

**Versionnement.** La version du jeu de données est l'empreinte SHA-256 du fichier brut, calculée
en lisant le fichier en binaire par blocs de 1 Mo :
`d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d`. Elle a été vérifiée avec un outil
indépendant (`Get-FileHash` sous Windows). Les fichiers produits sont rangés dans un dossier portant
ce nom, et leurs propres empreintes sont notées dans `metadata.json`.

**Choix de préparation.**

| Choix | Raison |
|---|---|
| `unknown` conservé comme une catégorie | C'est une information réelle (pour `poutcome`, le client n'a jamais été contacté) ; l'imputer inventerait des valeurs |
| `duration` retirée | Connue seulement après l'appel : fuite de données [1, 8] |
| Découpage 80/20 stratifié sur `y`, graine 42 | Même proportion de « yes » (11,70 %) dans le train et le test ; reproductible |
| Aucun encodage ni normalisation avant le découpage | Les statistiques du test ne doivent pas influencer l'entraînement |
| CSV écrits avec des fins de ligne LF | Même empreinte SHA-256 sous Windows et sous Linux |

Résultat : 36 168 lignes d'entraînement et 9 043 lignes de test, 15 variables explicatives.

### 3.3 Modélisation (Agent Training)

**Prétraitement.** Un `Pipeline` scikit-learn [11] regroupe un `StandardScaler` pour les 6
variables numériques et un `OneHotEncoder(handle_unknown="ignore")` pour les 9 catégorielles. Le
prétraitement est appris sur les données d'entraînement uniquement, à l'intérieur de chaque pli de
validation croisée.

**Modèles candidats.** Une référence (classe majoritaire), une régression logistique, une forêt
aléatoire (300 arbres) et un HistGradientBoosting. Le déséquilibre des classes est traité par
`class_weight="balanced"`.

**Sélection.** Validation croisée stratifiée à 5 plis sur le jeu d'entraînement seul. Le modèle
retenu est celui qui a la meilleure PR-AUC moyenne : elle ne dépend pas du seuil de décision et
convient aux classes déséquilibrées [7]. Le jeu de test n'est utilisé **qu'une fois**, pour
l'évaluation finale.

**Traçabilité.** Chaque entraînement crée un run MLflow parent, avec un run enfant par candidat. Il
produit `model.joblib` et `training_result.json`, la fiche du modèle dans le registre : identifiant
du run, empreinte du modèle, celles du jeu de données, du train et du test, hyperparamètres,
métriques, et sa provenance : **commit Git** du code (`git_commit`, avec `code_modified` si des
fichiers suivis n'étaient pas commités), **auteur** et date d'entraînement. Avant
d'entraîner, l'agent recalcule les empreintes de `train.csv` et `test.csv` et refuse de continuer si
elles diffèrent de `metadata.json`.

### 3.4 Contrôle qualité, Quality Gate et approbation

L'Agent QA évalue le modèle sur le jeu de test et produit `qa_report.json` : métriques, recherche de
variables interdites (fuite), comparaison avec le modèle en production (régression), équité par
tranche d'âge et par situation familiale, et robustesse. Le Quality Gate applique ensuite les règles de
`config/quality_gate.yaml` et rend PASS ou FAIL :

| Règle | Seuil |
|---|---|
| F1 | ≥ 0,40 |
| Précision | ≥ 0,30 |
| Rappel | ≥ 0,40 |
| PR-AUC | ≥ 0,40 |
| Aucune variable interdite (`duration`) | obligatoire |
| Pas de régression par rapport au modèle en production (baisse ≤ 0,02 sur F1, précision, rappel, PR-AUC) | obligatoire |
| Écart de taux de sélection entre tranches d'âge | ≤ 0,30 |
| Écart de taux de sélection selon la situation familiale | ≤ 0,30 |

Une approbation n'est valable que pour un couple (identifiant du run, empreinte SHA-256 du modèle).
Avant tout déploiement, l'Agent Release doit recalculer l'empreinte du modèle qu'il s'apprête à
déployer et vérifier l'approbation.

**Comparaison au modèle en production.** Après chaque déploiement réussi, l'Agent Release écrit
`models/production.json` : run, empreinte du modèle, image, approbateur, et le modèle remplacé.
Au run suivant, l'Agent QA recharge ce modèle, revérifie son empreinte (une empreinte différente
arrête la QA) et l'évalue sur le **même** `test.csv` que le nouveau modèle. Les deux modèles sont
donc comparés sur les mêmes données, même si le jeu a changé entre-temps. Sans modèle en production
(premier déploiement) ou si le modèle en production ne peut pas lire les nouvelles données, la
comparaison est sautée et la raison est écrite dans le rapport.

**Robustesse.** L'Agent QA rejoue le jeu de test après deux perturbations réalistes, avec une graine
fixe : un bruit gaussien sur les variables numériques (10 % de leur écart-type) et 10 % de valeurs
catégorielles remplacées par une catégorie jamais vue (erreur de saisie). Il rapporte la baisse de
F1 et de PR-AUC. C'est pour l'instant une **mesure**, pas une règle du Gate : ajouter une règle
modifie les critères de promotion et doit être décidé en équipe.

**Règles déclaratives.** Les seuils ne sont pas écrits dans le code mais dans
`config/quality_gate.yaml`. Changer un seuil ne demande donc pas de modifier le programme, et le
fichier est versionné : chaque changement est tracé. Le Gate évalue toutes les règles, sans s'arrêter à
la première en échec, et ne rend PASS que si toutes sont respectées. Les seuils actuels sont
provisoires.

**Approbation humaine.** La décision est enregistrée dans `approval.json` : verdict, nom de
l'approbateur, commentaire, identifiant du run et empreinte SHA-256 du modèle. Quatre règles sont
appliquées côté serveur, en Python :
1. un modèle refusé par le Gate ne peut pas être approuvé (réponse HTTP 400) ;
2. une décision est définitive pour un run : toute seconde décision est refusée (HTTP 409) ;
3. le résultat du Gate et l'empreinte du modèle sont relus par le serveur dans les fichiers du run :
   le navigateur n'envoie que le verdict, le nom et le commentaire ;
4. l'Agent Release recalcule l'empreinte du modèle à déployer et refuse si elle diffère de celle
   approuvée.

**Interface.** Une API FastAPI expose trois routes : `GET /api/runs` (liste), `GET /api/runs/{id}`
(détail) et `POST /api/runs/{id}/approval` (décision). Le frontend React (Vite, TypeScript) affiche la
liste des runs, le détail d'un run (métriques, résultat de chaque règle, fuite de données, régression,
équité, empreinte complète du modèle) et le formulaire Approuver / Rejeter. Le bouton Approuver est
désactivé quand le Gate a refusé le modèle ; le rejet exige un nom et un commentaire. Les règles
restent côté serveur : le navigateur n'en contient aucune. L'ensemble est testé par 8 tests de l'API
(Pytest) et 8 tests du frontend (Vitest).

![Fig. 1 — Liste des runs](figures/fig4_interface_liste.png)

*Fig. 1 — Liste des runs dans l'interface de supervision (runs de démonstration, données simulées).*

![Fig. 2 — Détail d'un run](figures/fig5_interface_detail.png)

*Fig. 2 — Détail d'un run : métriques et résultat de chaque règle du Quality Gate (run de démonstration
`demo-en-attente`, données simulées ; ces métriques ne sont pas celles de notre modèle).*

![Fig. 3 — Décision enregistrée](figures/fig6_interface_decision.png)

*Fig. 3 — Bas de la page de détail : équité et décision d'approbation liée au SHA-256 du modèle (run de
démonstration, données simulées).*

### 3.5 Équité : corrections testées

Le modèle initial ne respectait pas la règle d'équité sur l'âge (section 4.4). Nous avons comparé
cinq corrections, **toutes choisies sur des prédictions hors-pli du jeu d'entraînement** :
1. un seuil unique, plus haut ou plus bas ;
2. le retrait de la variable `age` ;
3. le post-traitement `ThresholdOptimizer` de Fairlearn [10], qui met en œuvre la méthode de Hardt et al. [9] ;
4. l'apprentissage sous contrainte `ExponentiatedGradient` de Fairlearn [10], méthode d'Agarwal et al. [16] : l'équité est imposée
   pendant l'entraînement, et la décision finale ne contient aucune règle liée à l'âge ;
5. un seuil de décision par tranche d'âge (<30, 30-44, 45-59, 60+).

Pour la dernière option, une recherche en grille teste toutes les combinaisons de seuils (de 0,30 à
0,95 par pas de 0,025, soit 531 441 combinaisons). Elle retient celle qui maximise le F1, à condition
que l'écart de sélection entre tranches reste ≤ 0,25 (marge de 0,05 sous la règle du Gate) et que la
précision, le rappel et le F1 atteignent leurs minimums. La règle de choix a été fixée **avant** de
consulter le jeu de test. Cette option est implémentée (`GroupThresholdClassifier`, branche
`feature/fairness-thresholds`) mais **n'a pas été intégrée** (décision D15, section 4.4).

### 3.6 Stockage et infrastructure

Les artefacts sont stockés dans MinIO (compatible S3), dans trois buckets : `datasets`, `models`,
`reports`.

**Déploiement de MinIO.** Un fichier Docker Compose lance un conteneur compatible MinIO
(`bank-mlops-minio`) : API sur le port 9000, console web sur le port 9001, données sur un volume
Docker persistant. `python -m src.storage.init_buckets` crée les trois buckets s'ils n'existent pas.

**Organisation des objets.** Chaque artefact est rangé sous un identifiant qui le relie à sa
provenance :

| Bucket | Chemin | Contenu |
|---|---|---|
| `datasets` | `incoming/`, `raw/<sha256>/`, `processed/<sha256>/` | Nouveau fichier déposé ; fichier brut versionné ; `train.csv`, `test.csv`, `metadata.json`, rapport de validation |
| `models` | `<identifiant MLflow>/`, `production.json` | `model.joblib`, `training_result.json` (empreintes, métriques, commit, auteur) ; fiche du modèle en production |
| `reports` | `<identifiant du run>/` | `qa_report.json`, `gate_decision.json`, `approval.json` |

**Dépôt d'un nouveau jeu de données.** `python -m src.data.deposit <fichier.csv>` envoie le fichier
dans `datasets/incoming/`. Le pipeline est alors lancé avec `--raw s3://datasets/incoming/<fichier>.csv` :
l'Agent Data télécharge le fichier, le valide, calcule son empreinte et le range dans `raw/<sha256>/`.
Il n'accepte que des CSV de ce dossier, dans ce bucket.

**Client.** `src/storage/minio_client.py` fournit `upload_file`, `download_file` et `object_exists`,
utilisés par tous les agents. L'Agent Release ne fait pas confiance aux fichiers locaux : il
retélécharge depuis MinIO le modèle, la décision du Gate et l'approbation avant de recalculer
l'empreinte.

**Identifiants.** Les identifiants MinIO sont lus dans un fichier `.env`, exclu de Git par le
`.gitignore` ; seul `.env.example`, sans secret, est versionné. Aucun secret n'apparaît dans le
dépôt ni dans la CI.

**Moindre privilège.** Le workflow de CI n'a que le droit de lire le dépôt. Seul l'Agent Release
appelle Docker, minikube et kubectl, et seulement après les trois vérifications (section 4.6). Le pod
déployé tourne sans privilège. La limite principale est côté MinIO : les agents utilisent encore le
compte administrateur (section 6).

### 3.7 Intégration et déploiement continus (CI/CD)

Trois workflows GitHub Actions, tous limités à la lecture du dépôt :

| Workflow | Déclenchement | Ce qu'il fait |
|---|---|---|
| `ci.yml` | Chaque pull request et fusion vers `main` | Tests Python, `pip check`, lint, tests et compilation du frontend |
| `pipeline.yml` | Chaque fusion dans `main` qui touche le code, la configuration ou les dépendances ; ou à la demande | Démarre un MinIO jetable (identifiants générés pour le job), télécharge le jeu UCI et vérifie son SHA-256, le **dépose dans MinIO**, puis lance la phase 1 (Data → Training → QA → Gate) ; rapports joints au job |
| `pipeline-pc-a.yml` | À la demande seulement | Sur le PC de démonstration (runner auto-hébergé) : phase 1, phase 2 (déploiement, refusé sans approbation valide) ou rollback |

Les tests n'ont besoin ni de secret ni de serveur MinIO : ils créent leurs données dans des dossiers
temporaires et simulent l'envoi vers MinIO. Un agent en échec fait échouer le job : GitHub le signale
(croix rouge, e-mail) et `failure.json` est joint aux rapports.

**Pourquoi un runner sur le PC de démonstration.** L'approbation humaine, MinIO et le cluster tournent
sur ce PC ; les machines de GitHub n'y ont pas accès. Le runner GitHub installé sur ce PC reçoit le
travail et l'exécute dans le dossier du projet. Il n'est démarré que pendant la démonstration, le
workflow ne se lance qu'à la main (jamais sur une pull request) et les champs saisis sont validés
avant usage.

### 3.8 Protocole de comparaison classique / agentique

Les deux approches appellent exactement le même code métier (préparation, entraînement, QA, Gate) ;
seule l'orchestration change :
- **classique** : un script qui enchaîne les appels ; une exception arrête tout ;
- **agentique** : un graphe LangGraph avec état partagé et routage après chaque agent.

Nous avons fait 5 exécutions normales par approche, en alternance, puis provoqué 3 incidents :
fichier de données absent, `train.csv` modifié entre la préparation et l'entraînement, MinIO
injoignable. Chaque exécution disposait de son propre dossier de travail.

---

## 4. Résultats

### 4.1 Données

| Mesure | Valeur |
|---|---|
| Lignes / colonnes | 45 211 / 17 |
| Doublons | 0 |
| Taux de souscription | 11,70 % (identique dans le train et le test) |
| Train / test | 36 168 / 9 043 lignes |
| Empreinte du jeu brut | `d1513ec6…d32d` |

Après envoi dans MinIO, les 7 fichiers (jeu brut, train, test, métadonnées, rapport, modèle, fiche
d'entraînement) ont été retéléchargés : leurs empreintes SHA-256 sont identiques aux originaux.

### 4.2 Comparaison des modèles (validation croisée, jeu d'entraînement)

| Modèle | F1 | Précision | Rappel | PR-AUC | ROC-AUC | Balanced accuracy |
|---|---|---|---|---|---|---|
| Référence (classe majoritaire) | 0,000 | 0,000 | 0,000 | 0,117 | 0,500 | 0,500 |
| Régression logistique | 0,373 | 0,266 | 0,622 | 0,399 | 0,764 | 0,697 |
| Forêt aléatoire | **0,474** | **0,437** | 0,519 | 0,442 | 0,794 | 0,715 |
| HistGradientBoosting | 0,450 | 0,354 | **0,617** | **0,445** | **0,797** | **0,734** |

La référence obtient 88,3 % d'accuracy sans trouver un seul souscripteur : l'accuracy n'est pas
une bonne mesure ici. La forêt aléatoire et le HistGradientBoosting sont presque à égalité en PR-AUC.
Avec trois découpages différents, l'écart reste inférieur à 0,003 (0,4418 / 0,4447 ; 0,4423 /
0,4425 ; 0,4398 / 0,4402) : le choix entre les deux est donc peu significatif. Le HistGradientBoosting
est retenu par la règle de sélection.

![Fig. 4 — Comparaison des modèles](figures/fig1_comparaison_modeles.png)

*Fig. 4 — PR-AUC et F1 moyens en validation croisée. La ligne pointillée est la PR-AUC d'un
classement au hasard (0,117), égale à la part de « yes ».*

### 4.3 Évaluation finale sur le jeu de test

| Modèle | F1 | Précision | Rappel | PR-AUC | ROC-AUC | Balanced accuracy |
|---|---|---|---|---|---|---|
| HistGradientBoosting, seuil 0,5 | 0,459 | 0,358 | 0,639 | 0,463 | 0,806 | 0,744 |

Les scores de test sont proches de ceux de la validation croisée : pas de signe de surapprentissage
sur la sélection. L'entraînement est reproductible : deux exécutions sur le même PC donnent la même
empreinte de modèle et les mêmes scores. Sur une machine dotée d'un autre nombre de cœurs, l'empreinte
du fichier peut changer, car il enregistre le nombre de threads, mais les prédictions sont identiques.
C'est pourquoi on déploie le modèle approuvé, plutôt que de le réentraîner ailleurs.

![Fig. 5 — Courbe précision-rappel](figures/fig3_courbe_pr.png)

*Fig. 5 — Courbe précision-rappel du HistGradientBoosting sur le jeu de test. Chaque seuil de
décision correspond à un point de la courbe ; les seuils par tranche d'âge (section 4.4) donnent un
point sous la courbe, car ils ne forment pas un seuil unique : on y gagne en précision et on y perd
en rappel.*

### 4.4 Équité

**Modèle initial (seuil 0,5), jeu de test :**

| Tranche d'âge | <30 | 30-44 | 45-59 | 60+ |
|---|---|---|---|---|
| Effectif (test) | 1 003 | 4 823 | 2 880 | 337 |
| Taux réel de souscription | 17,8 % | 10,0 % | 9,8 % | 33,2 % |
| Part des clients sélectionnés | 42,4 % | 16,6 % | 13,9 % | 77,4 % |
| Rappel | 78,2 % | 55,6 % | 56,9 % | 94,6 % |

L'écart de sélection atteint 0,635, alors que la règle impose ≤ 0,30 : **le Quality Gate refuse le
modèle.** Les clients de 60 ans et plus souscrivent réellement plus souvent, mais le modèle amplifie
fortement cet écart. Point important : même un modèle parfait aurait un écart de 0,244 (mesuré sur
le jeu d'entraînement), puisque les taux réels diffèrent. La règle ne laisse donc que 0,06 de marge.

**Corrections essayées (prédictions hors-pli, jeu d'entraînement) :**

| Correction | Résultat |
|---|---|
| Seuil unique | Aucun seuil ne respecte toutes les règles. Ex. : 0,80 → écart 0,352, rappel 0,351 |
| Retirer `age` | Écart encore de 0,516 : l'âge se devine par d'autres variables (`job=retired`…) |
| `ThresholdOptimizer` (parité démographique) | Écart 0,014, mais F1 0,372 et précision 0,262, sous les seuils |
| `ExponentiatedGradient`, parité démographique | PR-AUC 0,286, F1 ≤ 0,388 ; au seuil 0,5, 0 % des 60 ans et plus sélectionnés (écart inversé) |
| `ExponentiatedGradient`, égalité des chances | Au seuil 0,7 : F1 0,407, précision 0,372, rappel 0,449, écart de sélection 0,226, écart de rappel 0,106 — mais **PR-AUC 0,303 < 0,40** |
| **Seuils par tranche d'âge** | Respecte toutes les règles. Seuils : 0,65 / 0,60 / 0,575 / 0,825 |

Le passage à l'égalité des chances ne dispense pas de corriger. Avec un seuil unique, tous les seuils
qui respectent les règles de performance (de 0,45 à 0,75) laissent un écart de rappel de 0,37 à 0,45
entre tranches d'âge.

**Expérience : modèle avec seuils par tranche d'âge, jeu de test (évaluation unique) :**

| Mesure | Seuil 0,5 | Seuils par âge | Règle du Gate |
|---|---|---|---|
| F1 | 0,459 | 0,482 | ≥ 0,40 ✅ |
| Précision | 0,358 | 0,459 | ≥ 0,30 ✅ |
| Rappel | 0,639 | 0,508 | ≥ 0,40 ✅ |
| PR-AUC | 0,463 | 0,463 | ≥ 0,40 ✅ |
| Écart de sélection, âge | 0,635 | **0,239** | ≤ 0,30 ✅ |
| Écart de sélection, situation familiale | 0,169 | 0,094 | ≤ 0,30 ✅ |
| Écart de rappel, âge (égalité des chances) | 0,391 | 0,157 | non contrôlé |

![Fig. 6 — Sélection par tranche d'âge](figures/fig2_equite_age.png)

*Fig. 6 — Part des clients que le modèle conseille d'appeler, par tranche d'âge, avant et après les
seuils par âge, comparée au taux réel de souscription. Avant correction, le modèle sélectionne 77 %
des 60 ans et plus, alors que 33 % souscrivent ; après correction, la sélection suit de près le taux
réel.*

**Décision de l'équipe (D15).** Aucune correction n'est retenue pour la production. Les seuils par âge
sont la seule option qui respecte toutes les règles, mais ils font baisser le rappel et introduisent
une règle de décision fondée directement sur une caractéristique personnelle sensible. Or, même en
prospection commerciale, choisir qui contacter reste une décision qui mérite cette prudence. Les
méthodes qui n'utilisent pas l'âge dans la décision n'atteignent pas la PR-AUC exigée. Plutôt que
d'assouplir une règle pour faire passer le modèle, nous laissons le Quality Gate le refuser : c'est
précisément le rôle de ce contrôle. Un point a fait débat dans l'équipe : deux membres jugeaient les
seuils par âge acceptables dans ce contexte, le troisième non. Faute d'accord unanime, la solution la
plus prudente l'a emporté.

### 4.5 Décision du Quality Gate et approbation

| Modèle | Décision | Règles en échec |
|---|---|---|
| Seuil 0,5 | FAIL | Écart de sélection selon l'âge (0,635 > 0,30) ; 8 règles sur 9 respectées |
| Expérience non retenue : seuils par âge (calcul simulé du Gate) | PASS | Aucune, 9 sur 9 |
| Pipeline complet LangGraph, run `20261213T140010Z-42638f` (13/12/2026) | **FAIL** | Équité selon l'âge : le pipeline s'arrête, aucune approbation n'est possible |
| Second fichier UCI `bank.csv` (4 521 clients), run `20261214T134143Z-e25135` | **FAIL** | F1 0,375 ; rappel 0,375 ; PR-AUC 0,359 ; écart de sélection selon l'âge 0,728 |
| `bank-full.csv` avec comparaison au modèle en production, run `20261214T141232Z-b93e0c` | **FAIL** | Équité selon l'âge seulement ; pas de régression ; mêmes métriques qu'au 13/12 |
| `bank.csv` déposé dans MinIO, run `20261214T141459Z-6dc22f` | **FAIL** | F1, rappel, PR-AUC, équité selon l'âge, et **régression** du rappel (−0,125) |

**Second fichier.** Pour vérifier que les agents ne dépendent pas d'un fichier précis, le pipeline a
été lancé sans modification sur `bank.csv`, l'autre fichier de l'archive officielle de l'UCI
(4 521 clients, soit un échantillon de 10 % de `bank-full.csv` : ce n'est donc pas un jeu
indépendant). Les trois agents ont fonctionné (0,40 s, 6,48 s, 0,38 s) ; avec dix fois moins de
données, le meilleur modèle en validation croisée est une forêt aléatoire, plus faible
(PR-AUC 0,359 en test, 104 « yes » seulement), et le Gate le refuse sur quatre règles, dont
l'équité selon l'âge (0,728). Le même jour, l'archive téléchargée a confirmé que notre
`bank-full.csv` est identique au fichier officiel (même SHA-256, `d1513ec6…`).

**Comparaison au modèle en production et robustesse (14/12/2026).** Le modèle en production est
celui du run simulé déployé (section 4.6). Sur le vrai `test.csv`, le nouveau modèle fait mieux que
lui (F1 +0,102 ; précision +0,105 ; rappel +0,033 ; PR-AUC +0,140) : pas de régression. Avec
`bank.csv`, déposé dans MinIO puis lu par l'Agent Data, le nouveau modèle a un rappel inférieur de
0,125 à celui du modèle en production : la règle `no_regression` le signale. Ces écarts illustrent le
mécanisme ; le modèle de référence ayant été appris sur des données simulées, ils ne disent rien de la
qualité d'un modèle bancaire. Robustesse du modèle réel : la PR-AUC baisse de 0,020 avec le bruit
numérique et de 0,022 avec 10 % de catégories inconnues (F1 : −0,018 et −0,029) ; le modèle est stable
face à ces perturbations. Le même entraînement donne les mêmes métriques qu'au 13/12 (F1 0,4592),
et la fiche du modèle indique le commit `27e1174` et l'auteur.

Le modèle réel n'étant jamais approuvable, le chemin « approbation → Release » est démontré par les
tests automatiques (approbation valide, rejet, absence d'approbation, modèle remplacé après
approbation) et par les runs de démonstration de l'interface, signalés « données simulées ».

**Approbation depuis l'interface (run de démonstration, données simulées).** Sur le run
`demo-en-attente`, dont le Gate rend PASS, nous avons rempli le formulaire (approbateur, commentaire)
et cliqué sur Approuver. Le serveur a écrit `approval.json` avec le verdict `APPROVED` et l'empreinte
SHA-256 propre au modèle de ce run. Sur un run refusé par le Gate, le bouton Approuver est grisé. Ces
runs sont simulés : ils ne présentent aucun résultat réel sur Bank Marketing.

**Vérifications des règles d'approbation** (tests de l'API, relus et rejoués par un autre membre) :
seconde décision sur un même run refusée (409), approbation d'un run en FAIL refusée (400),
identifiant de run invalide refusé (400).

**Run réel dans l'interface.** Le run `20261213T140010Z-42638f`, produit par
`python -m src.orchestration.run pipeline` sur le vrai dataset, apparaît dans l'interface avec l'état
GATE_FAIL et le message « Refusé par le Quality Gate : seul un rejet est possible ». On y lit les
métriques réelles du modèle (F1 0,459 ; PR-AUC 0,463), son empreinte SHA-256 `bfc0508e…`, et la seule
règle en échec : `fairness_age_group` (0,635 > 0,30). Les huit autres règles sont respectées.

![Fig. 7 — Run réel : état et métriques](figures/fig7_interface_run_reel.png)

*Fig. 7 — Run réel `20261213T140010Z-42638f` : refusé par le Quality Gate, empreintes du modèle et du
jeu de test, métriques réelles.*

![Fig. 8 — Run réel : décision du Quality Gate](figures/fig8_interface_run_reel_gate.png)

*Fig. 8 — Même run : résultat de chaque règle du Quality Gate ; seule l'équité selon l'âge est en échec.
L'empreinte des seuils relie la décision à la version exacte de `config/quality_gate.yaml`.*

### 4.6 Déploiement

Le déploiement est la dernière étape de la phase 2, exécutée par l'Agent Release seul, après trois
vérifications : décision du Gate PASS pour ce run et ce modèle, approbation humaine valide, et
empreinte SHA-256 recalculée sur le modèle téléchargé depuis MinIO. Il est activé par la variable
`RELEASE_TARGET=minikube` ; sans elle (par exemple dans la CI), la release est seulement autorisée.

**Image.** Le service de prédiction (FastAPI : `GET /health`, `POST /predict`) est empaqueté dans une
image `python:3.11-slim` avec les mêmes versions de bibliothèques que l'entraînement. Le modèle approuvé
y est copié et l'image est étiquetée avec le début de son empreinte (`bank-mlops-serving:<sha12>`) :
on sait toujours quel modèle tourne. Un `.dockerignore` en liste blanche n'y laisse entrer ni `.env`,
ni données, ni historique Git. Au démarrage, le service recalcule l'empreinte du fichier et refuse de
démarrer si elle diffère de celle approuvée ; le modèle n'est chargé qu'après ce contrôle.

**Registre et Kubernetes.** L'image est construite, puis poussée dans le registre d'images du cluster
(add-on `registry` de minikube). La copie locale portant le nom du registre est ensuite retirée : les
nœuds doivent **tirer** l'image depuis le registre (`imagePullPolicy: Always`). L'Agent Release
applique un namespace dédié (`bank-mlops`), un Deployment et un Service.

**Déploiement progressif et rollback.** Le Deployment compte deux répliques, remplacées une par une
(`RollingUpdate`, `maxUnavailable: 0`) : une ancienne réplique n'est arrêtée que lorsqu'une nouvelle
est prête depuis 5 s. Le service ne s'interrompt donc jamais. Si la nouvelle version n'est pas prête
en 90 s, l'Agent Release lance `kubectl rollout undo`, attend le retour de l'ancienne version, puis
échoue : le pipeline s'arrête et notifie, et le registre du modèle en production n'est pas modifié.
Un rollback manuel (`python -m src.orchestration.run rollback`) rétablit le modèle précédent, dans le
cluster puis dans le registre ; il est refusé s'il n'existe pas de modèle précédent. Le pod tourne sans privilège : utilisateur non root, système de
fichiers en lecture seule, aucune capacité Linux, pas de jeton d'accès à l'API Kubernetes, limites CPU
et mémoire, sonde de disponibilité sur `/health`. `kubectl` vise explicitement le contexte `minikube`.

**Démonstration (données simulées).** Notre vrai modèle étant refusé par le Gate (D15), il n'est jamais
déployé. Pour montrer le chemin complet, le même pipeline, avec les mêmes seuils, a été exécuté sur un
jeu de données **simulé** au format Bank Marketing, où la cible ne dépend ni de l'âge ni du statut
marital (`src/data/simulated_dataset.py`) : run `20261214T131359Z-271d7a`, Gate PASS (F1 0,427 ;
PR-AUC 0,506 ; écart de sélection selon l'âge 0,028). Ce run, marqué « DÉMO » dans l'interface, a été
approuvé par un membre de l'équipe, puis l'Agent Release l'a déployé en 23 s : pod `Running 1/1`, image
`bank-mlops-serving:6e36c2271f6c`, prédictions servies à travers le Service Kubernetes. Le même jour,
avec le déploiement activé, la phase 2 sur le run réel `20261213T140010Z-42638f` répond toujours
« Aucune approbation pour ce run : déploiement interdit ». Ces chiffres ne disent rien de la vraie
campagne : ils démontrent la chaîne de déploiement, pas un modèle.

**Déploiement progressif, registre et rollback (14/12/2026, même run approuvé).** Redéployé avec la
nouvelle configuration, le modèle tourne sur 2 répliques prêtes. Poussée dans le registre, l'image
`localhost:5000/bank-mlops-serving:6e36c2271f6c` a été tirée par Kubernetes (événement
`Successfully pulled image`), et les répliques ont été remplacées une à une. Pour tester le rollback,
nous avons envoyé une version volontairement cassée (même image, empreinte attendue fausse) : le
service a refusé de démarrer, `rollout status` a échoué au bout de 90 s, et l'Agent Release a rétabli
la version précédente ; pendant tout l'essai, les deux anciennes répliques ont continué de répondre, et
`/health` renvoyait ensuite le bon modèle. Le rollback manuel, sans modèle précédent dans le
registre, a été refusé sans toucher au cluster.

---

## 5. Comparaison : approche classique et approche agentique

Mesures du 13/12/2026 sur le jeu complet, avec un vrai serveur MinIO, et avec le **graphe LangGraph
officiel** du pipeline (phase 1). Une première série, faite avec un graphe provisoire, avait donné
des résultats équivalents (médianes 9,55 s et 9,47 s).

**Temps d'exécution (5 exécutions normales chacune) :**

| Approche | Médiane | Min | Max |
|---|---|---|---|
| Classique | 9,42 s | 9,35 s | 9,76 s |
| Agentique | 9,38 s | 9,28 s | 11,28 s |

Une exécution agentique a pris 11,28 s : les quatre autres sont entre 9,28 et 9,47 s. Cet écart
isolé vient de l'entraînement, pas de l'orchestration.

**Incidents provoqués :**

| Incident | Classique | Agentique |
|---|---|---|
| Fichier de données absent | Exception non gérée | Arrêt propre à l'étape `data`, notification |
| `train.csv` modifié après la préparation | Exception non gérée (empreinte différente) | Arrêt propre à l'étape `training`, notification |
| MinIO injoignable | Exception après 18,5 s | Arrêt propre après 18,5 s, notification |

**Synthèse :**

| Critère | Classique | Agentique |
|---|---|---|
| Temps (médiane) | 9,42 s | 9,38 s : équivalent, le coût de LangGraph est négligeable devant l'entraînement (≈ 8,6 s) |
| Détection des incidents | Les 3 | Les 3, au même endroit (les contrôles sont dans les agents) |
| Après un échec | Le script plante ; l'étape fautive se devine d'après le dernier message affiché | Étape identifiée, erreur attribuée à un agent, notification, trace des étapes réussies avec leur durée |
| Code d'orchestration | 44 lignes (phase 1 seulement) | 194 lignes (×4,4), mais qui couvrent aussi la phase 2 (contrôle d'approbation avec SHA-256 recalculé, release) et la notification d'échec ; ajouter une étape = un nœud et une arête |
| Permissions | Un seul processus détient tous les accès | Le découpage permet un compte par agent (non encore mis en place) |

**Interprétation.** L'approche agentique ne détecte pas mieux les problèmes : les contrôles
(SHA-256, validation) sont dans les agents eux-mêmes. Son apport porte sur la **conduite du
pipeline** : arrêt propre, diagnostic immédiat, notification, et séparation des responsabilités, qui
rend possible le moindre privilège. Son coût est un code d'orchestration plus long. La mesure a aussi
révélé un défaut commun aux deux approches : lorsque MinIO est en panne, le client réessaie pendant
18,5 s avant d'échouer. Une vérification de MinIO au démarrage permettrait d'échouer immédiatement.

---

## 6. Discussion et limites

- **Données.** Une seule banque portugaise, entre 2008 et 2010 : le modèle ne se généralise pas
  forcément à une autre banque ou à une autre époque. Le découpage est aléatoire, pas chronologique :
  il ne mesure pas la dérive dans le temps.
- **Variables du dernier contact.** `day`, `month` et `campaign` décrivent le contact en cours. Pour
  une vraie prédiction avant l'appel, il faut les connaître au moment où l'appel est planifié.
- **Équité.** Le modèle actuel n'est pas déployable : il ne respecte pas la règle d'équité selon
  l'âge, et aucune des corrections testées n'a été retenue. Le seuil de 0,30 du Gate reste provisoire,
  et la marge par rapport à la limite naturelle (0,244) est faible. D'autres pistes restent à explorer :
  d'autres variables, un rééquilibrage des données, d'autres modèles sous contrainte.
- **Choix du modèle.** La forêt aléatoire et le HistGradientBoosting sont à égalité en PR-AUC ; le
  choix entre les deux est peu significatif.
- **Comparaison.** Mesures sur un seul PC ; tous les essais normaux aboutissent à un FAIL du Gate
  (équité), la phase 2 n'est donc pas incluse dans les temps mesurés.
- **Stockage.** Tous les agents se connectent à MinIO avec le compte administrateur. Le moindre
  privilège demanderait un compte par agent, limité à ses buckets (par exemple, l'Agent QA en lecture
  sur `models` et en écriture sur `reports` seulement).

- **Interface de supervision.** Le nom de l'approbateur est saisi à la main, sans authentification :
  quiconque atteint l'API peut approuver. En production, il faudrait authentifier l'approbateur et
  journaliser chaque décision. Une décision est définitive pour un run : pour la changer, il faut
  produire un nouveau run. L'API lit les runs dans un dossier local (`QA_REPORTS_DIR`), pas encore dans
  MinIO ; le CORS n'autorise que `http://localhost:5173`, car l'interface n'est utilisée qu'en
  développement (ni HTTPS, ni conteneur).
- **Tests de l'interface.** Les tests Vitest simulent le serveur ; les règles d'approbation sont
  testées côté API. Les captures et vérifications de l'interface faites sur des runs de démonstration
  portent sur des données simulées.
- **Quality Gate.** Les seuils sont provisoires. L'équité est jugée sur l'écart de taux de sélection,
  sans tenir compte des groupes signalés « trop petits ». La robustesse est mesurée mais n'est pas une
  règle. Le modèle en production est aujourd'hui le modèle simulé : la comparaison sur données réelles
  démontre le mécanisme, pas un gain réel.
- **CI/CD.** Sur les machines de GitHub, le pipeline s'arrête après le Gate : il n'y a ni modèle en
  production, ni approbation, ni cluster. Le déploiement depuis la CI passe par un runner auto-hébergé
  sur le PC de démonstration : du code venu de GitHub s'y exécute avec les droits de l'utilisateur.
  Le risque est réduit (déclenchement manuel, runner arrêté hors démonstration), pas supprimé, et le
  runner exécute le code du dossier du projet, qui doit être à jour sur `main`.

- **Déploiement.** Cluster local à un nœud (minikube) : les deux répliques sont sur la même machine.
  Le registre d'images est interne au cluster, en HTTP et sans authentification ; il n'y a ni HTTPS ni
  Ingress : le service n'est accessible que par `kubectl port-forward`. Le registre du modèle en
  production ne garde qu'un niveau d'historique. L'Agent Release utilise les droits de l'utilisateur sur le
  cluster ; un compte de service limité au namespace `bank-mlops` serait préférable. L'image pèse
  694 Mo. Le modèle déployé n'est pas surveillé (dérive, latence). Enfin, le déploiement n'a été
  démontré que sur des données simulées, puisque notre vrai modèle est refusé.

---

## 7. Conclusion et perspectives

Nous avons construit un pipeline dans lequel chaque artefact est identifié par son empreinte, chaque
étape est confiée à un agent limité à son rôle, et aucun modèle ne peut être approuvé sans avoir
passé un contrôle qualité automatique. Le Quality Gate a joué son rôle : il a refusé un modèle
performant mais inéquitable. Parmi les cinq corrections testées sans toucher au jeu de test, seule
une règle de décision fondée sur l'âge respectait toutes les exigences ; l'équipe a préféré ne pas
l'adopter et laisser le modèle bloqué. Un pipeline MLOps ne garantit pas qu'un bon modèle existe :
il garantit qu'un modèle non conforme ne parte pas en production. Quand un modèle passe le Gate et qu'un humain l'approuve, la chaîne va jusqu'au bout : l'Agent
Release l'a poussé dans un registre et déployé progressivement sur Kubernetes, avec retour arrière
automatique, comme nous l'avons montré sur des données simulées ; le tout se déclenche depuis la
CI/CD. La comparaison
mesurée montre que l'orchestration agentique ne coûte rien en temps d'exécution et apporte surtout
un arrêt propre et un diagnostic clair en cas d'échec.

**Perspectives :**
- trouver un modèle qui respecte à la fois les règles de performance et d'équité ;
- un compte MinIO par agent, un compte de service Kubernetes limité pour l'Agent Release, et
  l'authentification de l'approbateur ;
- un registre d'images authentifié, HTTPS, et un cluster à plusieurs nœuds ;
- faire de la robustesse une règle du Quality Gate, avec un seuil décidé en équipe ;
- vérifier MinIO au démarrage du pipeline ;
- surveiller le modèle en production (dérive des données, stabilité de l'équité) ;
- remplacer le découpage aléatoire par un découpage chronologique.

---

## 8. Reproduire les résultats

Les instructions complètes sont dans le `README.md`. L'essentiel, sous Windows (PowerShell) :

```powershell
python -m pip install -r requirements.txt ; python -m pytest -q          # 194 tests
docker compose up -d ; python -m src.storage.init_buckets                # MinIO + buckets
python -m src.orchestration.run pipeline                                 # phase 1 (bank-full.csv)
python -m src.data.deposit data/raw/bank.csv                             # dépôt dans MinIO
python -m src.orchestration.run pipeline --raw s3://datasets/incoming/bank.csv
python -m src.orchestration.run release --run-id <run_id>                # phase 2
python -m src.data.simulated_dataset                                     # données simulées
python -m src.orchestration.run pipeline --raw data/raw/simulated_bank.csv
minikube addons enable registry                                          # registre d'images
$env:RELEASE_TARGET = "minikube" ; python -m src.orchestration.run release --run-id <run approuvé>
python -m src.orchestration.run rollback                                 # retour arrière
python -m src.comparison.benchmark --repeats 5                           # classique / agentique
python -m src.reporting.figures --data-dir artifacts/data/<sha256>       # figures
python -m src.reporting.report_pdf                                       # rapport en PDF
```

Le jeu de données s'obtient sur l'UCI Machine Learning Repository [1] : fichier `bank-full.csv`
de l'archive « Bank Marketing » (SHA-256 commençant par `d1513ec6`).

---

## 9. Références

1. S. Moro, P. Cortez, P. Rita. *A data-driven approach to predict the success of bank
   telemarketing.* Decision Support Systems, 62, 22-31, 2014. Jeu de données : S. Moro, P. Rita,
   P. Cortez, « Bank Marketing », UCI Machine Learning Repository, 2014, doi:10.24432/C5K306
   (nous utilisons le fichier `bank-full.csv`, version à 17 attributs).
2. D. Sculley, G. Holt, D. Golovin, E. Davydov, T. Phillips, D. Ebner, V. Chaudhary, M. Young,
   J.-F. Crespo, D. Dennison. *Hidden Technical Debt in Machine Learning Systems.* Advances in Neural
   Information Processing Systems 28 (NeurIPS), 2503-2511, 2015.
3. D. Kreuzberger, N. Kühl, S. Hirschl. *Machine Learning Operations (MLOps): Overview, Definition,
   and Architecture.* IEEE Access, 11, 31866-31879, 2023.
4. E. Breck, S. Cai, E. Nielsen, M. Salib, D. Sculley. *The ML Test Score: A Rubric for ML
   Production Readiness and Technical Debt Reduction.* IEEE International Conference on Big Data,
   1123-1132, 2017.
5. MLflow. Documentation officielle, https://mlflow.org/docs/latest/ (version utilisée : 2.17.2),
   consultée en décembre 2026.
6. LangChain. LangGraph, documentation officielle, https://langchain-ai.github.io/langgraph/
   (version utilisée : 1.3.2), consultée en décembre 2026.
7. T. Saito, M. Rehmsmeier. *The Precision-Recall Plot Is More Informative than the ROC Plot When
   Evaluating Binary Classifiers on Imbalanced Datasets.* PLOS ONE, 10(3), e0118432, 2015.
8. S. Kaufman, S. Rosset, C. Perlich, O. Stitelman. *Leakage in Data Mining: Formulation, Detection,
   and Avoidance.* ACM Transactions on Knowledge Discovery from Data, 6(4), article 15, 2012.
9. M. Hardt, E. Price, N. Srebro. *Equality of Opportunity in Supervised Learning.* Advances in
   Neural Information Processing Systems 29 (NeurIPS), 3315-3323, 2016.
10. S. Bird, M. Dudík, R. Edgar, B. Horn, R. Lutz, V. Milan, M. Sameki, H. Wallach, K. Walker.
    *Fairlearn: A toolkit for assessing and improving fairness in AI.* Microsoft, rapport technique
    MSR-TR-2020-32, 2020.
11. F. Pedregosa et al. *Scikit-learn: Machine Learning in Python.* Journal of Machine Learning
    Research, 12, 2825-2830, 2011.
12. B. Green. *The flaws of policies requiring human oversight of government algorithms.* Computer
    Law & Security Review, 45, 105681, 2022.
13. R. Parasuraman, D. Manzey. *Complacency and Bias in Human Use of Automation: An Attentional
    Integration.* Human Factors, 52(3), 381-410, 2010.
14. Règlement (UE) 2024/1689 du Parlement européen et du Conseil du 13 juin 2024 établissant des
    règles harmonisées concernant l'intelligence artificielle, article 14 « Contrôle humain ».
    Journal officiel de l'Union européenne, L, 12 juillet 2024.
15. J. Humble, D. Farley. *Continuous Delivery: Reliable Software Releases through Build, Test, and
    Deployment Automation.* Addison-Wesley, 2010.
16. A. Agarwal, A. Beygelzimer, M. Dudík, J. Langford, H. Wallach. *A Reductions Approach to Fair
    Classification.* Proceedings of the 35th International Conference on Machine Learning (ICML),
    PMLR 80, 60-69, 2018.
