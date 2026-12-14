# Notes de soutenance — Membre 1 (Data & Machine Learning)

Fiche de révision. Les étapes et les preuves détaillées sont dans `compte_rendu_etapes.md`.

## 1. Ma partie en 30 secondes

> Je prépare les données et j'entraîne le modèle. Le dataset est d'abord validé, identifié par une
> empreinte SHA-256, nettoyé, puis séparé en train et test. Ensuite, je compare plusieurs modèles
> pour prédire quels clients souscriront à un dépôt à terme, **avant** de les appeler.

## 1 bis. Le cas d'utilisation en 1 minute

> Une banque veut appeler en priorité les clients qui ont des chances de souscrire. Le data
> scientist dépose un fichier et lance le pipeline. L'Agent Data le valide et l'identifie par son
> SHA-256, l'Agent Training choisit le meilleur modèle, l'Agent QA et le Gate vérifient performances,
> fuite et équité. Si c'est PASS, un responsable humain approuve **ce modèle précis**, puis l'Agent
> Release revérifie tout et le déploie sur Kubernetes. À la moindre anomalie (fichier invalide,
> modèle inéquitable, approbation absente, modèle remplacé, panne), le pipeline s'arrête et notifie.

- **Acteurs** : data scientist, responsable de validation, 5 agents, application de campagne.
- **« Où est l'intelligence des agents ? »** → dans les vérifications et le routage, pas dans un LLM :
  chaque agent a un seul rôle, des droits limités, et contrôle ce qu'il reçoit ; LangGraph choisit
  la suite (continuer, attendre l'humain, arrêter). Décisions reproductibles et vérifiables.
- **Test sur un second fichier** : `bank.csv` (UCI, 4 521 clients, échantillon de `bank-full`) passe
  dans les agents sans modification ; Gate FAIL (PR-AUC 0,359, écart âge 0,728). L'archive officielle
  confirme que notre `bank-full.csv` est l'original (SHA-256 `d1513ec6…`).

## 1 ter. Ce que le sujet demande, point par point (si le professeur suit le PDF)

| Le PDF demande | Où c'est chez nous |
|---|---|
| Jeu de données déposé dans MinIO | `python -m src.data.deposit` → `datasets/incoming/` ; l'Agent Data lit `s3://datasets/incoming/…` |
| Data : manquants, doublons, anomalies, hash | Agent Data, SHA-256, `datasets/raw/<sha>/` |
| Training : graines fixées, dépendances figées, MLflow | `random_state=42`, `requirements.txt`, MLflow |
| QA : comparaison au modèle en production, robustesse, équité | `models/production.json` évalué sur le même test ; bruit + catégories inconnues ; Fairlearn |
| Quality Gate déclaratif | `config/quality_gate.yaml` |
| Échec d'un agent → arrêt + notification | `failure.json`, job GitHub en échec |
| Pipeline déclenché par la CI/CD | `pipeline.yml` (chaque fusion) ; `pipeline-pc-a.yml` (jusqu'au déploiement) |
| Registre de modèles : dataset, code, métriques, auteur | `training_result.json` : SHA-256 des données, `git_commit`, métriques, `author` |
| IHM + bouton d'approbation | Interface React |
| Release : build, push, Kubernetes, progressif, rollback, rapport | Image → registre `localhost:5000` → 2 répliques remplacées une à une → `rollout undo` automatique ; trace + `production.json` |
| Seul Release touche le cluster, après approbation | Contrôle d'approbation + SHA-256, test « modèle rejeté jamais déployé » |
| Comparaison agentique / classique | Section 5 du rapport |

À dire si on me demande « avez-vous tout fait ? » : « Oui, et chaque point a été vérifié sur le vrai
cluster le 14/12 : un rollback réel avec une version volontairement cassée, et une régression réelle
détectée sur `bank.csv`. Deux points restent partiels et sont écrits dans les limites : la robustesse
est mesurée mais n'est pas une règle du Gate, et le déploiement depuis la CI passe par un runner sur
notre PC. »

## 2. Chiffres à connaître

| Élément | Valeur |
|---|---|
| Dataset brut | 45 211 clients, 17 colonnes |
| Valeurs manquantes (NaN) / lignes dupliquées | 0 / 0 |
| Clients qui souscrivent (`yes`) | 5 289, soit 11,70 % (environ 1 sur 9) |
| Train / test | 36 168 / 9 043 lignes (80 % / 20 %) |
| Variables utilisées par le modèle | 15 (6 numériques, 9 catégorielles) |
| Début du SHA-256 du dataset brut | `d1513ec6` |

## 3. Données : les idées clés

**Fuite de données (`duration`)**
La durée de l'appel n'est connue qu'après l'appel. La garder donnerait de très bons scores en test,
mais un modèle inutilisable en réalité. Je l'ai donc supprimée.

**SHA-256**
C'est l'empreinte numérique du fichier : si un seul octet change, elle change complètement. Elle
permet de vérifier quel fichier exact a servi à l'entraînement. Je l'ai contrôlée avec un outil
indépendant de mon code, `Get-FileHash` de Windows : même résultat.

**Fins de ligne LF**
Windows et Linux ne terminent pas les lignes de la même façon. J'impose un seul format pour que
le même dataset donne la même empreinte sur toutes les machines.

**Valeurs `unknown`**
Elles sont gardées comme une catégorie à part entière. `poutcome` en contient 81,75 %, surtout
parce que la plupart des clients n'avaient jamais été contactés : c'est une information utile.

**Doublons**
Une même ligne présente dans le train et dans le test fausserait l'évaluation. Le contrôle en a
trouvé 0, mais il protège le pipeline si le dataset change.

**Split stratifié et seed 42**
Le train et le test contiennent la même proportion de `yes` (11,70 %). La seed fixe permet de
retrouver exactement le même découpage à chaque exécution.

**Arrêt en cas d'erreur**
Si le dataset est invalide, la préparation s'arrête avant d'écrire le moindre fichier.

## 4. Modèles : les idées clés

**Baseline**
Un modèle naïf qui répond toujours « no ». C'est le niveau minimum à battre.

**Pipeline scikit-learn**
Le prétraitement et le modèle forment un seul objet. La normalisation et l'encodage sont appris
uniquement sur les données d'entraînement, ce qui évite une fuite de données.

**One-hot encoding**
Transforme une catégorie, comme `job`, en colonnes de 0 et de 1. Une catégorie jamais vue ne fait
pas planter le modèle.

**`class_weight="balanced"`**
Donne plus de poids aux erreurs sur les `yes`, qui sont rares.

**Validation croisée**
Le train est découpé en 5 parties. Le modèle apprend sur 4, est évalué sur la 5e, et on recommence
5 fois. Le résultat dépend moins du hasard qu'avec un seul découpage.

**Jeu de test réservé**
`test.csv` ne sert pas à choisir le modèle. L'utiliser pour ce choix rendrait le score final trop
optimiste.

| Métrique | Question à laquelle elle répond |
|---|---|
| Precision | Parmi les clients que le modèle conseille d'appeler, combien souscrivent ? |
| Recall | Parmi tous les clients qui souscriraient, combien le modèle en trouve-t-il ? |
| F1 | Quel est l'équilibre entre precision et recall ? |
| PR-AUC | Le modèle classe-t-il bien les `yes` en tête ? (hasard : environ 0,117) |

**Mes résultats** (moyennes en validation croisée sur le train, pas encore les scores finaux)

| Métrique | Baseline | Régression logistique | Random Forest | Gradient Boosting |
|---|---|---|---|---|
| F1 | 0,000 | 0,373 | 0,474 | 0,450 |
| Precision | 0,000 | 0,266 | 0,437 | 0,354 |
| Recall | 0,000 | 0,622 | 0,519 | 0,617 |
| PR-AUC | 0,117 | 0,399 | 0,442 | 0,445 |
| ROC-AUC | 0,500 | 0,764 | 0,794 | 0,797 |
| Accuracy | 0,883 | 0,755 | 0,865 | 0,823 |

**Random Forest et Gradient Boosting**
La Random Forest fait la moyenne de 300 arbres de décision. Dans le Gradient Boosting, chaque arbre
corrige les erreurs des précédents. Les deux peuvent apprendre des combinaisons de variables.

**Sont-ils vraiment différents ?**
En PR-AUC, ils sont à égalité : l'écart est de 0,003 et presque nul avec d'autres découpages. Au
seuil de 0,5, le Gradient Boosting trouve plus de clients intéressés et la Random Forest fait moins
d'appels inutiles. Cette différence dépend surtout du seuil de décision, qui peut être réglé.

À dire à l'oral : « La régression logistique retrouve 62 % des clients intéressés. Quand elle
conseille un appel, elle a raison environ 1 fois sur 4, contre 1 sur 9 si on appelait au hasard. »

**Modèle final et scores sur le jeu de test** (Gradient Boosting)

| F1 | Precision | Recall | PR-AUC | ROC-AUC |
|---|---|---|---|---|
| 0,459 | 0,358 | 0,639 | 0,463 | 0,806 |

À dire à l'oral : « Sur 9 043 clients jamais vus, le modèle retrouve 64 % des clients intéressés.
Quand il conseille un appel, il a raison environ 1 fois sur 3, contre 1 sur 9 au hasard. »

Les scores de test sont proches de ceux de la validation croisée : le modèle se comporte bien de la
même façon sur des clients nouveaux.

**MLflow**
C'est le carnet de laboratoire du projet : il garde les paramètres, les scores et le modèle de
chaque entraînement.

**SHA-256 du modèle**
L'humain approuve un fichier précis, identifié par son empreinte. Si le fichier change,
l'approbation n'est plus valable.

**Équité : un problème réel détecté**
Le modèle conseille d'appeler 77 % des 60 ans et plus, mais seulement 14 % des 45-59 ans. Les plus
âgés souscrivent vraiment plus souvent (33 % contre 10 %), mais le modèle amplifie cet écart. Lors
d'un essai, le Quality Gate a donc refusé le modèle.

**Ce que nous avons essayé (étape A-4.4) et ce que l'équipe a décidé (D15)**
- Limite naturelle : même un modèle parfait aurait un écart de 0,24, car les taux réels diffèrent.
- 5 corrections testées, toutes choisies sur le train (hors-pli), le test jamais utilisé pour choisir :
  seuil unique (jamais conforme), retrait de `age` (écart 0,52 : l'âge se devine via `job=retired`),
  ThresholdOptimizer (F1 0,37), ExponentiatedGradient (équité imposée pendant l'entraînement : au
  mieux PR-AUC 0,30 < 0,40), seuils par tranche d'âge (seule option conforme : écart 0,635 → 0,239,
  mais recall 0,639 → 0,508 et règle de décision fondée sur l'âge).
- **Décision de l'équipe : aucune correction retenue, le modèle reste bloqué par le Gate.** Raison :
  une règle de décision qui dépend directement d'une caractéristique sensible, même en prospection,
  demande un accord unanime ; nous ne l'avions pas. Deux membres y étaient favorables, un non.
- Le message à faire passer : un pipeline MLOps ne garantit pas qu'un bon modèle existe, il garantit
  qu'un modèle non conforme ne part pas en production. C'est exactement ce qui s'est passé.

**Mes agents (Data et Training)**
Ce sont deux fonctions que LangGraph appelle à tour de rôle. Chacune reçoit l'état partagé du
pipeline, fait son travail, envoie ses fichiers dans MinIO et renvoie seulement ce qu'elle a changé.
En cas d'erreur, elle ne plante pas : elle renvoie `status="failed"`, et le graphe s'arrête.
L'Agent Training vérifie que le modèle a été entraîné sur le dataset annoncé (même SHA-256).
Les tests remplacent MinIO par une fausse fonction d'envoi : on vérifie quoi est envoyé et où,
sans serveur.

## 5. Questions possibles du professeur

**Pourquoi ne pas utiliser l'accuracy ?**
Parce que les classes sont déséquilibrées. Répondre toujours « no » donne 88,3 % d'accuracy sans
trouver un seul client intéressé.

**Un modèle peut-il être meilleur avec une accuracy plus basse ?**
Oui. La baseline ne trouve aucun souscripteur : son recall est de 0. Un modèle utile en trouve, au
prix de fausses alertes qui font baisser l'accuracy. Pour la banque, trouver des clients
intéressés vaut mieux que de n'appeler personne.

**Pourquoi ne pas normaliser avant de séparer train et test ?**
La moyenne et l'écart-type seraient calculés en partie sur le test. Le modèle profiterait
d'informations qu'il n'est pas censé connaître.

**Pourquoi un doublon n'arrête-t-il pas le pipeline ?**
Il est facile à supprimer et ne rend pas le dataset inutilisable. Une colonne manquante, en
revanche, bloque tout.

**À quoi servent les tests automatiques ?**
À détecter tout de suite une erreur. Exemple vécu : un test a échoué parce que mon fichier n'était
pas enregistré. Sans lui, je ne l'aurais peut-être pas vu.

**Comment prouver que le travail est reproductible ?**
Un test lance deux fois la préparation et vérifie que les fichiers ont la même empreinte SHA-256.

**Pourquoi les données ne sont-elles pas sur GitHub ?**
GitHub sert au code. Les données sont destinées à MinIO, et leur empreinte permet de les vérifier.

**Le même entraînement donne-t-il le même fichier sur tous les PC ?**
Sur mon PC, oui. Sur un autre, l'empreinte peut changer, car le fichier enregistre le nombre de
threads du processeur. Les prédictions étaient identiques lors de mon essai. C'est pourquoi on
transmet le modèle approuvé au lieu de le réentraîner ailleurs.

**Pourquoi ne pas simplement relever le seuil d'équité du Gate à 0,70 ?**
Ce serait changer la règle pour que le modèle passe : le Gate ne protégerait plus rien. On a gardé
la règle, et le modèle reste refusé tant qu'on n'a pas mieux.

**La parité démographique est-elle la bonne mesure ?**
Pas forcément : elle demande le même taux de sélection partout, alors que les taux réels
diffèrent. L'égalité des chances (même recall dans chaque groupe) tient compte de la réalité.
Avec les seuils par âge, l'écart de recall passe aussi de 0,39 à 0,16.

**À quoi sert GitHub Actions dans votre projet ?**
À chaque PR, GitHub lance tous les tests sur une machine Linux neuve : 133 tests Python et 8 tests
React, plus la compilation. Une PR qui casse quelque chose apparaît en rouge avant d'être fusionnée.
Ça prouve aussi que le projet ne marche pas « seulement sur mon PC » : la machine part de zéro et
installe les versions fixées dans `requirements.txt`. Le workflow n'a que le droit de lire le code
(moindre privilège).

**L'approche agentique est-elle plus lente ?**
Non, pas de façon mesurable : 9,38 s contre 9,42 s (médianes sur 5 exécutions, graphe officiel). L'entraînement
prend à lui seul environ 8,6 s ; le coût de LangGraph est négligeable à côté.

**Alors, qu'apporte-t-elle vraiment ?**
Pas une meilleure détection : les deux approches repèrent les mêmes incidents, au même endroit, car
les contrôles (SHA-256, validation) sont dans les agents eux-mêmes. La différence est ce qui se
passe **après** la détection. Le script classique plante avec une exception, et il faut deviner
l'étape fautive. Le graphe s'arrête proprement, dit quelle étape a échoué et pourquoi, écrit une
notification, et garde la trace de ce qui a réussi avant (avec les durées).

**Et le prix à payer ?**
Plus de code d'orchestration (194 lignes contre 44), mais il couvre aussi l'approbation, le
release et la notification, que le script classique n'a pas. En échange, ajouter une étape revient
à ajouter un nœud et une arête, sans toucher au reste.

**Un défaut découvert grâce à la mesure ?**
Quand MinIO est en panne, les deux approches attendent 18,5 s avant d'échouer (le client MinIO
réessaie). On pourrait vérifier MinIO dès le démarrage pour échouer tout de suite.

## 6. Limites à reconnaître

- Les données viennent d'une seule banque portugaise (2008-2010) : le modèle ne se généralise pas
  forcément à une autre banque ou à une autre époque.
- Le découpage est aléatoire et non chronologique : il ne mesure pas l'évolution dans le temps.
- `day`, `month` et `campaign` décrivent le dernier contact. Pour une vraie prédiction avant
  l'appel, il faut les connaître au moment où l'appel est planifié.

**Pourquoi ne pas avoir adopté les seuils par âge, puisqu'ils passaient le Gate ?**
Parce que respecter les chiffres ne suffit pas : la règle « on n'appelle les 60+ qu'au-dessus de
0,825 » traite les clients différemment selon leur âge. L'équipe n'était pas unanime ; nous avons
choisi la prudence et documenté l'expérience. C'est un choix humain, que l'outil ne peut pas faire.

**Alors votre démo ne déploie rien ?**
Le vrai modèle est bloqué, et c'est voulu. Le chemin « approbation → déploiement » est prouvé par
les tests automatiques (approbation valide, rejet, attente, modèle remplacé après approbation → refusé)
et par les runs de démonstration de l'interface, signalés « données simulées ».
