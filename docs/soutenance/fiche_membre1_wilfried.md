# Fiche individuelle — Wilfried AGBODJIVE (membre 1)

**Données, modèle, équité, intégration, déploiement — Projet 4, pipeline MLOps multi-agents**

| | |
|---|---|
| Rôle prévu | Membre 1 : Agent Data, Agent Training, MLflow |
| Rôle réellement tenu | Le rôle prévu, plus l'intégration du pipeline, la CI, la comparaison classique/agentique, la rédaction du rapport, le déploiement (D16) et la mise en conformité avec le sujet (D17) |
| PC / compte GitHub | PC A / `agbodjivewe` (propriétaire du dépôt) |
| À présenter | Séquences 1, 2, 3, 6, 10, 12 de `docs/demo.md` ; appui sur la 9 |

---

## 1. Ta partie en une minute (à savoir par cœur)

> « J'ai construit les deux premiers agents. L'**Agent Data** vérifie le fichier (schéma, types,
> doublons), l'identifie par son **empreinte SHA-256**, retire `duration` qui provoque une fuite de
> données, et fait un découpage 80/20 stratifié reproductible. L'**Agent Training** compare quatre
> modèles en validation croisée à 5 plis, garde le meilleur selon la **PR-AUC**, et trace tout dans
> **MLflow**. J'ai mené l'analyse d'équité : cinq corrections testées, aucune retenue (décision D15).
> J'ai ensuite relié tous les agents dans le graphe LangGraph, mesuré l'approche agentique face à un
> script classique, et, sur passation de Freddy, réalisé le déploiement Kubernetes. »

## 2. Ce que tu as fait — les preuves dans Git

| Date | Travail | Preuve (commit / PR) |
|---|---|---|
| 12/11 | Module de validation des données + 17 tests | `04699af`, PR #1 |
| 28/11 | Empreinte SHA-256 du dataset, détection des doublons | `c3e760c` |
| 07/12 | Nettoyage, découpage stratifié, métadonnées ; 4 modèles candidats ; entraînement MLflow | `5f2b1fc`, `7bf25cc`, `1270ea3`, `d05027f`, PR #2 |
| 11/12 | Agents Data et Training comme nœuds LangGraph | `052a371`, PR #7 |
| 12/12 | Contrat d'état partagé n°2 ; analyse d'équité (seuils par âge, hors-pli) ; test réel avec MinIO | `43cabfb`, `e5d1854`, `51f77b3` |
| 13/12 | Intégration continue GitHub Actions | `dff0320`, PR #9 |
| 13/12 | Comparaison classique / agentique, figures, brouillon du rapport | `ab77e83`, `c7f1233`, PR #10 |
| 13/12 | Graphe officiel à deux phases avec les vrais agents ; décision D15 ; script de démo | `f1d0e95`, `a13a9c5`, `e9422f3`, PR #11 |
| 14/12 | Service de prédiction ; API de pilotage (travail de Freddy intégré) ; déploiement Kubernetes ; README | PR #16, #17, #18, #19 |
| 14/12 | Conformité au sujet : CI/CD qui lance le pipeline, modèle en production, robustesse, registre, rollback ; licence ; publication | PR #20, #21, #22 |
| 14/12 | Rapport final, figures renumérotées, rapport en PDF | `18b0d0e` |

**Relectures faites :** PR #4 (QA de Mouhamed : modifications demandées puis approuvée), #8 (interface
React : approuvée après essai réel), #12 (Agent Release de Freddy : approuvée), #13 (sections du rapport
de Mouhamed : modifications demandées, corrigées dans la #11).

## 3. Ce que les autres ont fait — ne pas te l'attribuer

| Élément | Auteur |
|---|---|
| MinIO (Docker Compose, buckets), client MinIO `upload_file` / `download_file` | Freddy (PR #3, #5) |
| Premier squelette LangGraph (Gate → approbation → autorisation) | Freddy (PR #6) |
| Agent Release : vérification Gate + approbation + SHA-256 | Freddy (PR #12) |
| Routes de l'API de pilotage (`/api/pipeline`, `/api/release`) | Freddy (écrites par lui, intégrées par toi en #17, avec co-auteur) |
| Agent QA, Quality Gate YAML, équité (Fairlearn), approbation liée au SHA-256 | Mouhamed (PR #4) |
| Interface React + API QA, tests Vitest, captures, sections 2.6 / 3.4 / 4.5 / 6 du rapport | Mouhamed (PR #8, #13) |

Quand on te demande « qui a fait quoi », dis-le simplement : tu as intégré et prolongé leurs parties,
tu ne les as pas écrites.

## 4. Comprendre ta partie

**Le SHA-256.** Une empreinte de 64 caractères calculée sur les octets du fichier. Si un seul octet
change, l'empreinte change complètement. On s'en sert trois fois : pour nommer la version du dataset
(`datasets/raw/<sha>/`), pour que l'Agent Training refuse un `train.csv` modifié, et pour lier
l'approbation humaine à un modèle précis. Fichier : `src/data/data_versioning.py`.

**La fuite de données (`duration`).** C'est la durée de l'appel : on ne la connaît qu'après avoir
appelé. Un modèle qui l'utilise a d'excellents scores en test mais ne sert à rien pour choisir qui
appeler. Elle est retirée dans `src/data/data_preparation.py`, et l'Agent QA vérifie qu'elle n'est
pas revenue.

**Le découpage stratifié.** 80 % entraînement, 20 % test, avec la même part de « yes » (11,70 %)
des deux côtés, graine 42 : 36 168 / 9 043 lignes. Le test ne sert **qu'une fois**, à la fin.

**La PR-AUC.** Avec 11,7 % de « yes », répondre « non » à tout le monde donne 88 % d'accuracy : la
mesure ne vaut rien. La PR-AUC résume précision et rappel sur la classe rare, pour tous les seuils.
Repère : un classement au hasard vaut 0,117.

**La validation croisée.** Le train est coupé en 5 ; on entraîne sur 4 parts et on évalue sur la
5e, cinq fois. Le modèle est choisi sur cette moyenne, jamais sur le test. Fichier :
`src/models/model_pipeline.py`.

**MLflow.** Chaque entraînement est un run, avec un sous-run par modèle candidat : paramètres,
métriques, fichier du modèle. La fiche `training_result.json` contient aussi le commit Git, l'auteur
et les empreintes des données (`src/models/train.py`, `src/models/provenance.py`).

**L'équité.** Le modèle sélectionne 77 % des 60 ans et plus contre 14 % des 45-59 ans : écart de
0,635, la règle du Gate demande ≤ 0,30. Cinq corrections testées, toutes choisies sur le train
(prédictions hors-pli). Seuls des seuils par tranche d'âge passaient (écart 0,239), mais la décision
dépendait alors explicitement de l'âge et le rappel baissait (0,639 → 0,508). Pas d'unanimité :
option prudente, D15, le modèle reste bloqué.

**LangGraph et les deux phases.** Phase 1 : Data → Training → QA/Gate, puis arrêt (attente humaine
ou refus). Phase 2, lancée après l'approbation : contrôle de l'approbation → Release. On coupe en deux
parce qu'une approbation peut prendre des heures. Fichiers : `src/orchestration/graph.py`, `nodes.py`.

**Le déploiement (D16), si on te le demande.** Image Docker → registre du cluster → Kubernetes,
2 répliques remplacées une par une, retour automatique (`rollout undo`) si la nouvelle version ne
démarre pas. Testé pour de vrai avec une version volontairement cassée. Fichier : `src/release/deploy.py`.
C'est Freddy qui présente cette séquence ; tu n'interviens que s'il te le demande.

## 5. Chiffres à connaître

| Élément | Valeur |
|---|---|
| Dataset | `bank-full.csv` : 45 211 clients, 17 colonnes, 11,70 % de « yes », SHA-256 `d1513ec6…` |
| Meilleur modèle (test) | HistGradientBoosting : F1 0,459 ; précision 0,358 ; rappel 0,639 ; PR-AUC 0,463 |
| Quality Gate | FAIL, 8 règles sur 9 ; équité selon l'âge 0,635 > 0,30 |
| Classique / agentique | Médianes 9,42 s / 9,38 s ; 3 incidents : le script plante, le graphe s'arrête et notifie |
| Robustesse | PR-AUC −0,020 (bruit) et −0,022 (catégories inconnues) |
| Autre fichier UCI | `bank.csv` : agents OK, Gate FAIL (PR-AUC 0,359), régression du rappel détectée |
| Tests | 194 tests Python, CI verte |

## 6. Questions probables et réponses

- **Pourquoi retirer `duration` ?** → Connue seulement après l'appel : fuite de données.
- **Pourquoi la PR-AUC ?** → Classe rare (11,7 %) : l'accuracy est trompeuse ; la PR-AUC ne dépend
  pas du seuil.
- **Le test a-t-il servi à choisir quelque chose ?** → Non : modèle et corrections choisis en
  validation croisée sur le train.
- **Pourquoi ne pas avoir gardé les seuils par âge ?** → Décision explicitement fondée sur l'âge,
  rappel plus bas, pas d'unanimité : D15.
- **Un pipeline qui refuse votre meilleur modèle, c'est un échec ?** → Non, c'est son rôle : il
  empêche un modèle inéquitable de partir en production.
- **Où est l'intelligence des agents ?** → Ce ne sont pas des LLM : chaque agent a un rôle, des droits
  limités et vérifie ce qu'il reçoit ; LangGraph décide de la suite. Décisions reproductibles.
- **Votre entraînement est-il reproductible ?** → Graine 42, dépendances figées : même modèle, mêmes
  scores (F1 0,4592 à chaque run, y compris lancé depuis GitHub).
- **Qu'apporte l'approche agentique ?** → Pas de vitesse (temps égal), mais un arrêt propre, l'étape
  fautive identifiée, une notification, et des rôles séparés.
- **Le pipeline est-il déclenché par la CI/CD ?** → Oui : à chaque fusion dans `main`, et à la demande
  jusqu'au déploiement sur notre PC.

## 7. Pièges à éviter

- Ne jamais présenter les résultats du jeu **simulé** comme des résultats sur la banque.
- Ne pas dire « déployé en production » : c'est un cluster local (minikube).
- Ne pas répondre à la place de Freddy ou de Mouhamed sur leurs parties ; compléter seulement par un
  fait précis.
- Si l'on te demande si vous avez utilisé des outils d'IA pour coder ou rédiger : réponds honnêtement,
  et montre que tu sais expliquer chaque fichier de ta partie.
- Si tu ne sais pas : « Nous ne l'avons pas mesuré ». Jamais un chiffre inventé.
