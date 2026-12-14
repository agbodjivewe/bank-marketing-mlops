# Fiche individuelle — Mouhamed DIAGNE (membre 3)

**Contrôle qualité, Quality Gate, approbation humaine, interface — Projet 4, pipeline MLOps multi-agents**

| | |
|---|---|
| Rôle prévu | Membre 3 : Agent QA, Quality Gate, interface d'approbation |
| Rôle réellement tenu | Le rôle prévu, en entier : Agent QA (métriques, fuite, régression, équité), Quality Gate déclaratif, approbation liée au SHA-256, interface (Streamlit puis React) avec son API, tests, sections du rapport. Deux ajouts dans ton domaine ont été faits par Wilfried pour suivre le sujet (D17) : la comparaison au modèle en production et la robustesse |
| PC / compte GitHub | PC C / `Mouhamed-Diagne` |
| À présenter | Séquences 5 (interface) et 11 (CI/CD) de `docs/demo.md` |

---

## 1. Ta partie en une minute (à savoir par cœur)

> « Mon agent contrôle la qualité. L'**Agent QA** évalue le modèle sur le jeu de test : métriques,
> recherche de variables interdites (fuite), non-régression et **équité** par tranche d'âge et par
> situation familiale. Le **Quality Gate** applique des règles écrites dans un fichier YAML : il les
> évalue toutes et ne dit PASS que si toutes passent. Ensuite, un humain approuve ou rejette dans
> l'**interface React**. L'approbation est liée à l'**empreinte SHA-256** du modèle : on ne peut pas
> approuver un modèle et en déployer un autre. Toutes les règles sont appliquées par le serveur, pas
> par le navigateur. »

## 2. Ce que tu as fait — les preuves dans Git

| Date | Travail | Preuve (commit / PR) |
|---|---|---|
| 12/11 | Contrat d'intégration n°1 (format de `qa_report.json` et `gate_decision.json`) | `061c2f3` |
| 12/11 | Métriques, détection de fuite, régression, équité, chacun avec ses tests | `af1b09e`, `df3b084`, `4045f8f`, `1e02676` |
| 12/11 | Quality Gate déclaratif (YAML) ; approbation humaine liée au SHA-256 ; Agent QA | `90746a7`, `e2bd656`, `7980efd` |
| 12/11 | Couche de données de l'interface et générateur de runs de démonstration | `6e5f90c` |
| 17/11 | Interface Streamlit avec approbation | `0beb5ff` |
| 11/12 | Partie QA fusionnée dans `main` ; Streamlit retiré au profit de React | PR #4 (`d3adcff`), `9b9d1ca` |
| 12/12 | Interface **React** + API **FastAPI** (routes QA) ; tests Vitest ; documentation | `b10fb55`, `3bee33e`, `266dece`, PR #8 |
| 13/12 | Sections du rapport 2.6, 3.4, 4.5 et 6 ; références 12 à 15 ; captures de l'interface | `6348430`, `795bcac`, PR #13 |
| 13/12 | Journal des étapes du membre 3, décision D13, limites ; relecture de la PR #14 | `761e8ac`, PR #14 approuvée |

## 3. Ce que les autres ont fait autour de ta partie — à connaître, sans te l'attribuer

| Élément | Auteur |
|---|---|
| **Comparaison au modèle en production** : le modèle déployé est rechargé et évalué sur le même `test.csv` ; c'est maintenant la référence de ta règle `no_regression` | Wilfried (PR #20, D17) — `src/comparison/steps.py`, `src/models/registry.py` |
| **Test de robustesse** : bruit sur les variables numériques, catégories inconnues | Wilfried (PR #20, D17) — `src/qa/robustness.py` |
| Branchement de l'Agent QA dans le graphe LangGraph | Wilfried (PR #11) |
| Workflow CI (tests Python + frontend) et workflows qui lancent le pipeline | Wilfried (PR #9, #20) |

⚠️ **Relis `src/qa/robustness.py` et `_production_baseline` dans `src/comparison/steps.py`** : ils
touchent à ta partie, et D17 attend ton accord. La robustesse est **mesurée mais n'est pas une règle**
du Gate : en faire une règle est une décision d'équipe.

## 4. Comprendre ta partie

**Les règles du Gate** (`config/quality_gate.yaml`) :

| Règle | Seuil |
|---|---|
| L'Agent QA a réussi | `status == success` |
| F1 / précision / rappel / PR-AUC | ≥ 0,40 / 0,30 / 0,40 / 0,40 |
| Aucune variable interdite (`duration`) | obligatoire |
| Pas de régression par rapport au modèle en production | baisse ≤ 0,02 sur F1, précision, rappel, PR-AUC |
| Écart de taux de sélection entre tranches d'âge | ≤ 0,30 |
| Écart de taux de sélection selon la situation familiale | ≤ 0,30 |

**Pourquoi un fichier YAML.** Changer un seuil ne demande pas de toucher au code, et le fichier est
versionné : chaque décision du Gate enregistre l'**empreinte de la configuration** utilisée. On sait
donc toujours avec quels seuils un modèle a été jugé.

**L'équité.** Les clients sont classés en tranches d'âge (<30, 30-44, 45-59, 60+) et par situation
familiale. La **parité démographique** compare la part de clients sélectionnés dans chaque groupe :
c'est ce que juge le Gate. L'**égalité des chances** compare le rappel entre groupes : elle est
affichée, pas jugée. Les deux ne peuvent pas être satisfaites ensemble quand les taux réels de
souscription diffèrent entre groupes. Un groupe de moins de 30 clients est signalé « trop petit ».
Fichier : `src/qa/fairness.py` (Fairlearn).

**L'approbation** (`src/qa/approval.py`, `src/api/qa_routes.py`). Quatre règles, appliquées par le
serveur :
1. modèle refusé par le Gate → approbation impossible (HTTP 400) ;
2. une décision est définitive pour un run (seconde décision → HTTP 409) ;
3. le serveur relit lui-même le résultat du Gate et l'empreinte du modèle : le navigateur n'envoie que
   le verdict, le nom et le commentaire ;
4. l'Agent Release recalcule l'empreinte avant de déployer et refuse si elle diffère.

**L'interface.** API FastAPI : `GET /api/runs`, `GET /api/runs/{id}`, `POST /api/runs/{id}/approval`.
Frontend React (Vite, TypeScript) : liste des runs, détail (métriques, chaque règle, fuite,
régression, équité, empreinte complète), formulaire Approuver / Rejeter. Le bouton Approuver est grisé
quand le Gate a refusé le modèle. Tests : 8 tests de l'API (Pytest) et 8 tests du frontend (Vitest).

**La CI (séquence 11).** À chaque PR : tests Python, `pip check`, lint + tests + compilation du
frontend, permissions en lecture seule. À chaque fusion dans `main`, le workflow « Pipeline MLOps »
lance en plus le pipeline complet jusqu'au Gate.

## 5. Chiffres à connaître

| Élément | Valeur |
|---|---|
| Règles du Gate | 9 ; le vrai modèle en respecte 8 |
| Règle en échec | Équité selon l'âge : 0,635 > 0,30 (77 % des 60+ sélectionnés contre 14 % des 45-59 ans) |
| Équité selon la situation familiale | 0,169 ≤ 0,30 : respectée |
| Métriques du vrai modèle | F1 0,459 ; précision 0,358 ; rappel 0,639 ; PR-AUC 0,463 |
| Robustesse | PR-AUC −0,020 (bruit) et −0,022 (catégories inconnues) |
| Régression détectée | `bank.csv` : rappel inférieur de 0,125 à celui du modèle en production |

## 6. Questions probables et réponses

- **Pourquoi des règles dans un YAML ?** → Pas de code à modifier pour changer un seuil ; fichier
  versionné ; chaque décision garde l'empreinte de la configuration.
- **Pourquoi toutes les règles sont-elles évaluées, même après un échec ?** → Pour que l'approbateur
  voie l'ensemble du diagnostic, pas seulement la première erreur.
- **Pourquoi les règles côté serveur ?** → Le navigateur se contourne (on peut appeler l'API
  directement) ; le serveur non.
- **Parité démographique ou égalité des chances ?** → Le Gate juge la parité ; l'égalité des chances
  est affichée. Les deux sont incompatibles quand les taux réels diffèrent entre groupes.
- **Comment évitez-vous que l'humain approuve à l'aveugle ?** → L'interface montre chaque règle et son
  résultat (biais d'automatisation, Parasuraman et Manzey).
- **Que compare la règle de non-régression ?** → Le nouveau modèle et le modèle en production, évalués
  sur le **même** jeu de test : la comparaison reste juste même si les données changent.
- **Pourquoi la robustesse n'est-elle pas une règle ?** → Changer les critères de promotion se décide
  en équipe (D17) ; pour l'instant elle est mesurée et affichée.
- **L'approbateur est-il authentifié ?** → Non, son nom est saisi : c'est une limite assumée. En
  production, il faudrait une authentification et un journal des décisions.

## 7. Pièges à éviter

- **Ne jamais cliquer sur « Rejeter » sur le run réel**, même en répétition : la décision est
  définitive et casse la séquence 8.
- Les captures et les runs de démonstration portent sur des **données simulées** : le dire.
- Ne pas t'attribuer la robustesse ni la comparaison au modèle en production : dis qu'elles ont été
  ajoutées par Wilfried dans ta partie et que tu les as relues (seulement si c'est le cas).
- Si l'on te demande si vous avez utilisé des outils d'IA : réponds honnêtement.
- Si tu ne sais pas : « Nous ne l'avons pas mesuré ». Jamais un chiffre inventé.
