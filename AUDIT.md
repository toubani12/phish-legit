# AUDIT — Phish or Legit (état initial, avant refonte)

Date de l'audit : 2026-12-21 · Commit audité : `2aa9485` (branche `main`)
Machine : Apple M1 Pro (10 cœurs CPU, 16 Go RAM), macOS, Python 3.14.5.

---

## 1. État initial

### 1.1 Contenu du dépôt

| Élément | Rôle | Remarque |
|---|---|---|
| `Lab04_Phish_or_Legit_Guide.pdf` | Énoncé du lab (3 pages) | 2 000 messages synthétiques, split 1 500/500, 730 features attendues |
| `04_phish_or_legit/data/make_data.py` | Générateur de 2 000 messages synthétiques (400 « phish » / 1 600 « legit ») à partir de fragments | Marques fictives, seed 42 |
| `04_phish_or_legit/data/messages_synthetic.csv` | Sortie du générateur | 2 000 lignes |
| `04_phish_or_legit/data/sms_spam_collection.tsv` | UCI SMS Spam Collection (5 574 SMS ham/spam) | Licence CC BY 4.0 (UCI) |
| `04_phish_or_legit/data/build_augmented.py` | Fusionne synthétique + échantillon UCI (300 spam + 1 200 ham) | **spam renommé « phish »** |
| `04_phish_or_legit/data/messages.csv` | Dataset utilisé (3 500 lignes, 20 % positifs) | |
| `04_phish_or_legit/src/pipeline.py` | Prétraitement, TF-IDF, NB / LR, explications | |
| `04_phish_or_legit/src/evaluate.py` | Évaluation, seuil, calibration, figures | |
| `04_phish_or_legit/app.py` | Application Streamlit (LR seule) | |
| `04_phish_or_legit/results/*` | metrics.json, run_log.txt, failures.txt, phish_results.png | |
| `pyproject.toml`, `uv.lock` | Environnement uv, Python ≥ 3.14 | |
| `.devcontainer/devcontainer.json` | Codespaces, **Python 3.11** | incohérent avec `pyproject` |
| `_stage/stage.tgz` | Archive d'une ancienne copie du projet (suivie par git) | artefact inutile |
| `.DS_Store` (×2) | Fichiers macOS suivis par git | à ignorer |

Fichier de contexte lu : `~/Downloads/handoff-nlp-recap-decks.md` (récapitulatif des présentations ; il reprend exactement les chiffres de `results/metrics.json`).

### 1.2 Reproduction des résultats existants

`python -m src.evaluate` a été relancé dans un environnement neuf (scikit-learn 1.9.1, numpy 2.5.4, pandas 3.1.0).
**Résultat : reproduit.** `run_log.txt` est identique octet par octet ; dans `metrics.json`, les écarts sont ≤ 1e-14 (bruit flottant).
Les fichiers originaux ont ensuite été restaurés (`git checkout`) pour ne pas les modifier.

| Modèle (legacy, test 875 messages, seuil 0.5) | Précision | Rappel | F1 | Accuracy |
|---|---|---|---|---|
| Naive Bayes | 0.834 | 0.834 | 0.834 | 0.934 |
| Logistic Regression | 0.890 | 0.829 | 0.858 | 0.945 |
| LR + seuil 0.31 (choisi en CV sur train) | 0.802 | 0.903 | 0.849 | – |
| Par source, LR : UCI / synthétique | 1.000 / 0.798 | 0.892 / 0.772 | 0.943 / 0.785 | – |

---

## 2. Problèmes identifiés

Gravité : **Critique** = invalide la conclusion scientifique · **Majeure** = biais important ou résultat non défendable · **Mineure** = qualité ou ergonomie.

### 2.1 Données

| # | Problème | Preuve | Gravité |
|---|---|---|---|
| D1 | **Le spam UCI est étiqueté « phish ».** Les 300 positifs réels sont du spam commercial (concours, sonneries, chat), pas du phishing. La classe positive mélange deux phénomènes. | `build_augmented.py` : `{"spam": "phish"}` | Critique |
| D2 | **Aucun vrai message de phishing.** Les 400 « phish » synthétiques sont générés par des gabarits, et les 300 autres positifs sont du spam. | `make_data.py` | Critique |
| D3 | **Doublons qui traversent le split.** 141 doublons exacts dans `messages.csv` (135 dans la partie synthétique, 170 après passage en minuscules). Le split aléatoire en place des copies identiques en train et en test. | Mesuré | Majeure |
| D4 | **Fuite par gabarits.** Les messages synthétiques sont composés de quelques dizaines de fragments réutilisés : seulement 1 577 « squelettes » distincts sur 2 000. Le test contient les mêmes phrases que le train. | Mesuré | Majeure |
| D5 | **Artefact `<phone>` dépendant de la source.** `clean()` masque les téléphones **uniquement dans les lignes UCI** (51.7 % des spam, 0.17 % des ham, 0 % du synthétique). La 2ᵉ feature la plus « phishing » (`phone`, +5.47) code donc à la fois la source et la classe. | `build_augmented.py`, `run_log.txt` | Majeure |
| D6 | **Biais de source.** Les performances diffèrent fortement selon la source (F1 0.943 sur UCI contre 0.785 sur le synthétique). La moyenne globale mélange deux tâches de difficulté différente. | `metrics.json` | Majeure |
| D7 | Prévalence fixée artificiellement à 20 % par sous-échantillonnage (UCI : 300/1 200 au lieu de 747/4 827). | `build_augmented.py` | Mineure |
| D8 | Pas de schéma canonique (id, provenance, canal, langue, groupe), pas de journal des transformations, pas de Dataset Card. | – | Majeure |

### 2.2 Méthodologie ML

| # | Problème | Gravité |
|---|---|---|
| M1 | Un seul split train/test (75/25), **pas d'ensemble de validation**. Les hyperparamètres (C=3.0, alpha=0.1, min_df, n-grammes) sont fixés à la main sans procédure de sélection documentée. | Majeure |
| M2 | Split stratifié mais **pas groupé** : les quasi-doublons ne sont pas regroupés (voir D3, D4). | Majeure |
| M3 | Le seuil 0.31 est bien choisi sur des scores out-of-fold du train (bonne pratique), mais les folds ne sont pas groupés, donc le seuil est optimiste. | Mineure |
| M4 | Aucun intervalle de confiance, une seule graine, aucun test statistique entre modèles. | Majeure |
| M5 | Pas de test externe indépendant : l'évaluation est entièrement « in-distribution ». | Critique (vu la question scientifique) |
| M6 | Les modèles neuronaux demandés (MLP, SimpleRNN, LSTM) n'existent pas. | Critique (vu l'objectif) |
| M7 | Métriques incomplètes : ni ROC-AUC, ni Average Precision, ni spécificité, ni balanced accuracy, ni coût (paramètres, temps). | Majeure |
| M8 | La calibration est mesurée (Brier, ECE), ce qui est un bon point, mais sur un test de 175 positifs et sans IC. | Mineure |

### 2.3 Code et reproductibilité

| # | Problème | Gravité |
|---|---|---|
| C1 | L'application **réentraîne le modèle à chaque démarrage à froid** (`get_model()`) : aucun modèle n'est sauvegardé ou versionné. | Majeure |
| C2 | `DEFAULT_THR = 0.31` est codé en dur dans `app.py` au lieu d'être lu depuis les résultats. | Mineure |
| C3 | Versions non figées dans `requirements.txt` (`numpy`, `pandas`… sans version) ; `pyproject` exige Python ≥ 3.14 alors que le devcontainer utilise 3.11. | Majeure |
| C4 | Aucun test automatisé. | Majeure |
| C5 | `README` cite `Lab04_Report.pdf`, absent du dépôt. | Mineure |
| C6 | L'énoncé (2 000 messages, 1 500/500, 730 features) et le dépôt (3 500 messages, 75/25, 3 959 features) divergent sans que ce soit expliqué. | Mineure |
| C7 | `_stage/stage.tgz` et `.DS_Store` sont suivis par git. | Mineure |
| C8 | `evaluate.py` écrit dans `results/` relatif au répertoire courant : il fonctionne seulement si on le lance depuis `04_phish_or_legit/`. | Mineure |
| C9 | Le prétraitement `URL_RE` considère tout `\w+\.(com|org|info|ly)` comme une URL, mais pas `.tk`, `.co.uk`, etc. La couverture n'est pas mesurée. | Mineure |

### 2.4 Points positifs à conserver

- Split effectué **avant** tout apprentissage, et TF-IDF + classifieur dans un `Pipeline` ajusté sur le train seul.
- Seuil choisi hors test, selon une politique explicite (précision ≥ 0.80).
- Calibration étudiée (Brier, ECE, diagramme de fiabilité).
- Explication par contributions (TF-IDF × coefficient) pour la LR.
- Avertissement clair dans l'application (outil d'aide à la décision, données synthétiques).

---

## 3. Solutions proposées

| Problème(s) | Solution retenue |
|---|---|
| D1, D2 | Nouveau corpus principal avec de **vrais smishing annotés** : *SMS Phishing Dataset* (Mishra & Soni, Mendeley Data, 2022, CC BY 4.0, 5 971 SMS : ham / spam / smishing). Tâche binaire **ham (0) vs smishing (1)**. Le **spam est exclu** de la tâche binaire, mais conservé dans le fichier canonique et utilisé comme sonde (« à quelle fréquence un modèle confond-il spam et phishing ? »). |
| D5, D8 | Schéma canonique (`id, text, label, label_original, source, channel, language, is_synthetic, group_id, split`, plus des drapeaux de provenance). **Une seule fonction de normalisation**, appliquée à toutes les sources et à l'inférence. |
| D3, D4, M2 | Déduplication exacte, puis **groupes de quasi-doublons** (similarité cosinus des n-grammes de caractères ≥ 0.9 sur un squelette masqué, composantes connexes). Split **70/15/15 stratifié par groupes** (`StratifiedGroupKFold`), avec vérification automatique qu'aucun groupe ni aucun texte n'est partagé entre partitions. |
| M5, D6 | **Test externe indépendant** : SmishTank (Timko & Rahman, 2024, smishing réels signalés en 2022-2023) comme positifs, et ham ExAIS-SMS (Nigeria, 2014-2015) comme négatifs. Déduplication contre le corpus d'entraînement, métriques rapportées **séparément par source**. |
| Synthétique | Les données legacy et un jeu de cas difficiles écrits à la main sont **exclus de l'entraînement**. Ils servent uniquement de tests de robustesse étiquetés `is_synthetic=1`. |
| M1, M4 | Validation dédiée pour hyperparamètres, early stopping et seuil. Même métrique de sélection (Average Precision de validation) pour les 4 modèles, budget de recherche documenté, 5 graines pour les réseaux, IC bootstrap à 95 %, test de McNemar apparié. |
| M6 | Implémentation de LR (scikit-learn), MLP, SimpleRNN et LSTM (PyTorch, CPU, déterministe). Le MLP utilise **exactement** les features TF-IDF de la LR ; le RNN et le LSTM partagent tokenizer, vocabulaire et longueur de séquence. |
| M7 | Suite complète de métriques et de figures : ROC, PR, matrices de confusion, courbes d'apprentissage, calibration, complexité, temps et taille des modèles. |
| C1, C2 | Modèles, vectoriseur, tokenizer et seuils **sauvegardés** dans `artifacts/`. L'application ne fait que les charger. |
| C3, C4 | Dépendances déclarées dans `pyproject.toml` / `uv.lock`, `requirements.txt` figé, tests `pytest` (prétraitement, dimensions, inférence, fuite, reproductibilité). |
| C5–C9 | Documentation corrigée, `.gitignore` complété, chemins absolus construits depuis le fichier. |

**Principe de non-destruction :** aucun fichier original n'est supprimé ni modifié. `data/messages.csv`, `src/pipeline.py`, `src/evaluate.py`, `app.py` et `results/` restent en l'état (version « legacy v1 »). Le nouveau code vit à côté.

---

## 4. Plan d'amélioration

1. **Audit** (ce document) et reproduction des résultats legacy. *Fait.*
2. **Dataset** : téléchargement vérifié par SHA-256, schéma canonique, nettoyage journalisé, conflits, groupes, `DATASET_CARD.md`.
3. **EDA** : notebook exécuté avec figures et commentaires. Les résultats fixent la longueur des séquences, la taille du vocabulaire et le choix des métriques.
4. **Protocole** : split groupé 70/15/15, identifiants sauvegardés, graines fixées.
5. **Prétraitement** : ablation des normalisations sur la validation, puis deux branches (TF-IDF ; ids de tokens + padding/masking).
6. **Modèles** : baseline et version optimisée pour LR, MLP, SimpleRNN et LSTM.
7. **Optimisation** : recherche limitée et reproductible, courbes d'apprentissage (10 → 100 %), plusieurs graines.
8. **Évaluation** : métriques, IC, calibration, analyse des erreurs, conditions (longueur, URL…).
9. **Test externe** et cas difficiles.
10. **Application** Streamlit à 4 modèles.
11. **Ingénierie** : structure, configs, tests.
12. **Validation finale** et documentation (`EXPERIMENTS.md`, `MODEL_CARD.md`, `PRESENTATION_HANDOFF.md`).
