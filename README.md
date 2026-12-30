# Phish or Legit ? — v2 : LR, MLP, SimpleRNN et LSTM pour la détection du smishing

Projet universitaire (Master SDIA, module NLP). Il compare **quatre modèles** de détection des SMS de phishing
(*smishing*) sous un **protocole commun, reproductible et sans fuite**, et répond à la question :

> *Dans quelles conditions les modèles neuronaux non linéaires (MLP) et séquentiels (SimpleRNN, LSTM)
> améliorent-ils la détection du phishing par rapport à une régression logistique ?*

**Réponse courte (mesurée ; détails dans [EXPERIMENTS.md](EXPERIMENTS.md), § 12) :**
- **En distribution** (même corpus), la régression logistique fait aussi bien que les réseaux : test F1 0,951
  contre 0,886 à 0,920, sans différence significative ; égalité LR, MLP et LSTM sur 5 autres splits. Elle le fait
  pour 0,5 s d'entraînement et 37 k paramètres.
- **Sous changement de domaine** (smishing américain 2022-2023), le MLP, sur les mêmes features que la LR, classe
  mieux qu'elle. Sur le split principal, l'AP externe passe de 0,50 à 0,60 (McNemar significatif), et le MLP
  devance la LR sur les 6 splits évalués (+0,03 à +0,09 d'AP). Mais tous les modèles s'effondrent (AP ≤ 0,61) : **les données, pas l'architecture, sont le facteur
  limitant**.
- Les réseaux ont besoin de plus de données que la LR (elle sature dès 25 % du train). Le gain du LSTM sur le
  SimpleRNN est net en distribution, mais instable hors distribution.

> ⚠️ Démonstrateur de recherche : il **ne** bloque **aucun** message et n'est pas un système de sécurité prêt pour la
> production. *This tool supports a human decision and does not block messages by itself.*

## Documents

| Fichier | Contenu |
|---|---|
| [AUDIT.md](AUDIT.md) | Audit du projet initial : problèmes, gravité, solutions, plan |
| [DATASET_CARD.md](DATASET_CARD.md) | Sources, licences, définition du phishing, schéma, transformations, splits, biais |
| [EXPERIMENTS.md](EXPERIMENTS.md) | Protocole, recherche d'hyperparamètres, résultats internes et externes, conclusions, menaces à la validité |
| [MODEL_CARD.md](MODEL_CARD.md) | Les 4 modèles : architectures, équations, dimensions, usages et limites |
| [PRESENTATION_HANDOFF.md](PRESENTATION_HANDOFF.md) | Tout le matériel chiffré pour préparer les diapositives et la soutenance |
| `04_phish_or_legit/notebooks/01_eda.ipynb` | Analyse exploratoire exécutée |
| `04_phish_or_legit/notebooks/02_model_comparison.ipynb` | Comparaison des modèles exécutée (recharge les artefacts) |

## Structure

```
04_phish_or_legit/
├── app/streamlit_app.py          # démo v2 (4 modèles, charge artifacts/, ne ré-entraîne rien)
├── app.py                        # démo v1 d'origine (LR seule) — conservée telle quelle
├── configs/experiment.json       # graines, ratios de split, règles de sélection
├── data/
│   ├── raw/                      # Mendeley (CC BY 4.0) + cas difficiles écrits à la main
│   ├── interim/                  # nettoyé avant déduplication, conflits de labels
│   ├── processed/                # corpus.csv, splits.csv, external_test.csv*, robustness.csv
│   ├── external/                 # SmishTank + ExAIS bruts* (*non versionnés : pas de licence explicite)
│   └── messages*.csv, sms_spam_collection.tsv, make_data.py, build_augmented.py   # données v1 d'origine
├── src/
│   ├── data/                     # fetch (SHA-256), build_dataset, build_external, build_robustness, grouping, loaders
│   ├── preprocessing/            # text (nettoyage, normalisation, tokenizer), features (TF-IDF), sequences (vocab)
│   ├── models/                   # torch_models (MLP, RNN, LSTM), registry (fit / save / load, interface commune)
│   ├── training/                 # search, final, learning_curves, torch_train
│   ├── evaluation/               # metrics, eda, evaluate_all
│   └── pipeline.py, evaluate.py  # code v1 d'origine — conservé
├── artifacts/                    # modèles, vectoriseur TF-IDF, vocabulaires, seuils, manifest.json
├── reports/figures, reports/metrics   # toutes les figures (PNG) et métriques (CSV / JSON)
├── results/                      # résultats v1 d'origine
└── tests/                        # pytest : prétraitement, dimensions, métriques, fuites, inférence, reproductibilité
```

## Reproduire

Python 3.14, CPU (Apple M1 Pro, 10 cœurs, 16 Go). Environnement géré par `uv` (`pyproject.toml` + `uv.lock`).

```bash
uv sync --dev
```

```bash
cd 04_phish_or_legit
../.venv/bin/python -m src.data.fetch            # télécharge + vérifie les SHA-256 (aucun lien des messages n'est visité)
../.venv/bin/python -m src.data.build_dataset    # corpus canonique + split groupé 70/15/15
../.venv/bin/python -m src.data.build_external   # test externe indépendant (SmishTank + ham ExAIS)
../.venv/bin/python -m src.data.build_robustness # jeux synthétiques (robustesse uniquement)
../.venv/bin/python -m src.evaluation.eda        # EDA : figures + eda_summary.json
../.venv/bin/python -m src.training.search       # ablation + recherche d'hyperparamètres (validation)
../.venv/bin/python -m src.training.final        # baseline + optimisé, 5 graines, artefacts
../.venv/bin/python -m src.training.learning_curves   # courbes d'apprentissage + 5 splits alternatifs
../.venv/bin/python -m src.evaluation.evaluate_all    # métriques, IC, McNemar, externe, figures
../.venv/bin/python -m pytest -q                 # tests
```

Temps total d'environ une heure sur CPU, dont la recherche d'hyperparamètres et les courbes d'apprentissage pour l'essentiel.

### Artefacts

Les modèles entraînés sont dans `04_phish_or_legit/artifacts/` : 76 Mo, dont 72,8 Mo pour `mlp.pt`, dont la première
couche a 18,8 M poids. Le fichier passe sous la limite de 100 Mo de GitHub, mais GitHub affiche un avertissement
au-delà de 50 Mo. Pour un dépôt public, préférer Git LFS (`git lfs track "*.pt"`) ou régénérer le fichier avec
`src.training.final`. Le test externe et les données brutes SmishTank et ExAIS ne sont pas versionnés : leur
licence n'est pas explicite, et `src.data.fetch` les retélécharge avec vérification SHA-256.

### Lancer la démo

```bash
cd 04_phish_or_legit && ../.venv/bin/streamlit run app/streamlit_app.py
```

### Déployer la démo v2 sur Streamlit Community Cloud

Sur https://share.streamlit.io, « Create app » : dépôt `toubani12/phish-legit`, branche `master`, fichier principal
`04_phish_or_legit/app/streamlit_app.py`, et **Python 3.14** dans « Advanced settings ». Les dépendances viennent de
`04_phish_or_legit/app/requirements.txt` (PyTorch CPU). L'ancienne démo (v1) est une application séparée.

## Version 1 (lab d'origine)

Le lab d'origine (TF-IDF + Naive Bayes / LR sur 2 000 messages synthétiques + 1 500 SMS UCI, où le spam était
étiqueté « phish ») est conservé sans modification : `app.py`, `src/pipeline.py`, `src/evaluate.py`, `results/`.
Ses résultats ont été reproduits à l'identique (voir [AUDIT.md](AUDIT.md)). Ancienne démo publique :
https://phish-legit-c9jzk4trjxotniydvi2nc4.streamlit.app/ (v1).
