# Sources utilisées pour la présentation

Aucun fichier du projet scientifique n'a été modifié. Les modèles, partitions et résultats ont seulement été **lus**.
Les numéros entre crochets renvoient aux diapositives de `Phish_or_Legit_Final.pptx`. Tous les chiffres des diapositives sont extraits par script des fichiers bruts ci-dessous, pas recopiés à la main depuis les documents.

## 1. Fichiers du projet lus

| Fichier (dans `04_phish_or_legit/`) | Utilisé pour |
|---|---|
| `reports/metrics/data_build_log.json` | Construction du dataset, effectifs, nettoyage, doublons, partitions [7-9, A1] |
| `reports/metrics/external_build_log.json` | Test externe, catégories, années, empreinte [11, A2] |
| `reports/metrics/eda_summary.json` | Déséquilibre, provenance, longueurs, troncature, OOV, URL/téléphones, artefacts, tokens distinctifs [13-16] |
| `reports/metrics/summary_metrics.csv` | Moyennes 5 graines (test, externe, validation ; seuils 0,5 et validation ; baseline/optimisé) [37, 40, 46, A5] |
| `reports/metrics/metrics_by_run.csv` | Matrices de confusion et métriques des modèles déployés (graine 0) [38, 43-44, A10] |
| `reports/metrics/confidence_intervals_deployed.json` | IC bootstrap [38, A9] |
| `reports/metrics/mcnemar_pairwise.csv` | Tests de McNemar [38, 45, A9] |
| `reports/metrics/split_robustness.csv` | 5 splits alternatifs [45, A10] |
| `reports/metrics/learning_curves.csv` | Courbes d'apprentissage [12, A8] |
| `reports/metrics/external_breakdown.csv` | Rappel par catégorie, fausses alertes [42] |
| `reports/metrics/spam_probe.csv` | Sonde spam [6] |
| `reports/metrics/conditions_test.csv`, `robustness_summary.csv` | Analyse des erreurs [A11] |
| `reports/metrics/complexity.csv` | Paramètres, tailles, temps [33, 46] |
| `reports/metrics/calibration_test.json` | Brier, ECE [A12] |
| `reports/metrics/selected_preprocessing.json` | Ablation [A13] |
| `reports/metrics/predictions.csv.gz` | Courbes PR (modèles déployés) [37, 40] |
| `artifacts/thresholds.json`, `artifacts/models/*.json`, `artifacts/manifest.json` | Seuils, configurations, environnement |
| `artifacts/models/*.pt|joblib`, `artifacts/tokenizers/*`, `artifacts/vectorizers/*` | Propagations avant réelles (lecture seule) [20-21, 24-32] |
| `src/models/torch_models.py`, `src/preprocessing/*.py`, `src/models/registry.py` | Architectures, équations, conventions de biais PyTorch, pipeline |
| `app/streamlit_app.py` | Démonstration (exemples synthétiques, onglets) [47] |
| `reports/figures/calibration_test.png`, `threshold_tradeoff_val.png`, `training_curves.png`, `learning_curves.png` | Annexes A8, A12 |
| `PRESENTATION_HANDOFF.md`, `AUDIT.md`, `DATASET_CARD.md`, `MODEL_CARD.md`, `EXPERIMENTS.md`, `README.md` | Récit, définitions, décisions, limites |

## 2. Scripts de ce dossier

| Script | Rôle |
|---|---|
| `extract_data.py` | Lit les CSV/JSON bruts et produit `deck_data.json` (tous les chiffres du deck) |
| `forward_examples.py` | Charge les modèles déployés, calcule les propagations avant (LR, MLP), déroule à la main les équations SimpleRNN/LSTM et vérifie le nombre de paramètres avec `count_parameters` → `forward_examples.json` |
| `make_figures.py` | Courbes précision-rappel en français, aux couleurs du deck, depuis `predictions.csv.gz` |
| `capture_streamlit.py` | Captures d'écran réelles de l'application lancée localement (`screenshots/`) |
| `lib.js`, `part1.js`, `part2.js`, `part3.js`, `appendix.js`, `build.js` | Génération du PowerPoint (pptxgenjs) et des notes |
| `make_pitch.py` | Génère `Pitch_Oral_FR.md` à partir des mêmes notes que le PPTX |

## 3. Vérifications effectuées

- Nombre de paramètres : `count_parameters()` sur les modèles chargés = formules fermées = valeurs des slides (36 812 ; 18 913 537 ; 380 609 ; 283 521).
- Équations RNN/LSTM : déroulement manuel avec les poids réels ; score final identique au modèle à moins de 10⁻⁷.
- Courbes PR recalculées : AP identiques aux fichiers du projet (LR 0,498 ; MLP 0,586 ; SimpleRNN 0,474 ; LSTM 0,560 en externe, graine 0).
- Arithmétique du dataset : 5 971 − 74 − 229 = 5 668 ; 5 668 − 430 = 5 238 ; 3 667 + 785 + 786 = 5 238.
- Scores de la démo : lus sur les captures réelles de l'application.
- Empreintes SHA-256 de `corpus.csv` et `external_test.csv` recalculées sur les fichiers actuels.

## 4. Incohérences documentaires relevées (non corrigées dans le projet)

- `DATASET_CARD.md` indique `eacc42cd0131…` pour `external_test.csv` ; le fichier actuel, `external_build_log.json` et `manifest.json` donnent `559afd0d52e7…`. La présentation utilise la valeur vérifiée.
- `DATASET_CARD.md` parle de 1 190 doublons externes ; le journal distingue 1 089 (ExAIS) + 101 (SmishTank). `PRESENTATION_HANDOFF.md` donne 1 089 pour ExAIS : cohérent avec le journal.
- Les tableaux du handoff mélangent moyennes sur 5 graines (F1, AP) et valeurs du modèle déployé (IC, McNemar, courbes PR). La présentation précise systématiquement laquelle est utilisée.

## 5. Redistribution

Aucun texte des jeux SmishTank ou ExAIS (sans licence explicite) n'apparaît dans la présentation. Tous les exemples de messages sont synthétiques (écrits pour la démo de l'application ou pour l'illustration du pipeline). Les captures de l'onglet « Test externe » ne montrent que des agrégats.

## 6. Animations

PptxGenJS n'écrit pas d'animations natives PowerPoint. Les animations demandées sont réalisées par **séquences de diapositives progressives** (construction du dataset 3 étapes, pipeline 2, embeddings 2, SimpleRNN 2, LSTM 4, seuil 2), dont le rendu a été vérifié image par image. Le fichier ne contient **pas** d'animations natives.
