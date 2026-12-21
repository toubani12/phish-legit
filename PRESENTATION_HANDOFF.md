# PRESENTATION HANDOFF — Phish or Legit v2

Ce document réunit le matériel nécessaire pour construire les diapositives et préparer la soutenance.
**Tous les chiffres ont été mesurés** par les scripts du dépôt, le 21/12/2026, sur un Apple M1 Pro (CPU seul).
Les sources sont `04_phish_or_legit/reports/metrics/` (CSV/JSON) et `04_phish_or_legit/reports/figures/` (PNG).
Les documents de référence plus détaillés sont [EXPERIMENTS.md](EXPERIMENTS.md), [MODEL_CARD.md](MODEL_CARD.md),
[DATASET_CARD.md](DATASET_CARD.md) et [AUDIT.md](AUDIT.md).

Conventions :
- LR = régression logistique. AP = *average precision*, l'aire sous la courbe précision-rappel.
- « Seuil val. » = seuil qui maximise le F1 sur la validation.
- Les valeurs ± sont des écarts-types sur 5 graines.

---

## 0. Message central (diapositive titre et conclusion)

> **Sur le corpus d'entraînement, une simple régression logistique fait aussi bien que le MLP et le LSTM. Sur du
> smishing récent jamais vu, le MLP classe un peu mieux que la LR (sur les 6 splits testés), mais tous les
> modèles s'effondrent : c'est la
> donnée, pas l'architecture, qui limite la détection.**

Trois chiffres à retenir :
- **Test interne** : F1 LR 0,951 contre MLP 0,920, LSTM 0,911 et SimpleRNN 0,886. Aucune différence n'est
  significative.
- **Test externe** : AP LR 0,50 contre MLP 0,60 et LSTM 0,58. La différence est significative, mais tout reste
  sous 0,61.
- **Coût** : LR 37 k paramètres et 0,5 s d'entraînement, contre 18,9 M paramètres et 27 s pour le MLP.

---

## 1. Les 10 démarches scientifiques du projet

Le cahier des charges ne définit pas les « 10 démarches » ; elles sont structurées ici selon les phases réellement
suivies.

| # | Démarche | Ce qui a été fait | Livrable |
|---|---|---|---|
| 1 | **Poser la question et les hypothèses** | Question : dans quelles conditions la non-linéarité (MLP) et la séquence (RNN, LSTM) apportent-elles un gain sur la LR ? Comparaisons par paires : LR→MLP isole la non-linéarité, SimpleRNN→LSTM isole les portes. | EXPERIMENTS § 1 |
| 2 | **Auditer l'existant** | V1 reproduite à l'identique. Problèmes relevés : spam étiqueté « phish », données synthétiques à gabarits, pas de validation, pas de test externe, etc. | AUDIT.md |
| 3 | **Définir et collecter les données** | Définition opérationnelle du phishing. Corpus Mendeley (CC BY 4.0) ; test externe SmishTank + ExAIS ; empreintes SHA-256. | DATASET_CARD.md, `src/data/fetch.py` |
| 4 | **Nettoyer sans tricher** | Conflits de labels, doublons exacts, quasi-doublons regroupés, PII masquées. Spam exclu de la tâche mais conservé comme sonde. | `build_dataset.py`, `data_build_log.json` |
| 5 | **Explorer (EDA)** | Déséquilibre, longueurs, troncature, vocabulaire et OOV, tokens distinctifs, décalage de domaine. | `01_eda.ipynb`, figures `eda_*` |
| 6 | **Fixer un protocole sans fuite** | Split 70/15/15 stratifié et groupé ; ajustements sur le train seul ; test lu une fois ; graines fixées. | `splits.csv`, `configs/experiment.json` |
| 7 | **Prétraiter, en deux branches** | TF-IDF mots et caractères (LR, MLP) ; vocabulaire et ids avec masquage du *padding* (RNN, LSTM). Normalisation choisie par ablation en validation croisée. | `src/preprocessing/` |
| 8 | **Modéliser et optimiser** | 4 modèles. Recherche à budget fixe sur la validation ; baseline puis version optimisée ; 5 graines. | MODEL_CARD.md, `search_*.csv` |
| 9 | **Évaluer en profondeur** | Métriques complètes, IC bootstrap, McNemar, seuils, calibration, conditions, erreurs, courbes d'apprentissage, 5 splits, test externe, robustesse. | EXPERIMENTS § 5-11, `02_model_comparison.ipynb` |
| 10 | **Conclure, limiter, démontrer** | Réponse argumentée, menaces à la validité, application Streamlit, tests automatisés. | EXPERIMENTS § 12-13, `app/`, `tests/` |

---

## 2. Données (démarches 3 et 4)

### Définition opérationnelle

Le **phishing (smishing)** est un SMS qui cherche à obtenir des identifiants, de l'argent ou une action risquée
(cliquer, appeler, répondre) en usurpant une identité ou en promettant un gain. Le **spam** commercial non sollicité
n'en fait **pas** partie : il est exclu de la tâche binaire et sert de sonde.

### Sources

| Rôle | Source | Volume utilisé |
|---|---|---|
| Entraînement, validation, test interne | *SMS Phishing Dataset*, Mishra & Soni, Mendeley Data 2022, CC BY 4.0, DOI 10.17632/f45bkkt8pr.1 | 5 668 SMS après nettoyage |
| Test externe, positifs | SmishTank (Timko & Rahman, 2024) : smishing signalés aux États-Unis, 2022-2023 | 950 |
| Test externe, négatifs | ExAIS_SMS (Abayomi-Alli et al.) : SMS légitimes **reçus** par des volontaires au Nigeria, 2014-2015 | 1 561 |
| Sonde spam externe | ExAIS_SMS, partie spam | 1 251 |
| Robustesse (jamais pour décider) | 40 cas difficiles écrits à la main + 1 548 messages générés du lab v1 | 1 588 |

Le site Mendeley est protégé par Cloudflare. Le fichier a donc été récupéré depuis un miroir public identique, avec
empreinte SHA-256 vérifiée et documentée. Aucun lien présent dans les messages n'a été visité.

### Nettoyage (`data_build_log.json`)

- 5 971 lignes brutes, avec des labels à casse incohérente (« Smishing » / « smishing », « Spam » / « spam »).
- 37 textes étiquetés à la fois smishing et spam → 74 lignes retirées.
- 229 doublons exacts retirés : 189 smishing, 22 spam, 18 ham.
- Résultat : **5 668 SMS**, soit 4 826 ham, 412 smishing et 430 spam.
- **Quasi-doublons** : similarité cosinus ≥ 0,9 sur des n-grammes de caractères 3-5 → 225 paires et 141 groupes
  (334 messages, jusqu'à 7 par groupe). Chaque groupe reste entier dans un seul split.
- **Masquage des PII** : 727 téléphones → `<phone>`, 23 e-mails → `<email>`, 4 identifiants ou mots de passe →
  `<secret>`.
- Artefacts HTML (`&lt;#&gt;`, présents seulement dans le ham) décodés : sinon, « lt » et « gt » auraient été des
  indices de légitimité.
- **Test externe** :
  - SmishTank : 1 062 → 950 messages.
  - ExAIS : 304 textes en conflit et 1 089 doublons retirés.
  - Une seule correspondance exacte avec le corpus (« Ok »), retirée ; aucun quasi-doublon.

### Splits (tâche binaire, stratifiée et groupée, graine 42)

| Partition | SMS | Smishing | Taux | Spam (sonde) |
|---|---|---|---|---|
| Train (70 %) | 3 667 | 288 | 7,85 % | 303 |
| Validation (15 %) | 785 | 62 | 7,90 % | 64 |
| Test (15 %) | 786 | 62 | 7,89 % | 63 |
| Externe | 2 511 | 950 | 37,8 % | 1 251 (ExAIS) |

**Pourquoi 70/15/15 ?** La validation doit contenir assez de positifs (62) pour l'early stopping et le choix du
seuil, et le test le même nombre pour rester comparable. Un 80/10/10 n'aurait laissé qu'environ 41 positifs par
partition.

---

## 3. EDA, chiffres clés (démarche 5, `eda_summary.json`)

- **Déséquilibre** : 11,7 SMS légitimes par smishing (7,9 % de positifs). D'où l'AP et le F1 de la classe phishing
  comme métriques, et non l'accuracy.
- **Longueur en tokens** :
  - Smishing : médiane 29, p95 41.
  - Ham : médiane 13, p95 40.
  - Train : p95 40, p99 63.
  - → **`max_len = 64`** : 0,98 % des messages tronqués (aucun smishing). À 48, 1,96 %.
- **Vocabulaire du train** : 6 195 types.
  - `min_freq = 2` → 2 874 mots, plus `<pad>` et `<oov>` = 2 876.
  - Taux d'OOV : validation 8,5 %, SmishTank 17,2 %, ham ExAIS 22,1 %. C'est le décalage de domaine, mesuré avant
    tout modèle.
- **Indices distinctifs** :
  - Phishing : `<num>`, `<phone>`, call, claim, prize, free, guaranteed, £.
  - Légitime : i, u, how, my, then, lor, ü.
- **Décalage de domaine** :
  - URL : 0,4 % des ham, 21,4 % des smishing du corpus, mais **84,5 %** des smishing SmishTank.
  - Téléphone : 73,8 % des smishing du corpus, mais **9,2 %** des SmishTank.
  - Le smishing a changé de forme entre les deux corpus.
- **Provenance** : 219 des 412 smishing viennent de la collection UCI de 2011, surtout des arnaques britanniques à
  numéros surtaxés.

Figures : `eda_class_source_distribution.png`, `eda_length_distributions.png`, `eda_truncation_rate.png`,
`eda_oov_vocab.png`, `eda_distinctive_tokens.png`, `eda_domain_shift.png`.

---

## 4. Protocole et décisions justifiées (démarches 6 à 8)

| Décision | Choix | Justification |
|---|---|---|
| Tâche | ham (0) contre smishing (1) ; spam exclu | Le spam n'est pas du phishing, et le confondre biaiserait la mesure (erreur de la v1). |
| Split | 70/15/15, `StratifiedGroupKFold` (20 plis → 14/3/3) | Garde la même proportion de positifs ; aucun gabarit partagé entre partitions. |
| Ajustements | TF-IDF, vocabulaire et poids appris sur le **train seul** | Évite la fuite d'information. |
| Test | Lu une seule fois, à la fin ; jamais pour décider | Évaluation honnête. |
| Test externe | Jamais pour entraîner, régler, seuiller ou sélectionner | Mesure de la généralisation. |
| Normalisation | minuscules + `<url>` + `<num>` (+ masques PII) | Ablation en CV groupée à 5 plis ; le défaut est gardé faute d'alternative meilleure de plus d'une SE sur les deux familles de features. |
| Features LR et MLP | word 1-2 + char_wb 2-5, `min_df = 2`, sublinear TF → 36 811 dims | Choisies par la recherche. Les n-grammes de caractères captent `acc0unt`, `paypa1` et les fautes. |
| Séquences | `min_freq = 2`, `max_len = 64`, `<oov>` = 1, `<pad>` = 0 masqué (`pack_padded_sequence`) | Percentiles de longueur ; compromis entre OOV et taille du vocabulaire. |
| Métrique de sélection | AP de validation, puis log-loss (tolérance 0,002 d'AP), puis nombre de paramètres | AP indépendante du seuil et adaptée au déséquilibre ; log-loss pour des scores affichés comme des risques. |
| Correction documentée | Ajout du départage par log-loss (règle v1 conservée dans un CSV) | La v1 choisissait une LR avec F1 = 0 au seuil 0,5. Corrigé **avant** toute lecture du test. |
| Seuil | 0,5 (référence) et max-F1 sur validation | Les modèles ont des calibrations très différentes. |
| Early stopping | Sur l'AP de validation, patience 6, max 40 époques, restauration des meilleurs poids | – |
| Graines | split 42 ; réseaux 0 à 4 ; déployé = graine 0, **fixée à l'avance** | Pas de choix de la meilleure graine. |
| Incertitude | 5 graines ; IC bootstrap à 95 % (2 000 tirages stratifiés) ; McNemar exact + Bonferroni ; 5 splits alternatifs | – |
| Matériel | CPU, 4 threads, algorithmes déterministes | Reproductibilité ; prédictions reproduites à 1e-5 près par les tests. |

---

## 5. Architectures exactes, dimensions et paramètres (démarche 8)

Sortie commune : logit z, score ŷ = σ(z) = 1 / (1 + e^(−z)). Perte : `BCEWithLogitsLoss`.

### LR (scikit-learn, liblinear)
- `x ∈ ℝ^36 811` (TF-IDF) → **z = wᵀx + b** → σ(z).
- L2, C = 0,3, sans pondération de classe.
- **36 812 paramètres.** Explicable : la contribution de la feature j vaut x_j · w_j (affichée dans l'application).

### MLP (PyTorch)
`36 811 → Dense 512 → ReLU → Dropout 0,2 → Dense 128 → ReLU → Dropout 0,2 → Dense 1`

| Couche | Paramètres |
|---|---|
| 36 811 × 512 + 512 | 18 847 744 |
| 512 × 128 + 128 | 65 664 |
| 128 × 1 + 1 | 129 |
| **Total** | **18 913 537** (dont 99,7 % dans la première couche) |

### SimpleRNN (Many-to-One, tanh)
`ids (≤ 64) → Embedding(2 876, 128) → RNN(128 → 64) → h_T → Dropout 0,5 → Dense(64 → 1)`

h_t = tanh(W_xh x_t + b_xh + W_hh h_(t−1) + b_hh). **Les mêmes poids sont appliqués à chaque pas** (partage dans
le temps).

| Bloc | Paramètres |
|---|---|
| Embedding 2 876 × 128 | 368 128 |
| W_xh 64×128 + W_hh 64×64 + 2 biais 64 | 12 416 |
| Dense 64 + 1 | 65 |
| **Total** | **380 609** |

### LSTM (Many-to-One)
`ids (≤ 64) → Embedding(2 876, 64) → LSTM(64 → 128) → h_T → Dropout 0,5 → Dense(128 → 1)`

Les équations :
- i_t, f_t, o_t = σ(W x_t + U h_(t−1) + b) : portes d'entrée, d'oubli et de sortie.
- g_t = tanh(…) : candidat.
- c_t = f_t ⊙ c_(t−1) + i_t ⊙ g_t : état de cellule, chemin additif.
- h_t = o_t ⊙ tanh(c_t).

| Bloc | Paramètres |
|---|---|
| Embedding 2 876 × 64 | 184 064 |
| 4 portes : W 512×64 + U 512×128 + 2 biais 512 | 99 328 |
| Dense 128 + 1 | 129 |
| **Total** | **283 521** |

Notes :
- PyTorch garde 2 vecteurs de biais par porte, Keras un seul (512 paramètres de moins ici).
- Les formules fermées des nombres de paramètres, l'invariance au *padding* et les récurrences RNN et LSTM
  recalculées à la main sont **vérifiées par `tests/test_dimensions.py`**.

---

## 6. Hyperparamètres (démarche 8)

| Modèle | Baseline (avant recherche) | Optimisé (retenu) | Budget de recherche |
|---|---|---|---|
| LR | word12, C = 1 | word12+char25, C = 0,3, class_weight = None | grille de 42 (3 features × 7 C × 2 poids de classe) |
| MLP | [256, 64], dropout 0,3, batch 64, word12 | [512, 128], dropout 0,2, lr 1e-3, wd 0, batch 32, pos_weight aucun | 16 tirées sur 192 |
| SimpleRNN | emb 64, h 64, dropout 0,3, batch 64, max_len 64 | emb 128, h 64, dropout 0,5, lr 1e-3, wd 0, batch 32, max_len 64, pos_weight aucun | 16 tirées sur 384 |
| LSTM | idem SimpleRNN | emb 64, h 128, dropout 0,5, lr 1e-3, wd 0, batch 32, max_len 64, pos_weight équilibré (≈ 11,7) | les **mêmes** 16 configs que le SimpleRNN |

Communs aux réseaux : Adam, clipping de norme 1,0, early stopping sur l'AP de validation (patience 6).

Époques retenues, en moyenne : MLP 4,2 ; SimpleRNN 7,2 ; LSTM 5,8.

Seuils de validation déployés : LR **0,187**, MLP **0,493**, SimpleRNN **0,417**, LSTM **0,918**.

AP de validation : LR 0,990 ; MLP 0,998 ; SimpleRNN 0,982 ; LSTM 0,985.

---

## 7. Résultats internes (test, 786 SMS, 62 smishing)

Version optimisée, seuil de validation.

| Modèle | F1 | Précision | Rappel | Spécificité | AP | ROC-AUC |
|---|---|---|---|---|---|---|
| **LR** | **0,951** | 0,967 | **0,935** | 0,997 | **0,986** | **0,998** |
| MLP | 0,920 ± 0,014 | 0,938 | 0,903 | 0,995 | 0,978 | 0,996 |
| SimpleRNN | 0,886 ± 0,027 | 0,926 | 0,852 | 0,994 | 0,931 | 0,976 |
| LSTM | 0,911 ± 0,014 | **0,968** | 0,861 | **0,998** | 0,931 | 0,970 |

- **IC à 95 % du F1** (modèles déployés) : LR [0,909 ; 0,984], MLP [0,878 ; 0,968], SimpleRNN [0,838 ; 0,951],
  LSTM [0,873 ; 0,975]. Ils se recouvrent tous.
- **McNemar** : aucune paire significative (p brut ≥ 0,146).
- **Seuil 0,5** : la LR tombe à F1 0,819 (rappel 0,694), car elle est sous-confiante. Pour elle, le seuil compte plus
  que le modèle.
- **Baseline et optimisé** sont indistinguables en interne : LR 0,959 / 0,951, MLP 0,925 / 0,920.
- **5 autres splits** : LR 0,957 ± 0,017, MLP 0,961 ± 0,015, LSTM 0,955 ± 0,009, SimpleRNN 0,934 ± 0,015. LR, MLP
  et LSTM sont à égalité.
- **Conditions** :
  - Sans numéro de téléphone, le rappel chute pour tous : LR 0,79, MLP 0,73, SimpleRNN 0,62, LSTM 0,59 (contre ≈ 1
    avec un numéro). C'est un raccourci appris.
  - Sur les messages de plus de 25 tokens, la LR (0,96) reste devant le LSTM (0,87). La séquence n'apporte pas
    d'avantage sur les messages longs.
- **Calibration** (Brier / ECE) : LR 0,020 / 0,057 (sous-confiante) ; MLP 0,008 / 0,010 ; SimpleRNN 0,014 / 0,012 ;
  LSTM 0,010 / 0,010.

---

## 8. Résultats externes (950 smishing SmishTank + 1 561 ham ExAIS)

| Modèle | F1 | Rappel SmishTank | Fausses alertes ExAIS | AP | ROC-AUC |
|---|---|---|---|---|---|
| LR | 0,631 | 0,705 | 32,2 % | 0,498 | 0,721 |
| **MLP** | **0,658 ± 0,007** | **0,707** | 26,9 % | **0,598** | 0,763 |
| SimpleRNN | 0,536 ± 0,071 | 0,520 | 25,2 % | 0,504 | 0,686 |
| LSTM | 0,618 ± 0,086 | 0,600 | **19,7 %** | 0,578 | **0,769** |

- **Effondrement général** : l'AP perd 35 à 49 points (LR −49, SimpleRNN −43, MLP −38, LSTM −35). Le décalage de domaine domine tout.
- **McNemar** (Bonferroni), sur le split principal :
  - MLP > LR (174 contre 82, p < 10⁻⁶).
  - LSTM > LR (242 contre 169, p = 0,002).
  - MLP > SimpleRNN (p < 10⁻⁵).
  - LSTM > SimpleRNN (p = 0,001).
- **5 autres splits** :
  - La LR a l'AP externe la plus basse sur les 5 splits (0,497 ± 0,015 ; MLP 0,561, SimpleRNN 0,562, LSTM 0,547).
  - Avec le split principal, le **MLP devance la LR sur 6 splits sur 6** (+0,03 à +0,09 d'AP, graine 0).
  - **L'ordre entre les réseaux n'est pas stable** : le SimpleRNN dépasse le LSTM sur 3 splits sur 5.
- **Seuil 0,5** : la LR ne détecte plus que **5,1 %** des smishing SmishTank (MLP 65,7 %, LSTM 63,1 %).
- **Par catégorie** (rappel LR / MLP / SimpleRNN / LSTM) :
  - Account Alert : 0,92 / 0,92 / 0,57 / 0,76.
  - Delivery : 0,82 / 0,80 / 0,42 / 0,69.
  - **Wrong Number/Romance : 0,06 / 0,15 / 0,35 / 0,19.** Ces arnaques conversationnelles n'existent pas dans le
    corpus d'entraînement.
- **Sonde spam** : 57 à 73 % des spams du corpus sont signalés (24 à 39 % des spams ExAIS). Les modèles détectent
  surtout le message commercial non sollicité.

## 9. Robustesse synthétique (qualitative : 4 à 7 cas par catégorie)

| Catégorie | LR | MLP | SimpleRNN | LSTM |
|---|---|---|---|---|
| Négations | 0,67 | 0,83 | 0,83 | 0,73 |
| Avec URL | 0,83 | 0,60 | 0,40 | 0,60 |
| Légitime avec termes sensibles | 0,86 | 0,74 | 0,94 | 0,83 |
| Variantes orthographiques | 1,00 | 1,00 | 0,96 | 0,96 |
| Messages générés v1 (1 548) | 0,67 | 0,59 | 0,67 | 0,75 |

## 10. Courbes d'apprentissage (AP de validation selon la part du train)

| Part du train | LR | MLP | SimpleRNN | LSTM |
|---|---|---|---|---|
| 10 % (≈ 31 smishing) | 0,973 | 0,954 | 0,880 | 0,878 |
| 25 % | **0,990** | 0,978 | 0,932 | 0,943 |
| 50 % | 0,989 | 0,991 | 0,933 | 0,975 |
| 100 % | 0,990 | 0,997 | 0,982 | 0,984 |

- La LR sature dès 25 % des données. Les réseaux ont besoin de toutes les données.
- AP externe du MLP : 0,47 à 10 %, 0,60 à 100 %. Son avantage hors distribution grandit avec la quantité de données.

## 11. Coût

| Modèle | Paramètres | Fichier | Entraînement | Latence pour 1 SMS |
|---|---|---|---|---|
| LR | 36 812 | 0,95 Mo | 0,5 s | ≈ 0,7 ms |
| MLP | 18 913 537 | 72,8 Mo | 26,6 s | ≈ 3-4 ms |
| SimpleRNN | 380 609 | 1,5 Mo | 11,3 s | ≈ 0,15 ms |
| LSTM | 283 521 | 1,1 Mo | 23,2 s | ≈ 0,3 ms |

Les latences sont remesurées à chaque évaluation et varient d'environ 20 %.

---

## 12. Conclusions (réponse à la question)

1. **En distribution**, la non-linéarité et la séquence **n'apportent rien** : la LR est aussi bonne et plus
   simple, plus rapide et explicable. Le corpus est presque linéairement séparable par des indices lexicaux.
2. **Hors distribution**, le MLP, sur les mêmes features, **classe mieux** que la LR. C'est le résultat le plus
   robuste (6 splits sur 6, +0,03 à +0,09 d'AP), mais le gain est petit devant la perte due au domaine (−0,35 à
   −0,49 d'AP). Le LSTM fait aussi mieux que la LR sur le split principal, mais pas de façon systématique.
3. **Les portes du LSTM** rendent l'apprentissage plus fiable que le SimpleRNN en distribution. Leur avantage hors
   distribution **n'est pas robuste** au changement de split.
4. **Conditions d'un gain des réseaux** :
   - assez de données (≥ 50 à 75 % du train) ;
   - seuil choisi sur la validation ;
   - évaluation hors distribution ;
   - plusieurs graines et splits.

   Avec peu de données, la LR l'emporte.
5. **Le choix du seuil et la calibration comptent autant que le modèle.** La LR au seuil 0,5 rate 95 % du smishing
   externe.
6. **Recommandation** : déployer la LR avec un seuil de validation, éventuellement avec le MLP en second avis.
   L'effort suivant doit porter sur des **données récentes et variées**, pas sur l'architecture.

## 13. Limites et menaces à la validité

- **Petit test interne** (62 positifs) : IC larges d'environ 0,08, McNemar peu puissant.
- **Test externe hétérogène** : les positifs viennent des États-Unis (2022-2023), les négatifs du Nigeria
  (2014-2015). Un modèle peut en partie distinguer la source. Le rappel et les fausses alertes sont donc rapportés
  séparément. La prévalence externe est de 37,8 % contre 7,9 % en interne.
- **Données anciennes et étroites** : 412 smishing, dont 219 de 2011.
- **Labels** : la frontière entre spam et smishing est floue (37 textes en conflit) et repose sur l'étiquetage des
  auteurs du jeu de données.
- **Recherche limitée** (16 configs par réseau). Graine déployée fixée à 0. Variance du LSTM hors distribution
  (± 0,13 en rappel).
- **Robustesse synthétique** : 40 cas seulement, donc qualitative. Pas de test adversarial systématique.
- **Périmètre** : SMS en anglais uniquement. Pas un système de sécurité : l'application est une aide à la décision
  et ne bloque rien.
- **Reproductibilité** : bit-exacte sur la même machine. Un autre matériel ou une autre version de PyTorch peuvent
  changer les dernières décimales. oneDNN est désactivé pendant le passage récurrent : sans cela, l'inférence d'un
  SMS seul échoue sur CPU, et la désactivation ne change pas les sorties (vérifié).

---

## 14. Graphiques disponibles (`04_phish_or_legit/reports/figures/`)

| Fichier | Contenu | Usage conseillé |
|---|---|---|
| `eda_class_source_distribution.png` | Corpus : messages par split et label d'origine ; tous les jeux : messages par source et classe | Diapositive données |
| `eda_length_distributions.png` | Distribution des caractères et des tokens par message, par classe | EDA |
| `eda_truncation_rate.png` | Taux de troncature selon `max_len` | Justifier `max_len = 64` |
| `eda_oov_vocab.png` | Taille du vocabulaire et OOV selon `min_freq` (validation et externe) | Justifier `min_freq = 2`, décalage de domaine |
| `eda_distinctive_tokens.png` | Tokens les plus distinctifs par classe | Raccourcis lexicaux |
| `eda_domain_shift.png` | Présence d'URL et de téléphone, et longueur médiane : corpus contre jeux externes | Expliquer la chute externe |
| `performance_comparison.png` | F1, rappel, précision et AP : test interne contre externe (moyenne ± écart-type), plus l'IC bootstrap du F1 | **Diapositive résultat principale** |
| `roc_test.png`, `pr_test.png` | ROC et PR, test interne | Résultats internes |
| `roc_external.png`, `pr_external.png` | ROC et PR, test externe | Généralisation |
| `confusion_test.png`, `confusion_external.png` | Matrices de confusion au seuil de validation | Erreurs |
| `external_recall_by_category.png` | Rappel SmishTank par catégorie et fausses alertes ExAIS | **Où les modèles échouent** |
| `learning_curves.png` | AP de validation et du train, F1 et AP externe selon la part du train | Conditions (quantité de données) |
| `training_curves.png` | Perte train et validation (graine 0) et AP de validation par époque (5 graines). Le MLP sur-apprend dès l'époque 2 : la perte de validation remonte et l'early stopping restaure l'époque 2 | Early stopping, sur-apprentissage |
| `calibration_test.png` | Diagrammes de fiabilité | Calibration et seuils |
| `threshold_tradeoff_val.png` | Précision, rappel et F1 selon le seuil (validation) | Justifier le seuil |
| `complexity_comparison.png` | Paramètres, taille et temps | Coût |

Tableaux prêts à l'emploi (`reports/metrics/`) :
- `summary_metrics.csv`, `confidence_intervals_deployed.json`, `mcnemar_pairwise.csv` ;
- `external_breakdown.csv`, `split_robustness.csv`, `learning_curves.csv` ;
- `conditions_test.csv`, `robustness_summary.csv`, `spam_probe.csv` ;
- `complexity.csv`, `calibration_test.json`, `errors_deployed_models.csv`.

## 15. Démonstration (soutenance)

```bash
cd 04_phish_or_legit && ../.venv/bin/streamlit run app/streamlit_app.py
```

Scénario conseillé :
Scores vérifiés sur les modèles déployés :
1. « Arnaque au lot » (style du corpus) : les 4 modèles le détectent (scores de 0,90 à 1,00).
2. « Colis bloqué » (smishing moderne) : désaccord. LR 0,21, MLP 0,99 et SimpleRNN 0,74 le signalent ; le LSTM
   (0,57 < seuil 0,918) le laisse passer.
3. « Alerte banque légitime (Nigeria, ext.) » : un vrai faux positif. La LR, le MLP et le SimpleRNN la signalent ;
   seul le LSTM la classe légitime (0,006).
4. Passer au seuil 0,5 sur « Colis bloqué » : la LR (0,21) devient « légitime » et le LSTM (0,57) devient
   « phishing ». Le seuil change la décision.
   À l'inverse, « Légitime avec termes sensibles » est bien classé légitime par les 4 modèles.
5. Onglet « Test externe » : la chute de performance.
6. Onglet « Limites ».

## 16. Questions probables du jury et éléments de réponse

- **« Pourquoi pas un transformer (BERT) ? »** Le cahier des charges impose ces 4 modèles. Le problème principal
  est le décalage de données, qu'un modèle plus gros ne corrige pas sans données récentes. C'est une piste.
- **« Le LSTM est-il meilleur que le SimpleRNN ? »** Oui en distribution, de façon stable (F1 0,955 contre 0,934 sur
  5 splits). Hors distribution, cela dépend du split. On ne conclut pas.
- **« Pourquoi la LR a-t-elle un seuil de 0,187 ? »** La régularisation L2 et 7,9 % de positifs tassent ses scores
  vers le bas. Le seuil de validation corrige cela sans toucher au test.
- **« Y a-t-il de la fuite ? »** Non :
  - quasi-doublons groupés avant le split ;
  - ajustements sur le train seul ;
  - test lu une fois ;
  - recouvrement externe vérifié ;
  - ces points sont contrôlés par `tests/test_data_integrity.py`.
- **« Vos résultats sont-ils reproductibles ? »** Oui :
  - `uv.lock` ;
  - graines fixées ;
  - algorithmes déterministes ;
  - `manifest.json` (versions, matériel, empreintes des données, commit) ;
  - les tests reproduisent les prédictions enregistrées.
