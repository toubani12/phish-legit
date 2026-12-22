# MODEL CARD — Phish or Legit v2 (4 modèles)

Artefacts : `04_phish_or_legit/artifacts/`. Chaque modèle est sauvegardé avec son propre préprocesseur.
Le fichier `manifest.json` contient les versions, les graines, le matériel, les empreintes des données et les
hyperparamètres ; `thresholds.json` contient les seuils.

## 1. Usage prévu

- **Prévu** : démonstration pédagogique et objet d'étude comparative. Le système attribue un score de risque à un SMS
  anglais, et ce score aide un humain à décider.
- **Hors périmètre** : le blocage ou la suppression automatique de messages, les e-mails, les langues autres que
  l'anglais, et toute décision sans supervision humaine. **Ce n'est pas un système de sécurité prêt pour la
  production.**
- **Utilisateurs** : enseignants, étudiants, jury.

## 2. Données (détails : [DATASET_CARD.md](DATASET_CARD.md))

Entraînement : 3 667 SMS (288 smishing, 7,85 %). Validation : 785 (62). Test interne : 786 (62). Tous viennent du
*SMS Phishing Dataset* de Mendeley, avec un split stratifié et groupé par quasi-doublons. Le test externe comprend
950 smishing SmishTank (2022-2023) et 1 561 ham ExAIS (2014-2015). Le spam est exclu de la tâche ; il sert uniquement
de sonde.

## 3. Prétraitement commun

`clean_text` (HTML, NFKC, caractères de contrôle, espaces) → `mask_pii` (`<email>`, `<phone>`, `<secret>`) →
`normalize` (minuscules, `<url>`, `<num>` pour les nombres isolés) → `tokenize` (regex : tokens spéciaux,
mots alphanumériques contenant au moins une lettre, ce qui garde `acc0unt` et `paypa1`, contractions comme `don't`,
symboles isolés `! ? £ $`). Pas de suppression des stop words et pas de stemming. Choix validé par une ablation en
validation croisée groupée à 5 plis sur le train (voir EXPERIMENTS § 3).

- **Branche A (LR, MLP)** : **le même** `TfidfVectorizer`, ajusté sur le train seul. Il concatène des n-grammes
  de mots 1-2 et des n-grammes de caractères 2-5 (`char_wb`), avec `min_df = 2` et `sublinear_tf` : **36 811
  features**.
- **Branche B (SimpleRNN, LSTM)** : **le même** vocabulaire, construit sur le train avec `min_freq = 2` :
  **2 876 entrées**, dont `<pad>` = 0 et `<oov>` = 1. La séquence est tronquée ou complétée à `max_len = 64`
  (1,0 % des messages du train sont tronqués). Le *padding* est masqué par `pack_padded_sequence`.

## 4. Architectures et équations

Les quatre modèles produisent un logit z et un score ŷ = σ(z) = 1 / (1 + e^(−z)). La décision est
« Phishing » si ŷ ≥ seuil. La perte est l'entropie croisée binaire (`BCEWithLogitsLoss`), avec un `pos_weight`
optionnel.

### 4.1 Logistic Regression (scikit-learn, liblinear)
`TF-IDF x ∈ ℝ^36 811 → z = wᵀx + b → ŷ = σ(z)`, avec une régularisation L2 (C = 0,3) et sans pondération de classe.
Paramètres : 36 811 + 1 = **36 812**.
Explication native : la contribution de la feature j au logit vaut x_j · w_j (affichée dans l'application).

### 4.2 MLP (PyTorch)
`TF-IDF (36 811) → Dense(512) → ReLU → Dropout(0,2) → Dense(128) → ReLU → Dropout(0,2) → Dense(1) → σ`

| Couche | Poids | Biais | Total |
|---|---|---|---|
| Dense 36 811 → 512 | 18 847 232 | 512 | 18 847 744 |
| Dense 512 → 128 | 65 536 | 128 | 65 664 |
| Dense 128 → 1 | 128 | 1 | 129 |
| **Total** | | | **18 913 537** |

Entraînement : Adam (lr = 1e-3), batch 32, sans weight decay, sans `pos_weight`. Early stopping sur l'AP de
validation (patience 6, max 40 époques), avec restauration des meilleurs poids et clipping de norme 1,0.

### 4.3 SimpleRNN (Many-to-One, PyTorch `nn.RNN`, tanh)
`ids (≤ 64) → Embedding(2 876, 128, padding_idx = 0) → RNN(128 → 64) → h_T → Dropout(0,5) → Dense(64 → 1) → σ`

Équation récurrente, avec **les mêmes W_xh, W_hh et b à chaque pas t** (partage des paramètres dans le temps) :

  h_t = tanh(W_xh · x_t + b_xh + W_hh · h_(t−1) + b_hh),   h_0 = 0,   z = w_oᵀ · Dropout(h_T) + b_o

| Bloc | Calcul | Total |
|---|---|---|
| Embedding | 2 876 × 128 | 368 128 |
| W_xh (64×128) + W_hh (64×64) + b_xh + b_hh | 8 192 + 4 096 + 64 + 64 | 12 416 |
| Dense | 64 + 1 | 65 |
| **Total** | | **380 609** |

Le nombre de paramètres ne dépend pas de la longueur T, ce que vérifie `tests/test_dimensions.py`. Ce même test
recalcule h_T à la main avec l'équation ci-dessus et contrôle que l'ajout de *padding* ne change pas la sortie.
Entraînement : Adam (lr = 1e-3), batch 32, clipping de norme 1,0 (contre l'explosion du gradient en BPTT), sans
`pos_weight`.

### 4.4 LSTM (Many-to-One, PyTorch `nn.LSTM`)
`ids (≤ 64) → Embedding(2 876, 64, padding_idx = 0) → LSTM(64 → 128) → h_T → Dropout(0,5) → Dense(128 → 1) → σ`

  i_t = σ(W_ii x_t + b_ii + W_hi h_(t−1) + b_hi)  — **porte d'entrée** : quelle part du candidat écrire
  f_t = σ(W_if x_t + b_if + W_hf h_(t−1) + b_hf)  — **porte d'oubli** : quelle part de c_(t−1) garder
  g_t = tanh(W_ig x_t + b_ig + W_hg h_(t−1) + b_hg) — candidat
  o_t = σ(W_io x_t + b_io + W_ho h_(t−1) + b_ho)  — **porte de sortie**
  c_t = f_t ⊙ c_(t−1) + i_t ⊙ g_t   — **état de cellule** (chemin additif : le gradient s'atténue moins)
  h_t = o_t ⊙ tanh(c_t)               — **état caché**

| Bloc | Calcul | Total |
|---|---|---|
| Embedding | 2 876 × 64 | 184 064 |
| 4 portes : W_i· (512×64) + W_h· (512×128) + 2 biais (2×512) | 32 768 + 65 536 + 1 024 | 99 328 |
| Dense | 128 + 1 | 129 |
| **Total** | | **283 521** |

Entraînement : Adam (lr = 1e-3), batch 32, clipping 1,0, `pos_weight = n_neg / n_pos ≈ 11,7` (équilibré).

*Note* : PyTorch garde deux vecteurs de biais par porte (b_i· et b_h·), Keras un seul. À taille égale, un LSTM Keras
a donc 512 paramètres de moins ici. Le BiLSTM et le GRU sont volontairement exclus de la comparaison principale.

## 5. Seuils

Deux seuils sont rapportés : la **référence 0,5**, et le seuil qui **maximise le F1 Phishing sur la validation**
(fichier `thresholds.json`). Le second compense des calibrations très différentes d'un modèle à l'autre.
Le test n'a jamais servi à fixer un seuil.

| Modèle | Seuil de validation déployé |
|---|---|
| LR | 0,187 |
| MLP | 0,493 |
| SimpleRNN | 0,417 |
| LSTM | 0,918 |

Le seuil bas de la LR traduit sa sous-confiance. Le seuil haut du LSTM vient de `pos_weight = 11,7`, qui pousse
ses scores vers le haut.

## 6. Performances mesurées

Seuil de validation. Pour les réseaux, moyenne sur 5 graines ; la LR n'a qu'une exécution. Détails, IC et tests :
[EXPERIMENTS.md](EXPERIMENTS.md).

| Modèle | Test interne F1 | Test interne AP | Externe F1 | Externe AP | Rappel SmishTank | Fausses alertes ExAIS |
|---|---|---|---|---|---|---|
| LR | **0,951** | **0,986** | 0,631 | 0,498 | 0,705 | 32,2 % |
| MLP | 0,920 ± 0,014 | 0,978 | **0,658** | **0,598** | **0,707** | 26,9 % |
| SimpleRNN | 0,886 ± 0,027 | 0,931 | 0,536 | 0,504 | 0,520 | 25,2 % |
| LSTM | 0,911 ± 0,014 | 0,931 | 0,618 ± 0,086 | 0,578 | 0,600 | **19,7 %** |

- **Test interne** : aucune différence significative entre les modèles (McNemar avec Bonferroni, p ≥ 0,146 avant
  correction).
- **Test externe** : sur le split principal, le MLP et le LSTM font significativement mieux que la LR et que le
  SimpleRNN. **Mais tous les modèles perdent 35 à 49 points d'AP.**
- **5 splits alternatifs** : LR, MLP et LSTM sont à égalité en distribution (F1 de 0,955 à 0,961). Le MLP devance
  toujours la LR en AP externe (6 splits sur 6, graine 0). L'ordre entre les réseaux sur le test externe change d'un split à l'autre.

## 7. Limites connues

- **Données anciennes et étroites.** Le corpus contient 412 smishing uniques, dont 219 issus de la collection UCI de
  2011 (surtout des arnaques britanniques à numéros surtaxés). Le smishing actuel, avec liens courts, colis et
  banques, est sous-représenté.
- **Raccourcis appris.** Un numéro de téléphone, « £ » ou « claim/prize » suffit souvent à déclencher une alerte.
  Sans numéro, le rappel en test tombe à 0,59-0,79. Les arnaques conversationnelles (« wrong number », romance) sont
  manquées à 65-94 % selon le modèle.
- **Spam.** 57 à 73 % des spams du corpus sont signalés comme phishing : les modèles détectent surtout le message
  commercial non sollicité.
- **Calibration.** Les scores de la LR sont sous-confiants. Hors distribution, aucun score ne doit être lu comme une
  probabilité.
- **Variance.** Le rappel externe du LSTM varie de ± 0,13 selon la graine.
- **Périmètre.** SMS en anglais uniquement ; pas d'e-mails ni d'autres langues ; pas de robustesse adversariale
  testée au-delà de 40 cas écrits à la main.

## 8. Considérations éthiques

- Les numéros, e-mails et identifiants sont masqués avant tout traitement (`mask_pii`).
- Aucun lien des messages n'a été visité.
- Le jeu externe n'est pas redistribué : il est retéléchargé depuis les sources, avec vérification de l'empreinte
  SHA-256.
- Une fausse alerte peut faire ignorer un vrai message (banque, livraison) ; un faux négatif donne une fausse
  assurance. L'application présente donc le score comme une **aide à la décision humaine**, avec ses limites
  visibles. Elle ne bloque et ne supprime rien.

## 9. Reproduire et utiliser

```bash
cd 04_phish_or_legit
../.venv/bin/python -m src.training.final            # réentraîne les 4 modèles (≈ 10 min CPU)
../.venv/bin/python -m src.evaluation.evaluate_all   # métriques et figures
../.venv/bin/streamlit run app/streamlit_app.py      # démonstration
```

En Python, depuis `04_phish_or_legit/` :
`from src.paths import ARTIFACTS; from src.models.registry import load_model;
m = load_model("lstm", ARTIFACTS); m.predict_proba(["texte"])`.
Chaque modèle recharge son propre préprocesseur : vectoriseur TF-IDF ou vocabulaire, avec la normalisation
enregistrée.

