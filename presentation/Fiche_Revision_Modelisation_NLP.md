# Fiche de révision — Modélisation NLP (Phish or Legit)

À relire la veille. Tous les chiffres sont ceux du projet (`reports/metrics/`, `artifacts/`).

## 1. Le problème en une ligne

Classification binaire d'un SMS anglais : **y = 1 smishing**, **y = 0 legit** ; le **spam est exclu** (sonde).
Modèle → logit z → **ŷ = σ(z) = 1 / (1 + e^(−z))** → décision **ŷ ≥ τ**, τ choisi sur la validation.

## 2. Les chiffres à connaître par cœur

| Élément | Valeur |
|---|---|
| Brut Mendeley | 5 971 (4 844 ham · 638 smishing · 489 spam) |
| Conflits de labels retirés | 37 textes · 74 lignes |
| Doublons exacts retirés | 229 (189 smishing, 22 spam, 18 ham) |
| Corpus canonique | **5 668** (4 826 ham · 412 smishing · 430 spam) |
| Tâche binaire | **5 238** (412 smishing = 7,87 %, ratio 11,7 : 1) |
| Train / val / test | **3 667 (288) / 785 (62) / 786 (62)** |
| Quasi-doublons | cos ≥ 0,9 sur n-grammes car. 3-5 → 141 groupes, 334 SMS |
| Test externe | **2 511** = 950 smishing SmishTank (US 2022-23) + 1 561 ham ExAIS (Nigeria 2014-15) ; prévalence 37,8 % |
| Sonde spam externe | 1 251 spams ExAIS |
| Provenance | 219/412 smishing et 4 375/4 826 ham issus de UCI 2011 |
| URL dans le smishing | 21,4 % (corpus) → 84,5 % (SmishTank) |
| Téléphone dans le smishing | 73,8 % → 9,2 % |
| Téléphone dans le ham | 0,1 % (corpus) → 15,5 % (ExAIS) |
| OOV (min_freq 2) | 8,5 % val · 17,2 % SmishTank · 22,1 % ham ExAIS |
| Longueur médiane | 13 tokens (ham) · 29 (smishing) |
| max_len = 64 | 0,98 % tronqués, 0 smishing |
| Vocabulaire | 2 874 + `<pad>` (0) + `<oov>` (1) = **2 876** |
| TF-IDF | 10 657 (mots 1-2) + 26 154 (car. 2-5) = **36 811** |

## 3. Pipeline de prétraitement (sans état → pas de fuite)

`clean_text` (HTML, NFKC, contrôle, espaces) → `mask_pii` (`<phone>`, `<email>`, `<secret>`) → `normalize` (minuscules, `<url>`, `<num>`) → `tokenize` (regex : tokens spéciaux, mots avec ≥ 1 lettre comme `acc0unt`, contractions, symboles `! ? £ $`).
Pas de stop words retirés (négations gardées), pas de stemming. Choix validé par ablation en CV groupée 5 plis (écarts ≤ 0,003).

## 4. Représentations

- **TF-IDF** (LR, MLP) : tf′ = 1 + ln tf ; idf = ln((1+N)/(1+df)) + 1 ; L2 par bloc ; `min_df = 2` ; ajusté sur le train seul.
- **Indices + embedding** (SimpleRNN, LSTM) : ids (B, 64) → E ∈ ℝ^(2 876 × d) → X (B, 64, d) ; padding ignoré par `pack_padded_sequence`.
- Lexical (ordre local, 36 811 dim. creuses) ≠ séquentiel (ordre complet, dense, vocabulaire fermé).

## 5. Architectures et paramètres (PyTorch, vérifiés)

| Modèle | Architecture | Paramètres |
|---|---|---|
| LR | z = wᵀx + b ; L2, C = 0,3, liblinear | 36 811 + 1 = **36 812** |
| MLP | 36 811 → 512 (ReLU, dropout 0,2) → 128 (ReLU, dropout 0,2) → 1 | 18 847 744 + 65 664 + 129 = **18 913 537** |
| SimpleRNN | Emb(2 876, 128) → RNN tanh H = 64 → h_T → dropout 0,5 → Dense 1 | 368 128 + 12 416 + 65 = **380 609** |
| LSTM | Emb(2 876, 64) → LSTM H = 128 → h_T → dropout 0,5 → Dense 1 | 184 064 + 99 328 + 129 = **283 521** |

Formules :
- Dense : d_in·d_out + d_out.
- RNN (PyTorch) : H·d + H·H + **2H** ; LSTM : **4 ×** (H·d + H·H + 2H). Keras : un seul biais → −H (RNN) ou −4H (LSTM) ; ici LSTM Keras = 283 009.
- 99,65 % des poids du MLP sont dans la 1ʳᵉ couche (36 811 × 512).

## 6. Équations

SimpleRNN : **hₜ = tanh(W_ih xₜ + b_ih + W_hh hₜ₋₁ + b_hh)**, h₀ = 0, mêmes poids à chaque t (partage) ; Many-to-One : z = w_oᵀ h_T + b_o.

LSTM :
- fₜ = σ(W_if xₜ + b_if + W_hf hₜ₋₁ + b_hf) — oubli
- iₜ = σ(W_ii xₜ + b_ii + W_hi hₜ₋₁ + b_hi) — entrée
- gₜ = tanh(W_ig xₜ + b_ig + W_hg hₜ₋₁ + b_hg) — candidat
- oₜ = σ(W_io xₜ + b_io + W_ho hₜ₋₁ + b_ho) — sortie
- **cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ gₜ** (chemin additif) ; **hₜ = oₜ ⊙ tanh(cₜ)**

Gradient évanescent : ∂h_T/∂h_k = Π diag(1 − hₜ²) W_hh → 0 si norme < 1. Clipping de norme 1,0 contre l'explosion.

Perte : **ℒ = −[w₊ y ln σ(z) + (1 − y) ln(1 − σ(z))]** (BCEWithLogitsLoss ; w₊ = 11,7 pour le LSTM seulement).

## 7. Protocole

- Split 70/15/15 : `StratifiedGroupKFold` 20 plis → 14/3/3, graine 42, stratifié (3 classes), groupé (quasi-doublons).
- Train → apprentissage ; validation → hyperparamètres, early stopping, seuil ; test → une seule lecture ; externe → généralisation, jamais pour décider.
- Recherche : LR grille 42 ; MLP 16/192 ; SimpleRNN 16/384 ; LSTM mêmes 16. Sélection : AP val → log-loss (tol. 0,002) → nb de paramètres.
- Adam lr 1e-3, batch 32, clipping 1,0 ; early stopping AP val, patience 6, max 40 (époques retenues 4,2 / 7,2 / 5,8).
- Seuils de validation (déployés, graine 0) : **LR 0,187 · MLP 0,493 · SimpleRNN 0,417 · LSTM 0,918**.
- Incertitude : 5 graines (0-4), déployée = 0 fixée à l'avance ; bootstrap 2 000 ; McNemar exact + Bonferroni ; 5 splits alternatifs ; courbes d'apprentissage 5 × 3.

## 8. Métriques

- Précision = VP/(VP+FP) ; Rappel = VP/(VP+FN) ; F1 = 2PR/(P+R) (à un seuil).
- **AP = Σ (Rₙ − Rₙ₋₁) Pₙ** : aire sous PR, indépendante du seuil ; hasard = prévalence (0,079 interne, 0,378 externe).
- Balanced accuracy = (TPR + TNR)/2 ; Brier = moyenne (ŷ − y)² ; ECE sur 10 classes.
- « Toujours Legit » : accuracy **92,1 %** (724/786), rappel 0, F1 0.

## 9. Résultats (5 graines, seuil de validation)

| | LR | MLP | SimpleRNN | LSTM |
|---|---|---|---|---|
| F1 test | **0,951** | 0,920 | 0,886 | 0,911 |
| AP test | **0,986** | 0,978 | 0,931 | 0,931 |
| AP externe | 0,498 | **0,598** | 0,504 | 0,578 |
| Perte d'AP | −49 | −38 | −43 | −35 |
| Rappel SmishTank | 0,705 | **0,707** | 0,520 | 0,600 |
| Fausses alertes ExAIS | 32,2 % | 26,9 % | 25,2 % | **19,7 %** |
| Entraînement | 0,5 s | 26,6 s | 11,3 s | 23,2 s |

- Interne : **aucune différence significative** (McNemar p brut ≥ 0,146 ; IC du F1 se recouvrent ; ex. LR [0,909 ; 0,984]).
- Externe (split principal) : MLP > LR (174 vs 82, p < 10⁻⁶) ; LSTM > LR (p = 0,002) ; MLP > SimpleRNN ; LSTM > SimpleRNN (p = 0,001).
- 6 splits : **MLP > LR en AP externe 6/6** (+0,03 à +0,09) ; SimpleRNN > LSTM sur 3/5 splits alternatifs → ordre entre réseaux instable.
- Seuil LR externe : 0,5 → rappel 5,1 %, précision 24,6 %, FPR 9,4 % ; 0,187 → **70,5 %**, 57,2 %, **32,2 %** (+622 VP, +355 FP).
- Catégories : Account Alert 0,92 (LR, MLP) ; **Wrong Number/Romance 0,06-0,35**.
- Courbes d'apprentissage : LR sature à 25 % du train ; réseaux progressent jusqu'à 100 % ; MLP AP externe 0,47 → 0,60.

## 10. Démo (scores réels, seuils de validation)

| Exemple synthétique | LR | MLP | SimpleRNN | LSTM |
|---|---|---|---|---|
| Arnaque au lot | 0,895 | 1,000 | 0,985 | 1,000 |
| Colis bloqué | 0,207 | 0,987 | 0,739 | 0,566 (manqué) |
| Alerte banque légitime | 0,203 | 0,977 | 0,996 | 0,006 |
| Légitime avec termes sensibles | 0,138 | 0,031 | 0,000 | 0,000 |

## 11. Conclusion à réciter

1. En distribution, la non-linéarité et la séquence n'apportent rien de mesurable : la LR suffit.
2. Hors distribution, le MLP aide un peu (répliqué), mais tous perdent 35 à 49 points d'AP.
3. Le seuil et la calibration comptent autant que le modèle.
4. **Le facteur limitant est la donnée, pas l'architecture.**
5. Pas de vainqueur universel : LR (léger, explicable), MLP (second avis hors distribution), LSTM (moins de fausses alertes, instable).

## 12. Pièges à éviter à l'oral

- Ne pas dire « la LR est meilleure » en interne : dire « au moins aussi bonne, sans différence significative ».
- Ne pas présenter 0,187 comme un gain gratuit : +355 fausses alertes.
- Ne pas présenter le test externe comme une estimation de production : il est composite.
- Ne pas attribuer l'écart LR/LSTM à la seule architecture : la représentation change aussi.
- Distinguer moyennes 5 graines (tableaux) et modèles déployés graine 0 (courbes PR, matrices, démo).
