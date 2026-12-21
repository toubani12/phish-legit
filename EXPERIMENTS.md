# EXPERIMENTS — Phish or Legit v2

Toutes les valeurs ci-dessous ont été **mesurées** par les scripts du dépôt. Elles sont lues dans
`04_phish_or_legit/reports/metrics/*.csv|json` (les noms de fichiers sont indiqués). Matériel : Apple M1 Pro,
CPU seul, `torch.set_num_threads(4)`, algorithmes déterministes. Python 3.14.5, torch 2.16.0,
scikit-learn 1.9.1.

## 1. Question scientifique et hypothèses

> Dans quelles conditions les modèles neuronaux non linéaires (MLP) et séquentiels (SimpleRNN, LSTM) améliorent-ils
> la détection du phishing par rapport à une régression logistique ?

On compare les modèles par paires pour isoler un facteur à la fois :
- **LR → MLP** : mêmes features TF-IDF ; seule la **non-linéarité** change.
- **SimpleRNN → LSTM** : même tokenizer, même vocabulaire, même famille de représentation ; seul le **mécanisme de
  mémoire** change (portes et état de cellule).
- **sac de n-grammes → séquence** : TF-IDF (LR, MLP) contre ids + embeddings appris (RNN, LSTM).

Conditions étudiées : quantité de données (courbes d'apprentissage), longueur des messages, présence d'URL ou de
téléphone, provenance (UCI ou autre), **changement de domaine** (test externe), variantes orthographiques, négations
(cas synthétiques), et split (5 autres partitions).

## 2. Protocole commun

| Élément | Choix | Justification |
|---|---|---|
| Partitions | train 70 % / val 15 % / test 15 %, stratifiées **et groupées** (quasi-doublons) | early stopping et seuil sur une validation fixe, identique pour les 4 modèles ; pas de fuite de gabarits |
| Ajustements sur le train seul | TF-IDF (vocabulaire, idf), vocabulaire RNN, poids | `Pipeline` / `fit(train)` explicite |
| Validation | sélection des hyperparamètres, early stopping, seuil, choix de normalisation | – |
| Test interne | rapporté une seule fois, à la fin | – |
| Test externe | SmishTank + ham ExAIS, jamais utilisé pour décider | mesure de la généralisation |
| Métrique de sélection | **AP de validation**, puis log-loss (configs à moins de 0,002 d'AP), puis nombre de paramètres | AP : indépendante du seuil, adaptée à 8 % de positifs ; log-loss : règle de score propre, car les scores sont affichés comme risques |
| Seuils rapportés | 0,5 (référence) et max-F1 sur validation | – |
| Graines | split 42 ; réseaux 0-4 ; modèle déployé = graine 0, **fixée à l'avance** (ce n'est pas la meilleure graine) | – |
| Incertitude | moyenne ± écart-type sur 5 graines ; IC bootstrap à 95 % (2 000 rééchantillonnages stratifiés) ; McNemar exact apparié ; 5 splits alternatifs | – |

La LR (solveur liblinear) est déterministe pour des données fixées : une seule exécution, écart-type nul par
construction.

## 3. Choix du prétraitement (validation croisée groupée à 5 plis sur le train)

Fichier : `selected_preprocessing.json`. Une LR sert de sonde ; on mesure l'AP moyenne sur 5 plis.

| Variante | word 1-2 | char 2-5 |
|---|---|---|
| casse conservée | 0,9980 ± 0,0008 | 0,9942 ± 0,0049 |
| minuscules | 0,9984 ± 0,0011 | 0,9951 ± 0,0051 |
| minuscules + `<url>` | 0,9976 ± 0,0017 | 0,9921 ± 0,0118 |
| **minuscules + `<url>` + `<num>` (défaut)** | 0,9956 ± 0,0013 | 0,9926 ± 0,0076 |

Règle fixée à l'avance : on garde le défaut, sauf si une variante le bat de plus d'une erreur standard **sur les deux
familles de features**. « minuscules » le bat sur les mots, mais pas sur les caractères, donc le défaut est conservé.
Les écarts (≤ 0,003) sont de l'ordre du bruit. Le masquage de `<url>` et `<num>` est gardé parce qu'il réduit la
dépendance aux numéros et domaines précis, qui changent d'une campagne à l'autre. Un premier essai sur la validation
seule (62 positifs) était trop bruité ; il est conservé dans `search_preprocessing_ablation_single_val.csv`.

## 4. Recherche d'hyperparamètres (validation uniquement)

| Modèle | Budget | Espace | AP val (min – max) | Config retenue | AP val |
|---|---|---|---|---|---|
| LR | grille complète, 42 configs | features (3) × C ∈ {0,1 ; 0,3 ; 1 ; 3 ; 10 ; 30 ; 100} × class_weight (2) | 0,970 – 0,992 | word12+char25, C = 0,3 | 0,990 |
| MLP | 16 tirées sur 192 | couches, dropout, lr, wd, batch, pos_weight (features = celles de la LR retenue) | 0,993 – 0,998 | [512, 128], dropout 0,2, batch 32 | 0,998 |
| SimpleRNN | 16 tirées sur 384 | emb, hidden, dropout, lr, wd, batch, max_len, pos_weight | 0,943 – 0,982 | emb 128, h 64, dropout 0,5 | 0,982 |
| LSTM | les **mêmes** 16 configs | idem | 0,969 – 0,987 | emb 64, h 128, dropout 0,5, pos_weight équilibré | 0,985 |

Durée totale de la recherche : environ 10 minutes sur CPU (16 s pour la LR, 208 s pour le MLP, 167 s pour le
SimpleRNN, 237 s pour le LSTM). Le budget est volontairement petit : les AP de validation saturent près de 0,99 et
l'écart-type entre graines (≈ 0,002 à 0,015) est du même ordre que les écarts entre configurations. Une recherche
plus large ferait surtout du sur-ajustement à la validation.

**Correction de la règle de sélection, documentée.** La règle v1 (AP maximale, puis le plus petit modèle dans une
tolérance de 0,002) choisissait une LR avec C = 0,1. Cette LR est si sous-confiante que son F1 à 0,5 vaut **0** sur
la validation. On a ajouté un départage par **log-loss de validation**, avant toute lecture du test (trace :
`search_logreg_rule_v1.csv`). Pour le LSTM, la config 0 (AP 0,9852, log-loss 0,021) est ainsi préférée à la config 3
(AP 0,9867, log-loss 0,026).

## 5. Résultats sur le test interne (786 SMS, 62 smishing)

Version optimisée, seuil choisi sur la validation. Moyenne ± écart-type sur 5 graines pour les réseaux ; la LR est
déterministe. Fichier : `summary_metrics.csv`.

| Modèle | F1 | Précision | Rappel | Spécificité | AP | ROC-AUC | Brier |
|---|---|---|---|---|---|---|---|
| **LR** | **0,951** | 0,967 | **0,935** | 0,997 | **0,986** | **0,998** | 0,020 |
| MLP | 0,920 ± 0,014 | 0,938 | 0,903 ± 0,016 | 0,995 | 0,978 ± 0,003 | 0,996 | **0,009** |
| SimpleRNN | 0,886 ± 0,027 | 0,926 | 0,852 ± 0,027 | 0,994 | 0,931 ± 0,026 | 0,976 | 0,016 |
| LSTM | 0,911 ± 0,014 | **0,968** | 0,861 ± 0,014 | **0,998** | 0,931 ± 0,016 | 0,970 | 0,012 |

- IC bootstrap à 95 % du F1 des modèles déployés (graine 0) : LR 0,951 [0,909 ; 0,984], MLP 0,927 [0,878 ; 0,968],
  SimpleRNN 0,900 [0,838 ; 0,951], LSTM 0,931 [0,873 ; 0,975]. **Les intervalles se recouvrent tous.**
- McNemar exact apparié, corrigé par Bonferroni sur 6 paires : **aucune différence significative** (p brut ≥ 0,146).
  Avec 62 positifs, le test interne ne peut pas départager des modèles à quelques erreurs près
  (`mcnemar_pairwise.csv`).
- Seuil 0,5 : la LR optimisée tombe à F1 = 0,819 (rappel 0,694), parce que ses scores sont tassés vers le bas
  (régularisation L2 et 7,9 % de positifs). Les réseaux bougent peu (MLP 0,926, LSTM 0,911). **Pour la LR, le choix
  du seuil compte plus que le choix du modèle.**
- Baseline et optimisé ne se distinguent pas sur le test : LR 0,959 contre 0,951 ; MLP 0,925 contre 0,920 ;
  SimpleRNN 0,874 contre 0,886 ; LSTM 0,906 contre 0,911.

### Conditions (test interne, `conditions_test.csv`, rappel moyen)

| Condition | n (positifs) | LR | MLP | SimpleRNN | LSTM |
|---|---|---|---|---|---|
| sans numéro de téléphone | 743 (19) | **0,79** | 0,73 | 0,62 | 0,59 |
| avec numéro de téléphone | 43 (43) | 1,00 | 0,98 | 0,95 | 0,98 |
| > 25 tokens | 191 (49) | **0,96** | 0,92 | 0,86 | 0,87 |
| 11-25 tokens | 336 (13) | 0,85 | 0,83 | 0,83 | 0,82 |
| provenance UCI 2011 | 692 (34) | 0,94 | 0,94 | 0,91 | 0,91 |
| autre provenance | 94 (28) | **0,93** | 0,86 | 0,79 | 0,81 |

69 % des smishing du test contiennent un numéro, et ceux qui n'en ont pas sont nettement plus difficiles **pour tous
les modèles**. C'est le signe d'un raccourci appris. Aucun avantage des modèles séquentiels n'apparaît sur les
messages longs : la LR reste devant. Les messages de 10 tokens ou moins ne contiennent aucun smishing dans le test.

## 6. Généralisation : test externe (950 smishing SmishTank + 1 561 ham ExAIS)

Le test externe n'a jamais servi à décider quoi que ce soit. Ses seuils sont ceux de la validation.

| Modèle | F1 | Précision | Rappel | Spécificité | **AP** | ROC-AUC | Fausses alertes (ham ExAIS) |
|---|---|---|---|---|---|---|---|
| LR | 0,631 | 0,572 | 0,705 | 0,678 | 0,498 | 0,721 | 32,2 % |
| **MLP** | **0,658 ± 0,007** | 0,616 | **0,707 ± 0,025** | 0,731 | **0,598 ± 0,017** | 0,763 | 26,9 % |
| SimpleRNN | 0,536 ± 0,071 | 0,555 | 0,520 ± 0,089 | 0,748 | 0,504 ± 0,044 | 0,686 | 25,2 % |
| LSTM | 0,618 ± 0,086 | **0,646** | 0,600 ± 0,127 | **0,803** | 0,578 ± 0,048 | **0,769** | **19,7 %** |

- **Chute générale.** L'AP passe de 0,93-0,99 à 0,50-0,60 et la ROC-AUC de 0,97-1,00 à 0,69-0,77.
  Le changement de domaine domine toutes les différences entre modèles.
- **McNemar** (Bonferroni) :
  - MLP > LR : 174 contre 82 désaccords, p < 10⁻⁶.
  - LSTM > LR : 242 contre 169, p = 0,002.
  - MLP > SimpleRNN : 297 contre 184, p < 10⁻⁵.
  - LSTM > SimpleRNN : 362 contre 268, p = 0,001.
  - MLP contre LSTM et LR contre SimpleRNN : non significatif.
- IC bootstrap du F1 (graine 0) :
  - LR : 0,631 [0,612 ; 0,652].
  - MLP : 0,667 [0,646 ; 0,687].
  - LSTM : 0,626 [0,603 ; 0,651].
  - SimpleRNN : 0,594 [0,571 ; 0,618].
- **Seuil 0,5** : la LR ne détecte plus que **5,1 %** des smishing SmishTank. Le MLP en détecte 65,7 %, le LSTM 63,1 %.
- **Instabilité du LSTM** : le rappel externe varie de ± 0,13 selon la graine, alors que le test interne est stable
  (± 0,014). La graine n'a presque aucun effet en distribution, mais un effet fort hors distribution.

### Rappel par catégorie SmishTank (`external_breakdown.csv`, seuil de validation)

| Catégorie (n) | LR | MLP | SimpleRNN | LSTM |
|---|---|---|---|---|
| Account Alert (275) | **0,92** | **0,92** | 0,57 | 0,76 |
| Advertisement (237) | 0,60 | **0,64** | 0,59 | 0,52 |
| Delivery (141) | **0,82** | 0,80 | 0,42 | 0,69 |
| Prize/Contest (53) | **0,85** | 0,84 | 0,60 | 0,66 |
| Finance/Crypto (60) | 0,58 | **0,65** | 0,48 | 0,47 |
| Wrong Number/Romance (65) | 0,06 | 0,15 | **0,35** | 0,19 |
| sans URL (147) | **0,47** | 0,46 | 0,32 | 0,42 |
| avec URL (803) | 0,75 | **0,75** | 0,56 | 0,63 |

Les arnaques conversationnelles (« wrong number », romance) n'ont aucun équivalent dans le corpus d'entraînement et
passent presque toutes inaperçues. C'est la seule catégorie où un modèle séquentiel (SimpleRNN) fait mieux que les
modèles TF-IDF, mais avec un rappel de 0,35 seulement.

### Sondes spam (le spam n'est pas la classe positive)

Part des spams signalés comme phishing au seuil de validation :

| Jeu de spam | LR | MLP | SimpleRNN | LSTM |
|---|---|---|---|---|
| spam du corpus, test (63) | 73 % | 71 % | 57 % | 64 % |
| spam ExAIS (1 251) | 39 % | 28 % | 24 % | 27 % |

Les modèles apprennent largement « message commercial non sollicité », pas seulement « tentative de vol
d'identifiants ». Ce résultat est attendu, car smishing et spam partagent leur style. Il justifie que le spam ait été
exclu de la tâche binaire plutôt que fusionné avec le phishing.

## 7. Robustesse synthétique (`robustness_summary.csv`, accuracy)

| Catégorie (n) | LR | MLP | SimpleRNN | LSTM |
|---|---|---|---|---|
| légitime avec termes sensibles (7) | 0,86 | 0,74 | **0,94** | 0,83 |
| négation (6) | 0,67 | **0,83** | **0,83** | 0,73 |
| très court (7) | **1,00** | 0,94 | 0,97 | 0,97 |
| long (4) | **1,00** | 0,75 | 0,70 | 0,85 |
| variantes orthographiques (5) | **1,00** | **1,00** | 0,96 | 0,96 |
| sans URL (5) | **0,80** | **0,80** | 0,72 | 0,68 |
| avec URL (6) | **0,83** | 0,60 | 0,40 | 0,60 |
| messages générés du lab d'origine (1 548) | 0,67 | 0,59 | 0,67 | **0,75** |

Avec 4 à 7 cas par catégorie, une erreur déplace l'accuracy de 0,14 à 0,25 : ces chiffres sont **qualitatifs**.
Les réseaux gèrent un peu mieux les négations. La LR reste meilleure sur les liens. Les messages générés de la
version 1 (gabarits) donnent des résultats contrastés : le MLP signale presque tout (rappel phishing 0,89, mais
seulement 0,50 sur les légitimes), alors que les modèles séquentiels font l'inverse.

## 8. Courbes d'apprentissage (`learning_curves.csv`, 3 tirages groupés par fraction)

AP de validation (moyenne ± écart-type) et AP externe selon la fraction du train :

| Fraction (positifs) | LR val | MLP val | SimpleRNN val | LSTM val | LR ext. | MLP ext. | SimpleRNN ext. | LSTM ext. |
|---|---|---|---|---|---|---|---|---|
| 10 % (≈ 31) | 0,973 ± 0,023 | 0,954 ± 0,036 | 0,880 ± 0,044 | 0,878 ± 0,086 | 0,42 | 0,47 | 0,47 | 0,40 |
| 25 % (≈ 71) | **0,990** | 0,978 | 0,932 | 0,943 | 0,46 | 0,48 | 0,48 | 0,47 |
| 50 % (140) | 0,989 | 0,991 | 0,933 | 0,975 | 0,45 | 0,55 | 0,50 | 0,49 |
| 75 % (216) | 0,990 | 0,993 | 0,954 | 0,981 | 0,48 | 0,58 | 0,55 | 0,50 |
| 100 % (288) | 0,990 | **0,997** | 0,982 | 0,984 | 0,50 | **0,60** | 0,48 | 0,55 |

- La LR **sature dès 25 %** des données (≈ 70 smishing). Les réseaux progressent encore entre 50 % et 100 %. Le MLP
  dépasse la LR à partir de 50 %. Le LSTM et le SimpleRNN ne s'en approchent qu'avec la totalité du train
  (0,984 et 0,982 contre 0,990).
- Avec peu de données (10 %), la LR est la plus sûre. Au seuil 0,5, son F1 de validation s'effondre (0,02), mais son
  classement reste bon (AP 0,97) : c'est encore un problème de calibration, pas de séparation.
- Sur le test externe, l'avantage du MLP sur la LR devient net à partir de 50 % du train (0,55 contre 0,45) et grandit
  avec les données. Avec 10 %, les écarts sont dans le bruit (écart-type ≈ 0,04 à 0,07).

## 9. Sensibilité au split (`split_robustness.csv`, 5 autres partitions groupées, graine 0)

Chaque split réapplique le même protocole : configs retenues, seuil de validation, puis test et externe.

| Modèle | Test F1 (seuil val.) | Test F1 à 0,5 | Test AP | Externe AP | Rappel SmishTank | Fausses alertes ExAIS |
|---|---|---|---|---|---|---|
| LR | 0,957 ± 0,017 | 0,828 ± 0,043 | 0,993 ± 0,004 | **0,497 ± 0,015** | 0,587 ± 0,052 | 27,1 % ± 2,8 |
| MLP | **0,961 ± 0,015** | **0,959 ± 0,010** | **0,995 ± 0,005** | 0,561 ± 0,034 | 0,554 ± 0,141 | 24,8 % ± 6,4 |
| SimpleRNN | 0,934 ± 0,015 | 0,944 ± 0,018 | 0,975 ± 0,014 | 0,562 ± 0,024 | 0,457 ± 0,171 | **18,9 % ± 7,4** |
| LSTM | 0,955 ± 0,009 | 0,943 ± 0,016 | 0,983 ± 0,008 | 0,547 ± 0,040 | **0,650 ± 0,111** | 26,4 % ± 4,0 |

Ce que les 5 splits **confirment** :
- En distribution, la LR, le MLP et le LSTM sont équivalents (F1 de 0,955 à 0,961, écarts inférieurs à
  l'écart-type). Le SimpleRNN reste un peu derrière.
- Au seuil 0,5, la LR est toujours la plus mauvaise : c'est un problème de calibration.
- Sur le test externe, **la LR a l'AP la plus basse dans les 5 splits sur 5** (0,48 à 0,51 ; réseaux 0,49 à 0,61).

Ce qu'ils **ne confirment pas** :
- L'ordre entre les trois réseaux sur le test externe. Le SimpleRNN a une AP externe plus haute que le LSTM sur 3
  splits sur 5, alors qu'il était nettement derrière sur le split principal (0,50 contre 0,58).
- Le rappel externe et le taux de fausses alertes des réseaux varient fortement d'un split à l'autre (écart-type
  jusqu'à 0,17), parce que le seuil de validation transfère mal hors distribution.

Les différences entre réseaux mesurées sur le split principal (§ 6) doivent donc être lues comme **dépendantes du
split**.

## 10. Coût (`complexity.csv`, modèles déployés, CPU M1 Pro, 4 threads)

| Modèle | Paramètres | Taille | Entraînement | Inférence par lot | Latence 1 SMS | Époque retenue |
|---|---|---|---|---|---|---|
| LR | 36 812 | 0,95 Mo | 0,5 s | 0,11 ms/msg | 0,69 ms | – |
| MLP | 18 913 537 | 72,8 Mo | 26,6 ± 12,3 s | 0,15 ms/msg | 3,2 ms | 4,2 |
| SimpleRNN | 380 609 | 1,5 Mo | 11,3 ± 4,2 s | 0,05 ms/msg | 0,15 ms | 7,2 |
| LSTM | 283 521 | 1,1 Mo | 23,2 ± 5,6 s | 0,07 ms/msg | 0,28 ms | 5,8 |

Les temps d'inférence sont remesurés à chaque évaluation et varient d'environ 20 % d'une exécution à l'autre. Les
temps d'entraînement sont des moyennes sur 5 graines. Le MLP a 514 fois plus de paramètres que la LR. Sa première couche porte 99,7 % de ses poids, parce que
l'entrée TF-IDF a 36 811 dimensions. Tous les modèles restent utilisables en temps réel sur un portable.

## 11. Calibration (test, `calibration_test.json`)

| Modèle | Brier | ECE (10 classes) |
|---|---|---|
| LR | 0,020 | 0,057 |
| MLP | 0,008 | 0,010 |
| SimpleRNN | 0,014 | 0,012 |
| LSTM | 0,010 | 0,010 |

La LR est sous-confiante : la tranche de scores la plus haute (score moyen de 0,49) contient 77 % de smishing. Les
réseaux, entraînés jusqu'au point d'arrêt sur l'AP, sont mieux calibrés **en distribution**. Ce n'est plus le cas
hors distribution : le score de Brier externe varie de 0,24 à 0,30 selon le modèle.

## 12. Réponse à la question scientifique

1. **En distribution** (même corpus, même époque), les modèles non linéaires et séquentiels **n'améliorent pas** la
   détection. Sur le split principal, la LR obtient les meilleurs F1, AP et ROC-AUC, sans différence significative.
   Sur 5 autres splits, LR, MLP et LSTM sont à égalité (F1 de 0,955 à 0,961). Le corpus est
   presque linéairement séparable par des indices lexicaux (« claim », « prize », `<phone>`, « £ »). La
   non-linéarité et l'ordre des mots n'ont rien à exploiter de plus.
2. **Sous changement de domaine** (smishing américain 2022-2023, ham nigérian 2014-2015), le MLP classe
   mieux que la LR. **C'est le résultat le plus robuste de l'étude** : à graine égale (0), le MLP a une AP externe
   supérieure à celle de la LR **sur les 6 splits évalués** (+0,03 à +0,09). Sur les 5 splits alternatifs, la LR est
   même la dernière des quatre modèles. Ce n'est pas le cas sur le split principal, où le SimpleRNN déployé
   (0,474) est sous la LR (0,498).
   - Le **MLP**, sur les mêmes features, isole l'effet de la non-linéarité : AP de 0,50 à 0,60, fausses alertes de
     32 % à 27 %, McNemar p < 10⁻⁶ sur le split principal ; AP de 0,50 à 0,56 en moyenne sur 5 splits.
   - Le **LSTM** fait moins de fausses alertes que la LR sur le split principal (20 % contre 32 %, p = 0,002).

   Le gain reste **petit devant la perte due au domaine** (de 35 à 49 points d'AP ; 49 pour la LR). Aucun modèle n'est fiable sur le
   smishing récent, et le seuil de validation transfère mal hors distribution.
3. **Portes (SimpleRNN → LSTM).** Sur le split principal, le LSTM fait mieux que le SimpleRNN hors distribution
   (AP 0,58 contre 0,50, McNemar p = 0,001) et en distribution (F1 0,911 contre 0,886). Sur 5 autres splits,
   l'avantage en distribution se confirme (0,955 contre 0,934), mais **pas l'avantage externe** (AP 0,547 contre
   0,562). Les portes rendent l'apprentissage plus fiable sur ce corpus, mais on ne peut pas conclure qu'elles
   généralisent mieux.
4. **Conditions d'un gain des réseaux :**
   - assez de données (au moins 50 à 75 % des ~290 smishing du train) ;
   - un seuil choisi sur la validation ;
   - une évaluation hors distribution ;
   - plusieurs graines et plusieurs splits, car le gain externe des réseaux récurrents varie fortement (écart-type
     du F1 externe du LSTM de 0,086 entre graines ; rappel externe ± 0,11 à 0,17 entre splits).

   Avec peu de données ou une évaluation en distribution, la LR est le meilleur choix : elle est la plus simple,
   la plus rapide (0,5 s d'entraînement) et la seule à s'expliquer nativement.
5. **Recommandation.** Pour un déploiement pédagogique, on retient la LR avec un seuil de validation, éventuellement
   accompagnée du MLP en second avis. Pour aller plus loin, il faut des **données récentes et variées** plutôt qu'une
   architecture plus complexe.

## 13. Menaces à la validité

- **Validité interne** :
  - Test interne petit (62 positifs) : les IC du F1 sont larges d'environ 0,08 et le test de McNemar manque de
    puissance.
  - Recherche d'hyperparamètres limitée à 16 configs par réseau.
  - Graine de déploiement fixée à 0 et non choisie.
  - LR évaluée sur une seule exécution, puisqu'elle est déterministe.
- **Validité externe** :
  - Le test externe mélange deux sources, deux pays et deux époques : positifs SmishTank (États-Unis, 2022-2023)
    et négatifs ExAIS (Nigeria, 2014-2015).
  - Un modèle peut donc en partie distinguer **la source** plutôt que le phishing. L'AP dépend aussi de la
    prévalence externe, ici 37,8 % contre 7,9 % en interne.
  - Le rappel sur SmishTank et le taux de fausses alertes sur ExAIS sont donc rapportés séparément.
- **Validité de construit** :
  - Les étiquettes « smishing » du corpus Mendeley ont été attribuées par les auteurs du jeu de données.
  - 74 lignes en conflit (37 textes étiquetés à la fois spam et smishing) montrent que la frontière entre spam et
    phishing est floue.
  - Le spam est donc exclu de la tâche binaire et sert de sonde.
- **Fuites contrôlées** :
  - Quasi-doublons regroupés avant le split.
  - Aucun texte commun entre les splits (vérifié par test).
  - Une seule correspondance exacte entre le test externe et le corpus (« Ok »), retirée.
  - Vectoriseur et vocabulaire ajustés sur le train seul.
  - Le test n'a jamais servi à décider.
- **Reproductibilité** :
  - Algorithmes déterministes ; prédictions de test reproduites à 1e-5 près par `tests/`.
  - oneDNN est désactivé pendant le passage récurrent : sans cela, l'inférence d'un message seul échoue sur CPU.
    La désactivation ne change pas les prédictions, ce qui a été vérifié.
  - Un matériel ou une version de PyTorch différents peuvent changer les dernières décimales.

