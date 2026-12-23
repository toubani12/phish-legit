# Questions difficiles du jury — réponses préparées

Toutes les réponses s'appuient sur les fichiers du projet (`reports/metrics/*.csv|json`, `artifacts/`, code `src/`).
Format conseillé à l'oral : **réponse courte d'abord (1 phrase), puis la preuve chiffrée, puis la limite.**
Les numéros entre crochets renvoient aux diapositives de la version à 30 diapositives (ex. [32] = la chute externe). Les détails qui étaient en annexe sont repris dans les réponses ci-dessous et dans la fiche de révision.

---

## A. Données : taille, provenance, équilibre

**1. Pourquoi 5 238 messages ?**
Ce n'est pas un nombre choisi : c'est tout ce qui reste du corpus Mendeley après nettoyage, une fois le spam exclu. 5 971 lignes brutes − 74 lignes en conflit de labels − 229 doublons exacts = 5 668 SMS ; − 430 spams = 5 238 (4 826 legit + 412 smishing). Vérifié dans `data_build_log.json` et par `wc -l` des fichiers [6-8].

**2. Pourquoi seulement 412 positifs ?**
Le jeu brut contient 638 smishing, mais 189 sont des doublons exacts et 37 textes sont aussi étiquetés spam. Garder les doublons aurait gonflé les scores et créé des fuites entre partitions. 412 smishing uniques, c'est peu ; c'est la limite principale de l'étude, et c'est pourquoi on mesure l'incertitude (5 graines, bootstrap, 5 autres splits) et la généralisation sur 950 smishing externes.

**3. 412 positifs suffisent-ils pour entraîner un réseau de 18,9 millions de paramètres ?**
Pour l'entraîner sans sur-apprendre, il faut de la régularisation : dropout 0,2 et early stopping sur l'AP de validation (époque retenue en moyenne 4,2 ; sur la graine 0, la perte de validation remonte dès l'époque 2). Les courbes d'apprentissage montrent que le MLP progresse encore entre 50 % et 100 % du train (AP val 0,991 → 0,997) : il est limité par les données. La LR, elle, sature dès 25 %.

**4. Pourquoi exclure le spam de la tâche binaire ?**
Parce que le spam n'est pas du phishing : il vend, il ne vole pas. La v1 renommait 300 spams en « phish », ce que l'audit a classé critique. Fusionner les deux aurait mesuré « message commercial non sollicité » plutôt que « tentative de fraude ». Le spam reste dans les fichiers (label vide) comme sonde : 57 à 73 % des spams du corpus sont signalés, ce qui montre que les modèles confondent déjà en partie les deux [5].

**5. Pourquoi ne pas faire une classification à 3 classes ?**
La question de recherche porte sur le phishing. Et la frontière spam/smishing est floue dans les labels : 37 textes identiques étiquetés des deux façons et 13 groupes de quasi-doublons mixtes. Une tâche à 3 classes est une extension possible, mais elle mesurerait surtout le bruit d'annotation.

**6. Pourquoi ne pas équilibrer les classes artificiellement (SMOTE, sous-échantillonnage) ?**
Pour garder la prévalence réelle (7,9 %) et des scores interprétables. Le déséquilibre est traité autrement : métrique adaptée (AP), seuil choisi sur la validation, et `pos_weight` testé comme hyperparamètre (retenu seulement pour le LSTM, ≈ 11,7). SMOTE sur des vecteurs TF-IDF crée des « messages » qui n'existent pas, et le sous-échantillonnage jette des données déjà rares. La v1 fixait artificiellement 20 % de positifs : c'était noté comme défaut dans l'audit (D7).

**7. Le corpus est-il représentatif ?**
Non, et c'est mesuré. 219 des 412 smishing et 91 % du ham viennent de la collection UCI de 2011 (Royaume-Uni, étudiants de Singapour). Le smishing appris est ancien et orienté numéro surtaxé : 73,8 % contiennent un téléphone, 21,4 % une URL. Dans SmishTank (2022-2023), c'est 9,2 % et 84,5 %. C'est précisément ce que révèle le test externe [12, 33].

**8. Pourquoi utiliser une copie miroir du jeu Mendeley ?**
Le téléchargement officiel passe par un challenge Cloudflare qu'on ne doit pas contourner par script. Le dépôt de recherche SMISH_DT redistribue le fichier ; ses effectifs par label (4 844 ham, 489 spam, 638 smishing) correspondent exactement à la description officielle, et l'empreinte SHA-256 est documentée.

**9. Quelles sont les licences ? Pouvez-vous redistribuer les données ?**
Mendeley : CC BY 4.0, versionné avec attribution. SmishTank et ExAIS : pas de licence explicite, donc fichiers bruts et dérivés exclus de git ; ils se reconstruisent avec `python -m src.data.fetch` (vérification SHA-256). Les rapports versionnés ne contiennent aucun texte externe, seulement des identifiants et des scores, ce que vérifie un test automatique. Les exemples de la présentation sont synthétiques.

**10. Quelle est la différence entre données réelles et synthétiques dans votre étude ?**
Réelles : Mendeley, SmishTank, ExAIS (9 430 messages). Synthétiques : 40 cas écrits à la main et 1 548 messages générés de la v1 (`is_synthetic = 1`). Les synthétiques ne servent jamais à entraîner ni à décider : uniquement à des tests de robustesse qualitatifs (4 à 7 cas par catégorie).

**11. Comment avez-vous traité les données personnelles ?**
`mask_pii` remplace les numéros (≥ 7 chiffres, hors URL) par `<phone>`, les e-mails par `<email>` et les valeurs après « password: » ou « PIN: » par `<secret>`, de la même façon pour toutes les sources (727 téléphones, 23 e-mails, 4 secrets dans le corpus). Les noms propres ne sont pas masqués (pas de NER fiable sur ce type de texte) : c'est une limite. Aucun lien des messages n'a été visité.

**12. Qu'est-ce qu'un artefact, et lesquels avez-vous retirés ?**
Un indice qui révèle la source, pas le contenu. Une tabulation initiale due à l'OCR était présente dans 19,6 % des smishing bruts et 0,1 % des ham ; l'entité HTML `&lt;#&gt;` n'apparaissait que dans le ham. Sans nettoyage, le modèle aurait appris « tabulation = phishing ». À l'inverse, le symbole « £ » (28,8 % des smishing) est une corrélation réelle : conservée, mais son effet est discuté comme raccourci.

**13. Pourquoi ce test externe précisément ?**
Parce que le corpus principal n'est pas daté : un split temporel est impossible. SmishTank fournit du smishing récent (2022-2023, États-Unis), signalé par le public et catégorisé ; ExAIS fournit des SMS légitimes réellement reçus (Nigeria). Ensemble, ils testent un changement d'époque, de pays et de vocabulaire.

**14. Votre test externe mélange deux sources. N'est-ce pas un biais ?**
Si, et je le dis explicitement. Positifs américains et négatifs nigérians : un modèle peut en partie séparer des sources plutôt que l'intention. C'est pourquoi je rapporte séparément le rappel sur SmishTank (ne dépend que des positifs) et le taux de fausses alertes sur ExAIS (ne dépend que des négatifs). Ce test mesure la généralisation, pas une performance de production [33].

---

## B. Protocole et fuites

**15. Comment évitez-vous les doublons entre partitions ?**
En trois niveaux. 1) Doublons exacts sur le texte normalisé : retirés (229). 2) Quasi-doublons : similarité cosinus ≥ 0,9 sur des n-grammes de caractères 3-5, composantes connexes calculées sans les labels → 141 groupes (334 SMS), chaque groupe affecté entier à un seul split via `StratifiedGroupKFold`. 3) `tests/test_data_integrity.py` vérifie qu'aucun groupe ni texte normalisé n'est partagé. Le recouvrement externe a aussi été contrôlé : 1 doublon (« Ok ») retiré, 0 quasi-doublon [28].

**16. Pourquoi 70/15/15 et pas une validation croisée ?**
Les réseaux ont besoin d'une validation fixe pour l'early stopping et le seuil, identique pour les quatre modèles. En 70/15/15, validation et test gardent 62 positifs chacun ; en 80/10/10, il n'en resterait qu'environ 41. On compense le petit test par des IC bootstrap, 5 graines et 5 splits alternatifs. La validation croisée groupée est utilisée pour l'ablation du prétraitement.

**17. Comment le split est-il construit ?**
20 plis `StratifiedGroupKFold` (graine 42) : 14 plis pour le train, 3 pour la validation, 3 pour le test. Stratifié sur le label à 3 classes (ham, smishing, spam) pour garder les proportions ; groupé par quasi-doublons.

**18. Y a-t-il une fuite par le prétraitement ?**
Non. `clean_text`, `mask_pii` et `normalize` sont sans état (rien n'est appris) : les appliquer à tout le corpus ne transmet aucune information. Le TF-IDF (vocabulaire, idf) et le vocabulaire des réseaux sont ajustés sur le train seul.

**19. Le test a-t-il servi à quelque chose avant l'évaluation finale ?**
Non. Il est lu une fois. La règle de sélection a été corrigée (ajout du départage par log-loss) avant toute lecture du test ; la règle v1 est conservée dans `search_logreg_rule_v1.csv`. Le test externe n'a servi à aucune décision : ni entraînement, ni réglage, ni seuil, ni choix de modèle.

**20. Pourquoi avoir corrigé la règle de sélection ? N'est-ce pas du p-hacking ?**
La règle v1 (AP maximale puis le plus petit modèle à 0,002 près) choisissait une LR avec C = 0,1 si sous-confiante que son F1 de validation au seuil 0,5 valait 0. Le problème était visible sur la validation seule. La correction (départage par log-loss, règle de score propre) a été faite et documentée avant de lire le test ; l'ancienne règle et ses résultats restent dans le dépôt.

**21. Comment avez-vous choisi les hyperparamètres ?**
Recherche à budget fixe sur la validation seulement : grille complète de 42 configs pour la LR, 16 configurations tirées sur 192 (MLP) et 384 (SimpleRNN), les mêmes 16 pour le LSTM. Critère : AP de validation, puis log-loss, puis nombre de paramètres. Budget volontairement petit : les AP de validation saturent vers 0,99 et l'écart entre graines (≈ 0,002-0,015) est du même ordre que l'écart entre configurations.

**22. Pourquoi 5 graines et pourquoi la graine 0 en déploiement ?**
5 graines pour mesurer la variance due à l'initialisation. La graine 0 a été fixée à l'avance pour le modèle déployé : choisir la meilleure graine serait une forme de sélection sur le hasard. La LR (liblinear) est déterministe, donc une seule exécution.

**23. Votre étude est-elle reproductible ?**
Oui sur la même machine : `uv.lock`, graines fixées, algorithmes déterministes, 4 threads, `manifest.json` (versions, matériel, empreintes, commit). Les tests reproduisent les prédictions enregistrées à 1e-5 près. Un autre matériel ou une autre version de PyTorch peut changer les dernières décimales. oneDNN est désactivé pendant le passage récurrent (bug d'inférence d'un SMS seul sur CPU) ; sorties identiques, vérifié.

---

## C. Représentations

**24. Pourquoi TF-IDF ?**
C'est une représentation lexicale forte et peu coûteuse pour des textes courts où des mots-clés portent beaucoup d'information (« claim », « prize », `<phone>`). Elle donne à la LR et au MLP exactement la même entrée, ce qui isole l'effet de la non-linéarité. Configuration choisie par la recherche : mots 1-2 + caractères 2-5 (`char_wb`), `min_df = 2`, `sublinear_tf` → 36 811 features [15].

**25. Pourquoi des n-grammes de caractères ?**
Ils capturent les fautes et substitutions volontaires (« acc0unt », « paypa1 ») et les sous-mots, ce qui réduit l'effet du vocabulaire fermé. Les variantes orthographiques synthétiques sont correctement classées à 0,96-1,00.

**26. Pourquoi des embeddings pour le RNN et le LSTM ?**
Un réseau récurrent lit une séquence de vecteurs denses ; une représentation one-hot de 2 876 dimensions serait creuse et sans similarité entre mots. L'embedding appris (128 dimensions pour le SimpleRNN, 64 pour le LSTM) est une table de correspondance indice → vecteur, entraînée avec le reste du réseau.

**27. Pourquoi pas Word2Vec, GloVe ou fastText ?**
Pour garder les deux réseaux récurrents comparables et la question centrée sur l'architecture. Des embeddings pré-entraînés (surtout fastText, à sous-mots) seraient une piste sérieuse contre l'OOV externe (17-22 %), mais ils changeraient un second facteur à la fois.

**28. Pourquoi max_len = 64 et min_freq = 2 ?**
Mesuré sur le train : le p99 des longueurs est 63 tokens ; à 64, 0,98 % des messages sont tronqués et aucun smishing (à 48 : 1,96 %). `min_freq = 2` donne 2 874 mots (+ `<pad>`, `<oov>`) ; `min_freq = 1` gonflerait le vocabulaire à 6 195 types, en majorité des hapax qu'on ne peut pas apprendre [11].

**29. Le padding ne biaise-t-il pas les modèles récurrents ?**
Non : `pack_padded_sequence` arrête la récurrence au dernier vrai token, et h_T est l'état à cette position. `test_dimensions.py` vérifie qu'ajouter du padding ne change pas la sortie.

**30. Pourquoi masquer les URL et les nombres ?**
Les numéros, montants et domaines exacts changent d'une campagne à l'autre ; les masquer limite la mémorisation de détails non généralisables. L'ablation en CV groupée sur 5 plis montre des écarts ≤ 0,003 d'AP entre variantes : la règle fixée à l'avance garde le défaut.

---

## D. Modèles et architectures

**31. Pourquoi ces quatre modèles ?**
Ils forment une progression où chaque marche ajoute un ingrédient : linéarité (LR) → non-linéarité (MLP) → ordre des mots (SimpleRNN) → mémoire à portes (LSTM). Les paires LR→MLP (mêmes features) et SimpleRNN→LSTM (mêmes tokens) isolent un facteur. Ce sont aussi les modèles imposés par le cahier des charges.

**32. Pourquoi un MLP plutôt qu'un RNN ?**
Ce n'est pas un choix exclusif : les deux sont comparés. Le MLP teste la non-linéarité sur exactement les features de la LR ; le RNN teste la séquence. Résultat : le MLP est le seul réseau dont l'avantage externe sur la LR est répliqué (6 splits sur 6). Sur ce corpus, l'ordre des mots n'apporte pas de gain mesurable en distribution.

**33. Pourquoi un LSTM plutôt qu'un GRU ?**
Le GRU pose la même question (mémoire à portes) avec moins de portes et sans état de cellule séparé. Le LSTM est la référence historique, et son état de cellule additif illustre le mieux la solution au gradient évanescent. Ajouter un GRU n'aurait pas isolé un nouveau facteur ; c'est une extension possible.

**34. Pourquoi pas un Transformer (BERT) ?**
Hors cahier des charges. Surtout, la limite mise en évidence est la donnée : un BERT fine-tuné apprendrait sur les mêmes 412 smishing de 2011. Il réduirait probablement l'OOV grâce aux sous-mots, mais pas le décalage de forme (numéros → liens). C'est une piste à tester avec des données récentes.

**35. Pourquoi pas un SVM ou un CNN ?**
Un SVM linéaire sur TF-IDF est de la même famille que la LR : redondant. Un CNN 1D détecte des motifs locaux, déjà couverts par les n-grammes de mots et de caractères. Ni l'un ni l'autre n'isole un facteur nouveau.

**36. Pourquoi le MLP a-t-il 18,9 millions de paramètres ?**
Parce que chaque neurone de la première couche est relié aux 36 811 features : 36 811 × 512 + 512 = 18 847 744 paramètres, soit 99,65 % du total. Les couches suivantes n'ajoutent que 65 664 + 129. Total 18 913 537, vérifié par `count_parameters` sur le modèle chargé [20].

**37. Ce coût est-il justifié ?**
En interne, non : la baseline [256, 64], deux fois plus petite, a le même F1 (0,925 contre 0,920), et la LR fait mieux avec 37 k paramètres. En externe, c'est le seul modèle qui bat la LR de façon répliquée (+0,03 à +0,09 d'AP). Pour un déploiement, on pourrait réduire la dimension d'entrée (moins de features, hashing) : non testé.

**38. Comment calculer les paramètres d'un LSTM ?**
4 blocs (i, f, g, o), chacun avec une matrice d'entrée H × d, une matrice récurrente H × H et, en PyTorch, deux biais de taille H : 4 × (H·d + H·H + 2H). Ici H = 128, d = 64 : 4 × (8 192 + 16 384 + 256) = 99 328. Plus l'embedding 2 876 × 64 = 184 064 et la sortie 128 + 1 = 129 : 283 521 [23-26].

**39. Pourquoi votre compte diffère-t-il de la formule Keras ?**
Keras garde un seul vecteur de biais par porte : 4 × (H·d + H·H + H). Pour notre LSTM, cela donnerait 512 paramètres de moins (283 009). PyTorch garde `b_ih` et `b_hh` séparément. J'ai utilisé la convention de l'implémentation réelle et je l'ai vérifiée sur le modèle chargé.

**40. Pourquoi le RNN possède-t-il une mémoire ?**
Parce que hₜ = tanh(W_xh xₜ + W_hh hₜ₋₁ + b) dépend de hₜ₋₁ : l'information des tokens précédents est transportée dans l'état caché. Les mêmes poids sont appliqués à chaque pas. Mais cette mémoire est réécrite à chaque pas par tanh : elle est courte.

**41. Qu'est-ce que le gradient évanescent ?**
En rétropropagation dans le temps, ∂h_T/∂h_k est un produit de T − k jacobiennes diag(1 − hₜ²) · W_hh. Si leur norme est < 1, le produit tend vers zéro exponentiellement : les premiers mots n'influencent plus l'apprentissage. Le LSTM corrige cela avec cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ gₜ : un chemin additif contrôlé par la porte d'oubli. L'explosion, elle, est traitée par le clipping de norme 1,0.

**42. Que signifie Many-to-One ?**
Le réseau lit toute la séquence mais ne produit qu'une sortie : le classifieur ne lit que h_T, l'état au dernier vrai token. C'est adapté à une décision par message.

**43. Votre slide « mémoire en action » est-elle fiable ?**
Les valeurs sont recalculées à la main à partir des poids réels (déroulement explicite des équations) et coïncident avec la sortie du modèle à 10⁻⁷ près. Le « score partiel » applique le classifieur final à hₜ : c'est une sonde de visualisation, pas une prédiction pour laquelle le modèle a été entraîné.

---

## E. Évaluation et statistiques

**44. Pourquoi l'AP plutôt que l'accuracy ?**
Avec 7,9 % de positifs, répondre toujours « légitime » donne 92,1 % d'accuracy (724/786) et un rappel nul. L'AP résume la courbe précision-rappel sur tous les seuils et se concentre sur la classe rare. Son niveau de hasard est la prévalence (0,079 en interne, 0,378 en externe) [29].

**45. Quelle est la différence entre AP, F1 et accuracy ?**
L'accuracy compte toutes les bonnes réponses, dominée par la classe majoritaire. Le F1 est la moyenne harmonique de la précision et du rappel de la classe phishing, à un seuil donné. L'AP est indépendante du seuil : AP = Σ (Rₙ − Rₙ₋₁) Pₙ, l'aire sous la courbe PR. Un modèle peut avoir une bonne AP et un mauvais F1 si son seuil est mal choisi : c'est le cas de la LR au seuil 0,5.

**46. Pourquoi rapporter aussi la ROC-AUC ?**
Par complétude, mais avec prudence : beaucoup de vrais négatifs gardent le taux de faux positifs bas, donc la ROC-AUC reste élevée même quand la précision est faible. En interne, toutes sont ≥ 0,97 ; l'AP discrimine mieux.

**47. Comment interprétez-vous les tests statistiques ?**
McNemar compare les désaccords appariés de deux modèles sur les mêmes messages ; Bonferroni corrige les 6 comparaisons. En interne, aucune paire n'est significative (p brut ≥ 0,146) : les désaccords portent sur 6 à 12 messages. En externe, MLP > LR (174 contre 82, p < 10⁻⁶), LSTM > LR (p = 0,002), MLP > SimpleRNN, LSTM > SimpleRNN. Les IC bootstrap (2 000 tirages stratifiés) confirment le recouvrement en interne [30].

**48. Pas de différence significative : les modèles sont-ils donc équivalents ?**
Non. L'absence de preuve d'une différence n'est pas une preuve d'équivalence. Avec 62 positifs, le test a peu de puissance : les IC du F1 font environ 0,08 de large. Pour conclure à l'équivalence, il faudrait un test d'équivalence (TOST) avec une marge fixée à l'avance et plus de positifs.

**49. Un résultat significatif sur un split suffit-il ?**
Non : c'est pourquoi tout le protocole a été rejoué sur 5 autres splits. MLP > LR en AP externe sur les 6 splits : robuste. LSTM > SimpleRNN externe sur le split principal (p = 0,001), mais SimpleRNN > LSTM sur 3 des 5 autres : non robuste, donc pas de conclusion [36].

**50. Pourquoi les IC externes sont-ils plus étroits que les IC internes ?**
Parce que le test externe a 950 positifs et 2 511 messages contre 62 et 786 : l'estimation est plus précise. Mais précise ne veut pas dire représentative : le biais de composition reste.

**51. Comment interpréter la calibration ?**
En interne, les réseaux sont bien calibrés (Brier 0,008-0,014, ECE ≈ 0,01) ; la LR est sous-confiante (ECE 0,057 : sa tranche de scores la plus haute, score moyen 0,49, contient 77 % de smishing). Hors distribution, le Brier monte à 0,24-0,30 : aucun score ne doit être lu comme une probabilité.

---

## F. Seuils

**52. Pourquoi le seuil 0,187 ?**
C'est le seuil qui maximise le F1 de la classe phishing sur la validation, pour la LR. Ses scores sont tassés vers le bas par la régularisation L2 et la faible prévalence : au seuil 0,5, son F1 de test tombe à 0,819 (rappel 0,694), contre 0,951 au seuil de validation. Le seuil vient de la validation, jamais du test.

**53. Pourquoi le LSTM a-t-il un seuil de 0,918 ?**
Il a retenu `pos_weight` équilibré (≈ 11,7) : chaque positif pèse 11,7 fois plus dans la perte, ce qui pousse ses scores vers le haut. Le seuil de validation compense. Conséquence externe : le « Colis bloqué » (0,566) passe sous le seuil.

**54. Passer de 0,5 à 0,187 sur l'externe : c'est une amélioration ?**
C'est un compromis. Rappel SmishTank 5,1 % → 70,5 % (+622 smishing détectés), précision 24,6 % → 57,2 %, mais fausses alertes ExAIS 9,4 % → 32,2 % (+355) : un SMS légitime sur trois est signalé [34-35]. Et ce seuil n'a pas été choisi sur l'externe : il transfère simplement mieux que 0,5 pour la LR, pas pour tous les modèles.

**55. Pourquoi ne pas choisir le seuil sur le test externe ?**
Ce serait une fuite : on optimiserait sur les données qui servent à mesurer la généralisation. En production, on recalibrerait sur un échantillon récent annoté, distinct de l'évaluation.

---

## G. Généralisation et domain shift

**56. Pourquoi le test externe est-il moins performant ?**
Décalage de domaine sur cinq axes : temporel (2011 → 2022-23), géographique (UK/Singapour → USA/Nigeria), lexical (OOV 8,5 % → 17,2 % et 22,1 %), forme du smishing (téléphone 73,8 % → 9,2 %, URL 21,4 % → 84,5 %), et provenance des classes (le ham ExAIS contient 15,5 % de numéros contre 0,1 % dans le corpus). L'AP perd 35 à 49 points [32-33].

**57. Qu'est-ce que le domain shift ?**
Un changement de distribution entre les données d'entraînement et d'usage. Ici, P(x) change (vocabulaire, URL, longueur : covariate shift), et la relation indice → classe change aussi (un numéro n'est plus un signe d'arnaque dans le ham nigérian). Un modèle qui a appris des raccourcis valables en 2011 les applique à tort.

**58. Ces explications ne sont-elles pas construites après coup ?**
Non : les taux d'URL, de téléphones et d'OOV ont été mesurés dans l'EDA (`eda_summary.json`), avant d'entraîner les modèles. Ils prédisaient les deux formes d'échec observées : smishing manqués (liens inconnus) et fausses alertes (numéros dans le ham).

**59. Pourquoi la LR, meilleure en interne, est-elle la pire en externe ?**
Elle s'appuie sur des indices lexicaux précis (`<phone>` a le plus gros poids, 2,03) qui ne se transfèrent pas, et ses scores sont mal calibrés. Le MLP, sur les mêmes features, combine les indices de façon non linéaire et classe mieux les nouveaux messages. Une sélection fondée sur le seul test interne aurait choisi le modèle qui généralise le moins bien.

**60. Où les modèles échouent-ils le plus ?**
Sur les arnaques conversationnelles (« wrong number », romance) : 6 % de rappel pour la LR, 35 % au mieux (SimpleRNN). Elles n'existent pas dans le corpus d'entraînement. À l'inverse, Account Alert est détecté à 92 % par la LR et le MLP [33].

**61. Comparer des AP entre deux jeux de prévalences différentes, est-ce valide ?**
Avec prudence : l'AP du hasard vaut la prévalence (0,079 contre 0,378). C'est pourquoi je donne aussi l'écart au-dessus du hasard (la LR passe de 0,98 à 0,19 de l'écart maximal) et les métriques séparées : rappel SmishTank et fausses alertes ExAIS.

---

## H. Application réelle

**62. Le modèle est-il réellement applicable en production ?**
Pas en l'état. AP externe ≤ 0,61, un tiers de fausses alertes pour la LR, et un seuil qui ne transfère pas. Il faudrait : des données récentes et locales (langues, opérateurs), un recalibrage du seuil sur un échantillon récent, une surveillance de la dérive, un réentraînement régulier et un humain dans la boucle. L'application actuelle est une aide à la décision pédagogique : elle ne bloque rien.

**63. Que montre la démonstration Streamlit ?**
Les quatre modèles déployés et leurs seuils de validation sur des exemples synthétiques : l'arnaque de style corpus est détectée par tous ; le colis bloqué moderne est manqué par le LSTM (0,566 < 0,918) ; une alerte bancaire légitime déclenche trois fausses alertes ; et passer au seuil 0,5 change la décision de la LR et du LSTM [37].

**64. Quel modèle recommandez-vous ?**
Il dépend du scénario. Déploiement léger et explicable : LR avec seuil de validation. Smishing récent : MLP en second avis. Limiter les fausses alertes : LSTM, avec prudence (instable selon la graine). Peu de données : LR. Arnaques conversationnelles : aucun, il faut des données [38].

**65. Un attaquant peut-il contourner le système ?**
Oui. Un attaquant qui connaît les mots déclencheurs (claim, prize, £) peut les éviter, et les arnaques sans lien ni numéro passent déjà largement. Aucune robustesse adversariale n'a été testée au-delà de 40 cas écrits à la main.

**66. Quelle serait la prochaine étape la plus utile ?**
Collecter des données récentes, variées et étiquetées avec la même définition (dont des arnaques conversationnelles et du ham « formel » : banques, livraisons), puis réévaluer. Ensuite seulement : embeddings à sous-mots ou transformer fine-tuné.

---

## I. Questions pièges

**67. Votre conclusion n'est-elle pas simplement « le Deep Learning ne marche pas » ?**
Non. La conclusion est conditionnelle : en distribution, la complexité n'apporte rien de mesurable sur ce corpus presque séparable par mots-clés ; hors distribution, le MLP apporte un gain modeste mais répliqué. Les réseaux deviennent utiles avec plus de données, un seuil de validation et une évaluation hors distribution.

**68. Si c'était à refaire, que changeriez-vous ?**
Un test d'équivalence planifié à l'avance, un test externe dont positifs et négatifs viennent de la même source et de la même période, et une analyse de la dérive dans le temps si des données datées existent.

**69. Avez-vous trouvé des incohérences dans vos propres documents ?**
Oui, une : `DATASET_CARD.md` indique une empreinte obsolète pour `external_test.csv` (`eacc42cd…`) ; le fichier actuel, `external_build_log.json` et `manifest.json` donnent `559afd0d…`. Les journaux bruts font foi. Les 1 190 doublons externes de la carte correspondent à 1 089 doublons ExAIS + 101 SmishTank.

**70. Le MLP « gagne » en externe. Pourquoi ne pas le déployer seul ?**
Parce que son gain (+0,03 à +0,09 d'AP) est petit devant la perte due au domaine (−0,38), qu'il coûte 18,9 M paramètres et 72,8 Mo, et qu'il reste peu explicable. En second avis à côté de la LR, il apporte une information complémentaire sans remplacer l'explication native de la LR.
