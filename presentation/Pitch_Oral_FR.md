# Pitch oral — Phish or Legit (15 minutes)

Version à 30 diapositives (les étapes d'animation ne comptent pas). Textes repris des notes du présentateur que tu as modifiées dans `Phish_or_Legit_Final.pptx` ; seuls les temps sont ajoutés ici.
Durée cible : **15:00**.

**Message central** : des performances internes élevées ne garantissent pas une bonne généralisation sur des données externes. Le modèle le plus complexe n'est pas nécessairement le plus adapté.

## Minutage

| # | Diapositive(s) | Titre | Temps | Cumul |
|---|---|---|---|---|
| 1 | 1 | Phish or Legit — Détection du smishing par NLP | 25 s | 0:25 |
| 2 | 2 | Une seule histoire scientifique en 10 démarches | 25 s | 0:50 |
| 3 | 3 | Smishing, spam ou légitime : de quoi parle-t-on ? | 35 s | 1:25 |
| 4 | 4 | Une classification binaire déséquilibrée, trois hypothèses | 35 s | 2:00 |
| 5 | 5 | Quatre sources, quatre rôles, et le spam mis à part | 35 s | 2:35 |
| 6 | 6–8 | Construction du dataset, étape par étape | 35 s | 3:10 |
| 7 | 9 | La structure canonique d'une observation | 20 s | 3:30 |
| 8 | 10 | 5 238 messages, 412 positifs : est-ce suffisant ? | 25 s | 3:55 |
| 9 | 11 | Un corpus déséquilibré, ancien, aux messages courts | 35 s | 4:30 |
| 10 | 12 | Le smishing a changé de forme : du numéro surtaxé au lien | 30 s | 5:00 |
| 11 | 13–14 | Le parcours d'un message dans le pipeline | 30 s | 5:30 |
| 12 | 15 | Du texte à un vecteur TF-IDF de 36 811 dimensions | 30 s | 6:00 |
| 13 | 16–17 | Des tokens aux indices, puis aux embeddings | 30 s | 6:30 |
| 14 | 18 | Une progression : un seul ingrédient ajouté à chaque marche | 30 s | 7:00 |
| 15 | 19 | Logistic Regression : une somme pondérée et une sigmoïde | 25 s | 7:25 |
| 16 | 20 | MLP : deux couches cachées, 18,9 millions de paramètres | 25 s | 7:50 |
| 17 | 21–22 | SimpleRNN : une mémoire qui se transmet de mot en mot | 30 s | 8:20 |
| 18 | 23–26 | LSTM : une cellule à mémoire contrôlée | 40 s | 9:00 |
| 19 | 27 | La mémoire en action : le score évolue token par token | 30 s | 9:30 |
| 20 | 28 | Un protocole commun, sans fuite, pour les quatre modèles | 35 s | 10:05 |
| 21 | 29 | Avec 7,9 % de positifs, l'accuracy est trompeuse | 30 s | 10:35 |
| 22 | 30 | Sur le test interne, les quatre modèles sont excellents | 35 s | 11:10 |
| 23 | 31 | Et sur des SMS jamais vus, venus d'ailleurs ? | 20 s | 11:30 |
| 24 | 32 | Tous les modèles s'effondrent : de 35 à 49 points d'AP perdus | 35 s | 12:05 |
| 25 | 33 | Pourquoi ? Un décalage de domaine sur cinq axes | 35 s | 12:40 |
| 26 | 34–35 | Effet du seuil : la LR au seuil 0,5 sur le test externe | 30 s | 13:10 |
| 27 | 36 | Ce qui est robuste, et à quel coût | 30 s | 13:40 |
| 28 | 37 | Démonstration : l'application Streamlit | 35 s | 14:15 |
| 29 | 38 | Limites et recommandations : pas de vainqueur universel | 40 s | 14:55 |
| 30 | 39 | Merci. | 5 s | 15:00 |

Conseils : les diapositives à étapes (construction du dataset, pipeline, embeddings, SimpleRNN, LSTM, seuil) s'enchaînent par simples clics ; ne pas commenter chaque étape plus longtemps qu'indiqué. Si le temps manque, raccourcir les sections 6 et 8 (diapos 18 et 28), jamais la séquence 10 (A → B → C → D).

## Introduction

### 1. Phish or Legit — Détection du smishing par NLP (diapositive 1)

**Temps recommandé :** 25 s

**Ce que je dis :**

> Bonjour. Je présente Phish or Legit, une étude sur la détection du smishing, c'est-à-dire le phishing par SMS. J'ai comparé quatre modèles de complexité croissante : une régression logistique, un MLP, un SimpleRNN et un LSTM. La question n'est pas seulement « lequel est le meilleur », mais « est-ce que la complexité aide vraiment, en particulier sur des messages qu'aucun modèle n'a jamais vus ».

**Chiffres à retenir :** 4 modèles, 1 protocole commun, 1 test externe.

**Arguments scientifiques :** Le titre annonce les deux axes : performance (interne) et généralisation (externe).

**Transition :** Voici comment la présentation est organisée.

**Objections possibles du professeur :** —

### 2. Une seule histoire scientifique en 10 démarches (diapositive 2)

**Temps recommandé :** 25 s

**Ce que je dis :**

> La présentation suit dix démarches, du problème jusqu'à l'application réelle. Je ne vais pas faire quatre exposés séparés sur quatre modèles : c'est une seule histoire. Les données d'abord, puis les représentations, les architectures, un protocole équitable, des résultats internes très bons… et enfin le moment clé, la section 10, où l'on teste les modèles sur des données venues d'ailleurs.

**Chiffres à retenir :** 10 démarches ; la 10ᵉ (orange) est le point culminant.

**Arguments scientifiques :** Annoncer la question de recherche dès le départ permet au jury de juger chaque choix à l'aune de cette question.

**Transition :** Commençons par définir précisément ce qu'on cherche à détecter.

**Objections possibles du professeur :** « Pourquoi dix démarches ? » — C'est la structure demandée ; elle suit les phases réellement exécutées (audit, données, EDA, protocole, modèles, évaluation, conclusion).

## 1 · Problématique

### 3. Smishing, spam ou légitime : de quoi parle-t-on ? (diapositive 3)

**Temps recommandé :** 35 s

**Ce que je dis :**

> Le phishing est une fraude par tromperie. Quand il passe par SMS, on parle de smishing : c'est notre classe positive. Il ne faut pas le confondre avec le spam, qui veut vendre quelque chose mais ne vole rien, ni avec les SMS légitimes, qu'on appelle ham. En usage réel, le système lit un SMS, produit un score entre 0 et 1, le compare à un seuil, et affiche une alerte. Il ne bloque rien : c'est l'humain qui décide.

**Chiffres à retenir :** y = 1 smishing ; y = 0 legit ; spam exclu.

**Arguments scientifiques :** Une définition opérationnelle est nécessaire : elle fixe ce que les labels mesurent. Le scénario d'aide à la décision justifie qu'on s'intéresse aux fausses alertes autant qu'au rappel.

**Transition :** Formalisons maintenant le problème et nos hypothèses.

**Objections possibles du professeur :** « Le spam n'est-il pas aussi dangereux ? » — Il peut être agaçant ou trompeur, mais il ne cherche pas à voler des identifiants ou de l'argent par usurpation. Mélanger les deux brouille la mesure (c'était l'erreur de la v1).

### 4. Une classification binaire déséquilibrée, trois hypothèses (diapositive 4)

**Temps recommandé :** 35 s

**Ce que je dis :**

> Formellement, c'est une classification binaire : un modèle produit un logit z, la sigmoïde le transforme en score, et un seuil τ choisi sur la validation donne la décision. La difficulté, c'est le déséquilibre : 7,9 % de positifs. J'ai trois hypothèses : la non-linéarité aide-t-elle ? la séquence et la mémoire aident-elles ? et surtout, un bon score interne se transfère-t-il à des données externes ? Je ne suppose pas que le Deep Learning gagne : chaque hypothèse peut être réfutée.

**Chiffres à retenir :** P(y = 1) = 7,9 % ; ratio 11,7 : 1.

**Arguments scientifiques :** Les comparaisons par paires isolent un facteur : LR → MLP change seulement la non-linéarité (mêmes features TF-IDF) ; SimpleRNN → LSTM change seulement la mémoire (mêmes tokens, même vocabulaire).

**Transition :** Pour tester ces hypothèses, il faut d'abord des données propres. Voyons d'où elles viennent.

**Objections possibles du professeur :** « Pourquoi la sigmoïde et pas un softmax ? » — Avec une seule classe positive, la sigmoïde sur un logit est équivalente à un softmax à deux classes et a moins de paramètres.

## 2 · Données

### 5. Quatre sources, quatre rôles, et le spam mis à part (diapositive 5)

**Temps recommandé :** 35 s

**Ce que je dis :**

> J'utilise quatre sources, chacune avec un rôle précis. Le corpus Mendeley, sert à l'entraînement, à la validation et au test interne. SmishTank fournit des smishing récents signalés aux États-Unis, et ExAIS des SMS légitimes reçus au Nigeria : ensemble, ils forment le test externe. Enfin, des cas synthétiques servent uniquement de tests de robustesse qualitatifs. Les données réelles et synthétiques ne sont jamais mélangées pour décider.Le nom du dataset : SMS Phishing Dataset for Machine Learning and Pattern Recognition Le spam veut vendre ; le smishing veut voler. La première version du lab avait renommé 300 spams en « phish » : la classe positive mélangeait deux phénomènes. Dans la v2, la tâche est strictement ham contre smishing. Les spams restent dans les fichiers et servent de sonde. Et la sonde est parlante : selon le modèle, 57 à 73 % des spams du corpus sont signalés comme phishing. Les modèles confondent déjà en partie les deux ; les fusionner aurait caché ce problème.

**Chiffres à retenir :** Mendeley 5 971 → 5 668 ; SmishTank 1 062 → 950 ; ExAIS 1 561 ham + 1 251 spam ; synthétique 40 + 1 548. ; 430 spams exclus ; 37 textes en conflit spam/smishing ; 57-73 % des spams du corpus signalés ; 24-39 % des spams ExAIS.

**Arguments scientifiques :** Provenance traçable par SHA-256. Les jeux sans licence explicite ne sont pas redistribués : ils se reconstruisent par script, et les rapports ne contiennent aucun texte externe (vérifié par un test automatique). Exclure plutôt que fusionner garde une définition de construit propre, et la sonde permet quand même de mesurer la confusion.

**Transition :** Voyons maintenant comment le dataset a été construit, étape par étape.

**Objections possibles du professeur :** « Pourquoi un miroir et pas le site officiel ? » — Le téléchargement Mendeley passe par un challenge Cloudflare qu'on ne doit pas contourner ; le miroir SMISH_DT a exactement les effectifs officiels (4 844 / 489 / 638) et l'empreinte est documentée.
« Pourquoi ne pas faire une tâche à 3 classes ? » — La question porte sur le phishing ; une tâche à 3 classes est une extension possible, mais la frontière spam/smishing est floue dans les labels (37 conflits, 13 groupes mixtes).

### 6. Construction du dataset, étape par étape (diapositives 6 à 8)

**Temps recommandé :** 35 s

**Ce que je dis :**

> on part de 5 971 lignes brutes. Le nettoyage fusionne les labels écrits avec une casse différente, répare 1 374 textes et masque les données personnelles. 37 textes étaient étiquetés à la fois spam et smishing ; on retire tout le groupe. Puis on retire 229 doublons exacts, dont 189 smishing, et on regroupe les quasi-doublons. On obtient le corpus canonique de 5 668 SMS. on exclut le spam pour la tâche binaire : 5 238 messages, dont 412 smishing. Enfin, un split 70/15/15 stratifié et groupé donne 3 667, 785 et 786 messages.

**Chiffres à retenir :** 5 971 − 74 − 229 = 5 668 ; − 430 spam = 5 238 ; 3 667 + 785 + 786 = 5 238 ; 141 groupes de quasi-doublons (334 SMS).

**Arguments scientifiques :** Le regroupement des quasi-doublons (cosinus ≥ 0,9 sur des n-grammes de caractères) empêche qu'un même gabarit soit à la fois en train et en test : c'est une source de fuite classique dans les corpus de spam.

**Transition :** Chaque message suit ensuite une structure commune.

**Objections possibles du professeur :** « Pourquoi retirer autant de smishing en doublon ? » — 189 des 638 smishing bruts étaient des copies exactes ; les garder aurait gonflé artificiellement les scores et créé des fuites entre partitions.

### 7. La structure canonique d'une observation (diapositive 9)

**Temps recommandé :** 20 s

**Ce que je dis :**

> Toutes les sources sont converties dans un même schéma de 16 colonnes : identité et traçabilité, cible, contexte et descripteurs. Le label vaut 0 ou 1, et il est vide pour le spam. Le label d'origine est conservé, et chaque message a un identifiant de groupe et de partition.

**Chiffres à retenir :** 16 colonnes ; label vide = spam.

**Arguments scientifiques :** Un schéma canonique rend l'évaluation externe possible avec exactement les mêmes fonctions, et garde la provenance de chaque ligne.

**Transition :** Avant d'explorer les données, une question naturelle : 5 238 messages, est-ce assez ?

**Objections possibles du professeur :** « Les noms propres sont-ils anonymisés ? » — Non, pas de NER fiable sur ce type de texte ; c'est noté dans les limites. Les numéros, e-mails et secrets le sont.

### 8. 5 238 messages, 412 positifs : est-ce suffisant ? (diapositive 10)

**Temps recommandé :** 25 s

**Ce que je dis :**

> Pour savoir si la quantité suffit, on regarde les courbes d'apprentissage. La régression logistique sature dès 25 % du train, soit environ 70 smishing. Les réseaux, eux, progressent jusqu'à 100 %. Donc pour la LR, plus de données identiques n'aideraient pas ; pour les réseaux, si. Le split 70/15/15 garde 62 positifs en validation et en test, assez pour l'early stopping et le choix du seuil. Et on ne rééquilibre pas artificiellement : on garde la prévalence réelle.

**Chiffres à retenir :** LR AP val 0,973 (10 %) → 0,990 (25 %) ; SimpleRNN 0,880 → 0,982 ; LSTM 0,878 → 0,984 ; MLP 0,954 → 0,997.

**Arguments scientifiques :** 5 238 n'est pas un nombre choisi : c'est tout ce qui reste après nettoyage. Les courbes montrent que la diversité, plus que le volume, sera le facteur limitant.

**Transition :** Explorons maintenant ces données plus en détail.

**Objections possibles du professeur :** « Pourquoi pas SMOTE ou un sous-échantillonnage ? » — Cela changerait la prévalence et la calibration ; SMOTE sur du texte crée des points peu réalistes. On traite le déséquilibre avec l'AP, le seuil de validation et pos_weight (testé comme hyperparamètre).

## 3 · Analyse exploratoire

### 9. Un corpus déséquilibré, ancien, aux messages courts (diapositive 11)

**Temps recommandé :** 35 s

**Ce que je dis :**

> Le premier constat de l'EDA, c'est le déséquilibre : 11,7 messages légitimes pour un smishing. Le second, c'est la provenance : plus de la moitié des smishing et 91 % des messages légitimes viennent de la collection UCI de 2011, avec un style très marqué d'étudiants de Singapour. Le modèle apprend donc surtout un smishing britannique, ancien, à numéro surtaxé. Les smishing sont plus longs : médiane de 29 tokens contre 13. À gauche, la part de messages tronqués selon max_len : à 64, moins de 1 % des messages sont coupés, et aucun smishing. À droite, le taux de mots inconnus. Avec min_freq = 2, le vocabulaire fait 2 876 entrées. Le taux d'OOV double sur SmishTank et dépasse 22 % sur ExAIS : le décalage de domaine est visible avant même d'entraîner un modèle.

**Chiffres à retenir :** 11,7 : 1 ; 219 / 412 smishing UCI ; 4 375 / 4 826 ham UCI. ; max_len 64 → 0,98 % tronqués ; min_freq 2 → 2 876 entrées ; OOV 8,5 % / 17,2 % / 22,1 %.

**Arguments scientifiques :** Un biais de source peut être appris à la place du concept : c'est ce qu'il faudra vérifier sur des données externes. Les deux hyperparamètres de la branche séquentielle sont justifiés par des percentiles mesurés sur le train seul.

**Transition :** Un autre décalage, encore plus net, concerne les URL et les numéros.

**Objections possibles du professeur :** « Le déséquilibre explique-t-il les résultats ? » — Il explique le choix des métriques et des seuils ; il n'explique pas la chute externe, qui vient du décalage de domaine.
« Pourquoi pas min_freq = 1 ? » — Le vocabulaire passerait à 6 195 types, majoritairement des hapax impossibles à apprendre ; le gain d'OOV externe (17,2 % → 12,7 %) ne compense pas le bruit.

### 10. Le smishing a changé de forme : du numéro surtaxé au lien (diapositive 12)

**Temps recommandé :** 30 s

**Ce que je dis :**

> C'est le graphique le plus important de l'EDA. Dans le corpus, les smishing contiennent un numéro de téléphone dans 74 % des cas, et une URL dans 21 %. Dans SmishTank, c'est l'inverse : 85 % d'URL et 9 % de numéros. Le smishing est passé du numéro surtaxé au lien court. Et côté légitime, les SMS nigérians contiennent 15 % de numéros, contre 0,1 % dans le ham du corpus : un modèle qui a appris « numéro = arnaque » va produire des fausses alertes.

**Chiffres à retenir :** Téléphone : 73,8 % → 9,2 % ; URL : 21,4 % → 84,5 % ; ham avec numéro 0,1 % → 15,5 %.

**Arguments scientifiques :** Ce décalage est mesuré avant tout modèle ; il prédit déjà la chute externe et ses deux formes : smishing manqués et fausses alertes.

**Transition :** Certains indices sont de purs artefacts : le prétraitement les supprime. Voyons le parcours d'un message.

**Objections possibles du professeur :** « Pourquoi ne pas retirer les numéros alors ? » — Ils sont masqués en <phone> ; leur présence reste une information réelle. Les retirer aurait été une modification arbitraire du signal ; on préfère mesurer l'effet (rappel sans numéro : 0,59-0,79).

## 4 · Prétraitement

### 11. Le parcours d'un message dans le pipeline (diapositives 13 à 14)

**Temps recommandé :** 30 s

**Ce que je dis :**

> Voici le parcours réel d'un message, avec un exemple synthétique. Le texte brut contient une tabulation d'OCR et une entité HTML : clean_text les répare. Puis mask_pii masque le numéro et le code PIN. Clic. normalize passe en minuscules et remplace l'URL et les nombres par des jetons spéciaux. Enfin, la tokenisation produit 26 tokens. On garde volontairement les points d'exclamation, le symbole livre et « acc0unt » : ce sont des indices. Pas de suppression des stop words, pour garder les négations. Certains indices sont de purs artefacts : une tabulation laissée par l'OCR dans 20 % des smishing, ou une entité HTML présente seulement dans le ham. Je les ai supprimés, sinon le modèle aurait appris la source et non le contenu. D'autres corrélations sont réelles, comme le symbole livre sterling : je les garde, mais je mesure leur effet. Les tokens les plus distinctifs montrent que le corpus est presque séparable par quelques mots-clés.

**Chiffres à retenir :** 26 tokens ; masques <phone>, <secret>, <url>, <num> ; ces sorties sont celles du code réel du projet.

**Arguments scientifiques :** Le prétraitement est sans état (rien n'est appris), donc l'appliquer à tout le corpus ne crée pas de fuite. Le choix de normalisation a été validé par une ablation en validation croisée groupée (annexe).

**Transition :** Ce texte normalisé est ensuite représenté de deux façons.

**Objections possibles du professeur :** « Pourquoi masquer les nombres ? » — Les numéros et montants exacts changent d'une campagne à l'autre ; les masquer réduit la mémorisation de détails non généralisables. L'ablation montre des écarts ≤ 0,003 d'AP, de l'ordre du bruit.

## 5 · Représentation

### 12. Du texte à un vecteur TF-IDF de 36 811 dimensions (diapositive 15)

**Temps recommandé :** 30 s

**Ce que je dis :**

> Première branche, pour la LR et le MLP : TF-IDF. On concatène des n-grammes de mots, 1 et 2, et des n-grammes de caractères de 2 à 5. On obtient un vecteur de 36 811 dimensions, très creux : environ 310 valeurs non nulles par SMS. Le poids d'un terme combine sa fréquence dans le message, atténuée par un logarithme, et sa rareté dans le corpus. Les n-grammes de caractères permettent de reconnaître « acc0unt » ou « paypa1 ».

**Chiffres à retenir :** 10 657 features mots + 26 154 caractères = 36 811 ; min_df = 2 ; 310 non nuls pour l'exemple (0,84 %).

**Arguments scientifiques :** Le vectoriseur est ajusté sur le train seul (vocabulaire et idf), puis appliqué tel quel à la validation, au test et à l'externe.

**Transition :** Deuxième branche, pour les modèles séquentiels : des indices et des embeddings.

**Objections possibles du professeur :** « Pourquoi pas Word2Vec ou GloVe ? » — La question porte sur l'architecture ; des embeddings appris de bout en bout gardent les deux réseaux récurrents comparables entre eux. Des embeddings pré-entraînés sont une piste, surtout pour l'OOV.

### 13. Des tokens aux indices, puis aux embeddings (diapositives 16 à 17)

**Temps recommandé :** 30 s

**Ce que je dis :**

> Pour le SimpleRNN et le LSTM, chaque token devient un indice du vocabulaire. Regardez le smishing moderne « Colis bloqué » : « usps », « package » et « incomplete » sont inconnus, ils deviennent tous l'indice 1, <oov>. Le modèle ne voit pas le mot « package ». Clic. La séquence est complétée à 64 par des zéros, ignorés grâce à pack_padded_sequence. Chaque indice sélectionne une ligne de la matrice d'embedding, apprise pendant l'entraînement : on obtient une matrice 64 × d.

**Chiffres à retenir :** Vocabulaire 2 876 ; <pad> = 0 ; <oov> = 1 ; d = 128 (SimpleRNN), 64 (LSTM) ; 3 OOV sur 18 tokens.

**Arguments scientifiques :** TF-IDF voit des n-grammes sans ordre global ; la branche séquentielle voit l'ordre complet mais avec un vocabulaire fermé. C'est une autre source de différence que l'architecture.

**Transition :** Pourquoi précisément ces quatre modèles ?

**Objections possibles du professeur :** « Le padding ne fausse-t-il pas h_T ? » — Non : pack_padded_sequence arrête la récurrence au dernier vrai token ; un test vérifie qu'ajouter du padding ne change pas la sortie.

## 6 · Choix des modèles

### 14. Une progression : un seul ingrédient ajouté à chaque marche (diapositive 18)

**Temps recommandé :** 30 s

**Ce que je dis :**

> Les quatre modèles forment une progression : chaque marche ajoute un seul ingrédient. La LR est la référence linéaire. Le MLP ajoute la non-linéarité sur exactement les mêmes features. Le SimpleRNN ajoute l'ordre des mots. Le LSTM ajoute la mémoire à portes, sur exactement les mêmes tokens. Mais attention : passer de TF-IDF aux embeddings change aussi la représentation. Une différence entre la LR et le LSTM n'est donc pas due seulement à l'architecture. Ce tableau résume avantages, limites, coût et besoin en données. Et voici pourquoi d'autres modèles ne sont pas dans la comparaison principale. Le GRU pose la même question que le LSTM. Un CNN 1D détecte des n-grammes locaux, déjà couverts par TF-IDF. Un SVM linéaire est de la même famille que la LR. Et un Transformer sort du cahier des charges ; surtout, nos résultats montrent que la limite est la donnée, qu'un modèle plus gros ne corrige pas sans données récentes.

**Chiffres à retenir :** Paires contrôlées : LR→MLP, SimpleRNN→LSTM. ; Coûts : 36 812 / 18,9 M / 381 k / 284 k paramètres.

**Arguments scientifiques :** Design expérimental par paires : on isole un facteur à la fois, ce qui rend les conclusions attribuables. Chaque exclusion est justifiée par la question de recherche (isoler un facteur), pas par la difficulté.

**Transition :** Entrons maintenant dans les architectures, à commencer par la régression logistique.

**Objections possibles du professeur :** « Votre comparaison LR vs LSTM est-elle juste ? » — Elle compare deux pipelines complets (représentation + modèle). Je ne l'interprète pas comme un effet pur de l'architecture ; seules les paires contrôlées le permettent.
« BERT ferait sûrement mieux ? » — Probablement en vocabulaire (sous-mots, pré-entraînement), mais il apprendrait sur les mêmes 412 smishing anciens. Le décalage de domaine resterait ; c'est une piste à tester avec des données récentes.

## 7 · Architectures

### 15. Logistic Regression : une somme pondérée et une sigmoïde (diapositive 19)

**Temps recommandé :** 25 s

**Ce que je dis :**

> La régression logistique fait une somme pondérée des features, ajoute un biais, et passe le résultat dans une sigmoïde. Voici les vraies valeurs pour l'exemple « Arnaque au lot » : le jeton <phone> a un poids de 2,03, « claim » 0,75… La somme donne z = 2,15, soit un score de 0,895 : phishing. Il y a 36 812 paramètres. La frontière de décision est un hyperplan ; avec le seuil 0,187, cela correspond à z = −1,47. Le « Colis bloqué » passe de justesse : 0,207 pour un seuil de 0,187.

**Chiffres à retenir :** 36 812 paramètres ; b = −3,18 ; z = 2,148 → 0,895 ; seuil 0,187 ↔ z = −1,468.

**Arguments scientifiques :** Explicabilité native : la contribution de chaque feature au logit vaut xⱼ·wⱼ ; l'application l'affiche.

**Transition :** Le MLP garde les mêmes entrées mais ajoute des couches cachées.

**Objections possibles du professeur :** « Pourquoi C = 0,3 ? » — Choisi par la grille de 42 configurations sur l'AP de validation, départagée par la log-loss. « Pourquoi pas de class_weight ? » — Testé dans la grille ; non retenu car le seuil de validation compense.

### 16. MLP : deux couches cachées, 18,9 millions de paramètres (diapositive 20)

**Temps recommandé :** 25 s

**Ce que je dis :**

> Le MLP prend le même vecteur de 36 811 dimensions, passe par une couche de 512 neurones ReLU, puis 128, avec du dropout, et une sortie sigmoïde. Pourquoi 18,9 millions de paramètres ? Parce que chaque neurone de la première couche est relié aux 36 811 entrées : 36 811 × 512, plus les biais. C'est 99,7 % des poids. Sur l'exemple, seuls 69 neurones sur 512 s'activent, et le score est quasiment 1.

**Chiffres à retenir :** 18 847 744 + 65 664 + 129 = 18 913 537 (vérifié en PyTorch) ; 72,8 Mo ; 26,6 s ; 99,65 % dans la 1ʳᵉ couche.

**Arguments scientifiques :** Coût élevé pour 288 positifs d'entraînement : risque de sur-apprentissage maîtrisé par dropout et early stopping (époque retenue moyenne 4,2). La baseline [256, 64], deux fois plus petite, donne un F1 interne équivalent (0,925).

**Transition :** Passons aux modèles qui lisent l'ordre des mots.

**Objections possibles du professeur :** « 18,9 M paramètres, n'est-ce pas absurde ? » — C'est le prix d'une entrée TF-IDF de 36 811 dimensions. On pourrait réduire (moins de features, hashing, couche plus étroite) ; la recherche a montré qu'une architecture plus petite fait aussi bien en interne. Le gain du MLP est hors distribution.

### 17. SimpleRNN : une mémoire qui se transmet de mot en mot (diapositives 21 à 22)

**Temps recommandé :** 30 s

**Ce que je dis :**

> Le SimpleRNN lit les tokens un par un. À chaque pas, il combine l'embedding du mot avec l'état caché précédent, puis applique tanh : c'est ça, sa mémoire. Point clé : les mêmes matrices de poids sont réutilisées à chaque pas. Clic. Déroulé dans le temps, la même cellule est appliquée 23 fois. Seul le dernier état caché, h_T, est lu par le classifieur : c'est une architecture Many-to-One. Le problème, c'est le gradient évanescent : le gradient vers les premiers mots est un produit de jacobiennes qui peut tendre vers zéro.

**Chiffres à retenir :** 368 128 + 12 416 + 65 = 380 609 ; h = 64 ; emb = 128 ; scores partiels réels 0,889 → 0,985.

**Arguments scientifiques :** Le partage des poids rend le nombre de paramètres indépendant de la longueur ; le clipping de norme 1,0 protège de l'explosion du gradient.

**Transition :** Le LSTM a été conçu pour corriger ce problème de mémoire.

**Objections possibles du professeur :** « Pourquoi le RNN a-t-il une mémoire ? » — Parce que hₜ dépend de hₜ₋₁ : l'information des tokens précédents est transportée dans cet état. Mais elle est réécrite à chaque pas par tanh, d'où une mémoire courte.

### 18. LSTM : une cellule à mémoire contrôlée (diapositives 23 à 26)

**Temps recommandé :** 40 s

**Ce que je dis :**

> Voici la cellule LSTM. En haut, une ligne : l'état de cellule c, la mémoire longue. En bas, l'entrée xₜ et l'état caché précédent alimentent trois portes et un candidat. Clic : la porte d'oubli fₜ décide quelle part de la mémoire garder. Clic : la porte d'entrée iₜ et le candidat gₜ décident ce qu'on écrit ; la mise à jour est cₜ = fₜ·cₜ₋₁ + iₜ·gₜ. C'est une addition : le gradient circule mieux. Clic : la porte de sortie oₜ décide ce qu'on lit, et hₜ = oₜ·tanh(cₜ).

**Chiffres à retenir :** 4 × (128×64 + 128×128 + 256) = 99 328 ; + 184 064 + 129 = 283 521 ; Keras : 512 de moins.

**Arguments scientifiques :** PyTorch garde deux biais par porte (b_i· et b_h·) : formule 4 × (H·d + H·H + 2H). Appliquer la formule Keras (un biais) donnerait 283 009 : faux pour notre implémentation. Le compte est vérifié par count_parameters et par test.

**Transition :** Voyons cette mémoire fonctionner sur de vrais messages.

**Objections possibles du professeur :** « Pourquoi pas un GRU ? » — Le GRU fusionne oubli et entrée et n'a pas d'état de cellule séparé ; il pose la même question que le LSTM avec moins de paramètres. Il est exclu pour garder une seule comparaison « mémoire à portes ».

### 19. La mémoire en action : le score évolue token par token (diapositive 27)

**Temps recommandé :** 30 s

**Ce que je dis :**

> Ici, on lit le score que le classifieur donnerait si on s'arrêtait après chaque token. Pour le « Colis bloqué », les deux réseaux restent proches de 0 pendant 17 tokens… puis tout bascule au dernier jeton, <url>. Le SimpleRNN déclenche l'alerte ; le LSTM monte à 0,57, sous son seuil de 0,918 : il manque ce smishing. Pour l'arnaque au lot, la norme de la mémoire du LSTM grossit à chaque indice. L'ordre compte, mais le réseau a surtout appris des raccourcis.

**Chiffres à retenir :** SimpleRNN 0,739 (seuil 0,417) ; LSTM 0,566 (seuil 0,918) ; ‖c‖ LSTM 2,7 → 31,0.

**Arguments scientifiques :** Valeurs recalculées à la main avec les poids réels (déroulement explicite des équations) et identiques à la sortie du modèle à 10⁻⁷ près : c'est aussi une vérification des équations.

**Transition :** Pour comparer ces modèles équitablement, il faut un protocole strict.

**Objections possibles du professeur :** « Le score partiel a-t-il un sens ? » — C'est une sonde : le classifieur final appliqué à hₜ. Il n'est pas entraîné pour les positions intermédiaires ; on l'utilise pour visualiser la dynamique, pas comme une prédiction.

## 8 · Protocole

### 20. Un protocole commun, sans fuite, pour les quatre modèles (diapositive 28)

**Temps recommandé :** 35 s

**Ce que je dis :**

> Le protocole repose sur quatre partitions aux rôles stricts. Le train sert à apprendre, y compris le vocabulaire et le TF-IDF. La validation sert à tout sélectionner : hyperparamètres, époque d'arrêt, seuil. Le test interne est lu une seule fois. Et le test externe ne sert qu'à mesurer la généralisation. Contre la fuite de données : groupes de quasi-doublons, split stratifié et groupé, et des tests automatiques qui vérifient qu'aucun texte n'est partagé. Tous les modèles minimisent l'entropie croisée binaire. Le LSTM a retenu une pondération des positifs de 11,7 ; les autres non. Les réseaux utilisent Adam avec un early stopping sur l'AP de validation. La recherche d'hyperparamètres est faite uniquement sur la validation. Le seuil de chaque modèle maximise le F1 sur la validation : 0,187 pour la LR, 0,918 pour le LSTM. Et pour l'incertitude : 5 graines, bootstrap, McNemar et 5 autres découpages.

**Chiffres à retenir :** 70/15/15 ; StratifiedGroupKFold 20 plis → 14/3/3 ; graine 42 ; 141 groupes. ; Seuils 0,187 / 0,493 / 0,417 / 0,918 ; recherche 42 / 16 / 16 / 16 ; patience 6 ; Adam 10⁻³.

**Arguments scientifiques :** Toute décision prise sur le test rendrait son score optimiste ; c'est pourquoi la règle de sélection a été corrigée et documentée avant de lire le test. La graine déployée (0) est fixée à l'avance : on ne choisit pas la meilleure graine. La règle de sélection v1 a été corrigée (départage par log-loss) car elle choisissait une LR avec F1 = 0 au seuil 0,5.

**Transition :** Avant les résultats, une question de métrique.

**Objections possibles du professeur :** « Comment évitez-vous les doublons entre partitions ? » — Doublons exacts retirés, quasi-doublons (cos ≥ 0,9 sur n-grammes de caractères 3-5) regroupés en composantes connexes, et chaque groupe affecté à un seul split ; test_data_integrity.py le vérifie.
« Pourquoi le seuil 0,187 ? » — La régularisation L2 et 7,9 % de positifs tassent les scores de la LR vers le bas ; le seuil qui maximise le F1 de validation compense, sans toucher au test.

## 9 · Évaluation

### 21. Avec 7,9 % de positifs, l'accuracy est trompeuse (diapositive 29)

**Temps recommandé :** 30 s

**Ce que je dis :**

> Avec 7,9 % de positifs, un classifieur qui répond toujours « légitime » obtient 92,1 % d'accuracy… et ne détecte aucun smishing. L'accuracy ne sert donc à rien ici. On utilise la précision, le rappel, le F1 à un seuil donné, et surtout l'Average Precision, l'aire sous la courbe précision-rappel, qui ne dépend pas du seuil. Attention : l'AP d'un modèle aléatoire vaut la prévalence : 0,079 en interne, 0,378 en externe.

**Chiffres à retenir :** 724 / 786 = 92,1 % ; AP hasard 0,079 / 0,378.

**Arguments scientifiques :** AP ≠ F1 ≠ accuracy : l'AP résume le classement sur tous les seuils ; le F1 juge une décision à un seuil ; l'accuracy est dominée par la classe majoritaire.

**Transition :** Voyons les résultats sur le test interne.

**Objections possibles du professeur :** « Pourquoi pas la ROC-AUC ? » — Elle est rapportée, mais avec beaucoup de négatifs elle reste élevée même quand la précision est faible ; l'AP est plus informative sur la classe rare.

### 22. Sur le test interne, les quatre modèles sont excellents (diapositive 30)

**Temps recommandé :** 35 s

**Ce que je dis :**

> Sur le test interne, les quatre modèles sont excellents. La régression logistique a le meilleur F1, 0,951, et la meilleure AP. Le MLP, le LSTM et le SimpleRNN suivent de près. Mais aucune différence n'est significative : les intervalles de confiance se recouvrent et le test de McNemar ne trouve rien. À ce stade, la conclusion serait : la complexité n'apporte rien. Les matrices de confusion montrent que les modèles ne diffèrent que de quelques erreurs : de 6 à 12 messages. Les intervalles de confiance du F1 se chevauchent tous. Et attention à l'interprétation : l'absence de différence significative ne prouve pas que les modèles sont équivalents. Avec 62 positifs, le test n'a simplement pas assez de puissance.

**Chiffres à retenir :** F1 : LR 0,951 · MLP 0,920 · LSTM 0,911 · SimpleRNN 0,886 ; AP : 0,986 / 0,978 / 0,931 / 0,931. ; Erreurs : LR 6 · MLP 9 · SimpleRNN 12 · LSTM 8 ; IC F1 LR [0,909 ; 0,984] ; LR vs SimpleRNN 9 contre 3, p = 0,146.

**Arguments scientifiques :** Le corpus est presque linéairement séparable par des indices lexicaux ; la non-linéarité et l'ordre des mots n'ont rien à exploiter de plus. Confirmé sur 5 autres splits (F1 de 0,955 à 0,961 pour LR, MLP, LSTM). Pour conclure à l'équivalence, il faudrait un test d'équivalence (TOST) avec une marge définie à l'avance, et plus de positifs.

**Transition :** Si les modèles sont si proches en interne, que se passe-t-il sur des données venues d'ailleurs ?

**Objections possibles du professeur :** « La LR est-elle meilleure ? » — Non : on ne peut pas le conclure. Elle est au moins aussi bonne, pour un coût bien plus faible.
« Comment interpréter un p non significatif ? » — Comme une absence de preuve d'une différence, pas comme une preuve d'égalité ; la puissance dépend du nombre de désaccords, ici très faible.

## 10 · Généralisation

### 23. Et sur des SMS jamais vus, venus d'ailleurs ? (diapositive 31)

**Temps recommandé :** 20 s

**Ce que je dis :**

> Jusqu'ici, tout est dans le même corpus. Maintenant, la vraie question : que se passe-t-il sur des SMS jamais vus, venus d'autres pays et d'autres époques ? Mêmes modèles, mêmes seuils, aucun réglage. Le test externe combine 950 smishing récents de SmishTank et 1 561 SMS légitimes reçus au Nigeria. On a vérifié le recouvrement avec le corpus : un seul doublon, un simple « Ok », retiré. La prévalence y est de 37,8 %, contre 7,9 % en interne. Point essentiel : ce test n'a servi qu'une fois, à la fin. Jamais pour entraîner, régler, seuiller ou sélectionner. Et le spam ExAIS n'entre pas dans les métriques binaires : c'est uniquement une sonde.

**Chiffres à retenir :** 2011 → 2014 → 2022-2023. ; 2 511 SMS ; 950 / 1 561 ; prévalence 37,8 % ; 1 doublon retiré, 0 quasi-doublon.

**Arguments scientifiques :** Le test externe ne sert qu'une fois : c'est ce qui le rend crédible. Comme positifs et négatifs viennent de sources différentes, on rapporte séparément le rappel sur SmishTank et le taux de fausses alertes sur ExAIS.

**Transition :** Avant d'explorer les données, une question naturelle : 5 238 messages, est-ce assez ?

**Objections possibles du professeur :** « Votre test externe est-il représentatif de la production ? » — Non, et je ne le prétends pas : il est composite (deux pays, deux époques). C'est un test de généralisation, pas une estimation de performance en production.

### 24. Tous les modèles s'effondrent : de 35 à 49 points d'AP perdus (diapositive 32)

**Temps recommandé :** 35 s

**Ce que je dis :**

> Tous les modèles s'effondrent. L'AP perd entre 35 et 49 points. La régression logistique, qui était la meilleure en interne, devient la moins bonne : de 0,99 à 0,50. Le MLP résiste le mieux, à 0,60. Et rappelons que le hasard vaut 0,378 ici : au-dessus du hasard, il ne reste qu'une petite partie de la performance. Les courbes précision-rappel, à droite, restent presque plates autour de 0,6.

**Chiffres à retenir :** AP : LR 0,986 → 0,498 (−49) · MLP 0,978 → 0,598 (−38) · SimpleRNN 0,931 → 0,504 (−43) · LSTM 0,931 → 0,578 (−35).

**Arguments scientifiques :** Le classement des modèles s'inverse entre interne et externe : une sélection sur le seul test interne aurait choisi le modèle qui généralise le moins bien.

**Transition :** Pourquoi une telle chute ?

**Objections possibles du professeur :** « Comparer des AP à prévalences différentes est-il valide ? » — Avec prudence : c'est pourquoi je rapporte aussi la prévalence (hasard) et l'écart normalisé au-dessus du hasard, ainsi que le rappel et les fausses alertes séparément.

### 25. Pourquoi ? Un décalage de domaine sur cinq axes (diapositive 33)

**Temps recommandé :** 35 s

**Ce que je dis :**

> La chute s'explique par un décalage de domaine sur cinq axes. Temporel : de 2011 à 2023, le smishing a changé. Géographique : d'autres marques, d'autres devises. Lexical : deux fois plus de mots inconnus. URL et téléphones : le raccourci « numéro = arnaque » ne tient plus. Et provenance : positifs américains, négatifs nigérians, donc le modèle peut séparer des sources. Ce test n'est pas une estimation de production ; il montre que nos scores internes mesuraient surtout la reconnaissance du smishing de 2011. Par catégorie, les alertes de compte et les colis sont bien détectés par la LR et le MLP, autour de 80 à 90 %. Mais les arnaques conversationnelles, « wrong number » ou romance, passent presque toutes : 6 % de rappel pour la LR. Ce type d'arnaque n'existe pas dans le corpus. Côté fausses alertes, la LR signale 32 % des SMS légitimes nigérians, le LSTM 20 %.

**Chiffres à retenir :** OOV 8,5 → 17,2 / 22,1 % ; tél. 73,8 → 9,2 % ; URL 21,4 → 84,5 % ; ham ExAIS 15,5 % de numéros. ; Account Alert 0,92 (LR, MLP) ; Wrong Number 0,06-0,35 ; fausses alertes 32,2 / 26,9 / 25,2 / 19,7 %.

**Arguments scientifiques :** Ces décalages ont été mesurés dans l'EDA avant tout modèle : l'explication n'est pas construite a posteriori. C'est la seule catégorie où un modèle séquentiel (SimpleRNN) fait mieux que les modèles TF-IDF, mais avec un rappel de 0,35 seulement.

**Transition :** Et un facteur souvent oublié : le seuil.

**Objections possibles du professeur :** « Qu'est-ce que le domain shift ? » — Un changement de la distribution des données entre entraînement et usage : P(x) change (covariate shift : vocabulaire, URL) et la relation entre indices et classe peut changer aussi (numéro ≠ arnaque au Nigeria).
« Les catégories sont-elles fiables ? » — Elles viennent de SmishTank ; certaines ont peu d'exemples (Loans/Credit : 4), elles ne sont donc pas affichées.

### 26. Effet du seuil : la LR au seuil 0,5 sur le test externe (diapositives 34 à 35)

**Temps recommandé :** 30 s

**Ce que je dis :**

> Au seuil standard de 0,5, la régression logistique ne détecte que 5 % des smishing externes : 48 sur 950. Ses scores sont tassés vers le bas. Clic. Au seuil de validation, 0,187, le rappel monte à 70 %. Mais ce n'est pas gratuit : les fausses alertes passent de 9 % à 32 % ; un SMS légitime sur trois est signalé. La précision monte aussi, de 25 % à 57 %, parce que presque tout ce qui était signalé à 0,5 était faux. Le seuil compte autant que le modèle.

**Chiffres à retenir :** Seuil 0,5 : VP 48, FP 147, rappel 5,1 %, précision 24,6 %, FPR 9,4 %. Seuil 0,187 : VP 670, FP 502, rappel 70,5 %, précision 57,2 %, FPR 32,2 %.

**Arguments scientifiques :** Le seuil vient de la validation interne ; il transfère mal hors distribution, comme le montre la variabilité du rappel externe entre splits (jusqu'à ± 0,17).

**Transition :** Quels résultats survivent quand on change le découpage des données ?

**Objections possibles du professeur :** « Pourquoi ne pas choisir le seuil sur l'externe ? » — Ce serait de la fuite : le test externe ne mesurerait plus la généralisation. En production, on recalibrerait sur un échantillon récent annoté, distinct du test.

### 27. Ce qui est robuste, et à quel coût (diapositive 36)

**Temps recommandé :** 30 s

**Ce que je dis :**

> On a répété tout le protocole sur cinq autres découpages. Un résultat tient : le MLP a une meilleure AP externe que la LR sur les six splits, de 3 à 9 points. Un autre ne tient pas : le LSTM bat le SimpleRNN sur le split principal, mais pas sur trois des cinq autres. Je ne conclus donc pas que les portes généralisent mieux. Mettons tout cela en regard du coût. À gauche, le F1 interne en fonction du nombre de paramètres, en échelle logarithmique : le modèle le plus simple est en haut. À droite, l'AP externe : là, le MLP, le plus gros, passe devant. C'est le seul endroit où la complexité paie, et le gain est modeste. Tous les modèles restent utilisables en temps réel. En résumé : la LR et le MLP partagent la même entrée TF-IDF ; le SimpleRNN et le LSTM partagent le même vocabulaire. Le MLP a 514 fois plus de paramètres que la LR. Les réseaux récurrents sont cinquante fois plus petits que le MLP, car l'embedding de 2 876 mots remplace les 36 811 features. Tous produisent un logit et sont entraînés avec la même perte.

**Chiffres à retenir :** MLP − LR : +0,03 à +0,09 (6/6) ; McNemar principal p < 10⁻⁶ ; SimpleRNN > LSTM sur 3/5 splits. ; 36 812 → 18,9 M paramètres ; 0,5 s → 27 s ; latence 0,15-3,3 ms. ; 36 812 / 18 913 537 / 380 609 / 283 521 paramètres ; 0,95 / 72,8 / 1,5 / 1,1 Mo.

**Arguments scientifiques :** Rapporter ce qui ne se réplique pas est aussi important que rapporter ce qui se réplique. Le compromis performance/complexité dépend de la distribution d'évaluation : c'est le cœur de la suite. La taille du modèle n'est pas liée à la profondeur ici, mais à la dimension d'entrée.

**Transition :** Pour comparer ces modèles équitablement, il faut un protocole strict.

**Objections possibles du professeur :** « Comment interpréter les tests statistiques ici ? » — McNemar compare des désaccords appariés sur les mêmes messages ; Bonferroni corrige les 6 comparaisons. Significatif sur un split ne suffit pas : la réplication sur 6 splits est l'argument le plus fort.
« 18,9 M paramètres pour +0,03 à +0,09 d'AP, est-ce rentable ? » — En production légère, non : la LR reste préférable ; le MLP se justifie en second avis.
« Pourquoi l'embedding du SimpleRNN (128) est-il plus grand que celui du LSTM (64) ? » — Les deux viennent de la même recherche de 16 configurations ; chaque réseau a gardé sa meilleure config sur l'AP de validation.

### 28. Démonstration : l'application Streamlit (diapositive 37)

**Temps recommandé :** 35 s

**Ce que je dis :**

> Voici l'application Streamlit, capture réelle avec les modèles déployés. L'arnaque au lot, de style corpus, est détectée par les quatre modèles. Le colis bloqué, smishing moderne, divise les modèles : le LSTM le laisse passer. L'alerte bancaire légitime déclenche trois fausses alertes. Et si l'on passe au seuil 0,5, le colis bloqué change de décision pour la LR et le LSTM. L'application affiche aussi ses limites : elle ne bloque rien.

**Chiffres à retenir :** Arnaque 4/4 ; Colis 3/4 (LSTM 0,566 < 0,918) ; Banque légitime 3 fausses alertes (LSTM 0,006).

**Arguments scientifiques :** Une démo qui montre aussi les erreurs est plus honnête et illustre directement les résultats externes.

**Transition :** Pour conclure : limites et recommandations.

**Objections possibles du professeur :** « Le modèle est-il applicable en production ? » — Pas en l'état : AP externe ≤ 0,61 et un tiers de fausses alertes. Il faudrait des données récentes et locales, un recalibrage du seuil, une surveillance de la dérive et un humain dans la boucle.

### 29. Limites et recommandations : pas de vainqueur universel (diapositive 38)

**Temps recommandé :** 40 s

**Ce que je dis :**

> Les limites principales : un petit test interne, 62 positifs ; un corpus ancien ; un test externe composite et une prévalence arbitraire ; des biais géographiques et temporels ; un MLP très coûteux pour un gain modeste ; et une généralisation insuffisante. J'ajoute que l'étude ne couvre que des SMS en anglais. Il n'y a pas de vainqueur universel. Pour un déploiement léger et explicable, la LR avec son seuil de validation. Pour du smishing récent, le MLP en second avis. Pour limiter les fausses alertes, le LSTM, avec prudence. Avec peu de données, la LR. Et pour les arnaques conversationnelles, aucun modèle n'est fiable. Réponse à la question : en distribution, la complexité n'apporte rien ; hors distribution, le MLP aide un peu, mais tous s'effondrent. Le facteur limitant, c'est la donnée, pas l'architecture.

**Chiffres à retenir :** 62 positifs ; 219 / 412 de 2011 ; prévalence externe 37,8 % ; AP externe ≤ 0,61. ; MLP +0,03 à +0,09 d'AP externe ; perte 35-49 points ; LR 37 k paramètres.

**Arguments scientifiques :** Menaces à la validité classées : interne (taille, recherche limitée), externe (composite), de construit (labels spam/smishing). Des performances internes élevées ne garantissent pas la généralisation ; le modèle le plus complexe n'est pas nécessairement le plus adapté.

**Transition :** Merci, je suis prêt pour vos questions.

**Objections possibles du professeur :** « Vos conclusions tiennent-elles avec si peu de positifs ? » — Les conclusions internes sont prudentes (pas de différence démontrée) ; la conclusion externe principale (MLP > LR) est répliquée sur 6 splits.
« Alors à quoi bon les réseaux ? » — Ils deviennent utiles avec assez de données et hors distribution ; le MLP est le seul gain robuste. Mais l'effort suivant doit porter sur les données.

### 30. Merci. (diapositive 39)

**Temps recommandé :** 5 s

**Ce que je dis :**

> Merci pour votre attention. Je suis prêt pour vos questions ; des annexes techniques détaillent les calculs.

**Chiffres à retenir :** —

**Arguments scientifiques :** —

**Transition :** Annexes si besoin.

**Objections possibles du professeur :** Voir Questions_Reponses_Jury.md.
