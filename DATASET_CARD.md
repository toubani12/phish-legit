# DATASET CARD — Phish or Legit v2

Version des données : `corpus.csv` SHA-256 `f1dd5796c223…` · `external_test.csv` SHA-256 `eacc42cd0131…`
(empreintes complètes dans `04_phish_or_legit/reports/metrics/data_build_log.json` et `external_build_log.json`).
Reconstruction complète, depuis `04_phish_or_legit/` :

```bash
python -m src.data.fetch && python -m src.data.build_dataset && python -m src.data.build_external && python -m src.data.build_robustness
```

---

## 1. Définition opérationnelle du phishing

> **Phishing (smishing)** : SMS non sollicité qui cherche, par tromperie, à obtenir de la victime de l'argent, des
> identifiants, des données personnelles ou bancaires, ou à lui faire suivre un lien ou appeler un numéro qui mène à
> cette fraude. L'usurpation d'une entité de confiance est fréquente mais pas obligatoire.

Cette définition suit **ce que les labels encodent réellement**. Dans le corpus principal, une grande partie des
« smishing » sont des arnaques britanniques de 2003-2011 aux numéros surtaxés (« You have won a £900 prize, call
09061… »). Ce sont des fraudes par appât, souvent sans lien web.

**Hors définition** : le *spam* (publicité, abonnements, chat, promotions d'opérateurs), même agaçant ou trompeur.
Le spam **n'est jamais converti en phishing**. Il reste dans les fichiers avec `label` vide et sert uniquement de
**sonde** : à quelle fréquence un modèle lève-t-il une alerte sur du spam ?

Labels binaires : `0 = Legit` (ham), `1 = Phishing` (smishing). `label_original` conserve le label de la source.

---

## 2. Sources

| | Corpus principal | Test externe : positifs | Test externe : négatifs et sonde spam | Robustesse (synthétique) |
|---|---|---|---|---|
| **Nom** | SMS Phishing Dataset for Machine Learning and Pattern Recognition | Smishing Dataset I (SmishTank) | ExAIS_SMS Spam Dataset | Lab 04 legacy + cas difficiles |
| **Auteurs** | S. Mishra, D. Soni (Jaypee Institute of IT) | D. Timko, M. L. Rahman (CODASPY 2024, arXiv 2402.18430) | O. Abayomi-Alli et al., Federal Univ. of Agriculture Abeokuta | Enseignant du lab ; auteur du projet |
| **URL** | https://data.mendeley.com/datasets/f45bkkt8pr/1 (DOI 10.17632/f45bkkt8pr.1) | https://smishtank.com/dataset (hors ligne lors de la collecte) ; copie : github.com/MarazMia/SMISH_DT | https://github.com/AbayomiAlli/SMS-Spam-Dataset | `data/make_data.py`, `data/raw/hard_cases.csv` |
| **Fichier utilisé** | Copie verbatim du dépôt SMISH_DT (commit `cf4756f`), SHA-256 `649844f1…` (voir § 2.1) | `smishtank.csv` via SMISH_DT (commit `cf4756f`), SHA-256 `55dd9a19…` | ZIP officiel (commit `2284081`), SHA-256 `5911f5bb…` | dans le dépôt |
| **Licence** | CC BY 4.0 | **Non précisée** (corpus publié en accès ouvert pour la recherche) | **Non précisée** (collecte avec consentement, publiée pour la recherche) | Code du lab |
| **Langue** | Anglais (britannique, singapourien, indien) | Anglais (US) | Anglais nigérian (un peu de pidgin) | Anglais |
| **Canal** | SMS | SMS (dont « email-to-text ») | SMS | SMS simulés |
| **Taille brute** | 5 971 (4 844 ham, 489 spam, 638 smishing) | 1 062 | 5 240 (2 890 ham, 2 350 spam) | 2 000 + 40 |
| **Période** | Non datée ; ham et la majorité des smishing proviennent de la UCI SMS Spam Collection (2011) ; d'autres smishing sont des images converties par OCR (≈ 2019-2021) | 2022-2023 (champ `timeReceived`) | 2013-2016 (surtout 2014) | – |
| **Sens des labels** | `ham`, `spam`, `Smishing` (casse variable) | Tous les messages sont des smishing signalés par le public ; catégories (Account Alert, Delivery…) | `HAM`, `SPAM` | `phish`/`legit` par construction |
| **Qualité des annotations** | Moyenne. 37 textes identiques étiquetés à la fois spam et smishing ; 189 doublons exacts parmi les 638 smishing ; frontière spam/smishing dépendante de l'annotateur | Signalements publics, vérifiés partiellement (VirusTotal…) ; la catégorie « Advertisement » ressemble parfois à du spam | Faible pour SPAM (des réponses envoyées par l'utilisateur, comme « STOP », sont étiquetées SPAM) ; 304 lignes en conflit HAM/SPAM supprimées | Exactes par construction, mais irréalistes |
| **Rôle** | Train / validation / test interne | Test externe (positifs) | Test externe (négatifs) + sonde spam | Tests de robustesse |

### 2.1 Pourquoi une copie miroir pour Mendeley ?

Le téléchargement officiel Mendeley passe par un challenge Cloudflare que l'on ne peut pas franchir par script, et
qui ne doit pas être contourné. Le dépôt de recherche SMISH_DT redistribue le fichier. Les effectifs par label du
fichier (4 844 / 489 / 638) correspondent exactement à la description officielle de Mendeley. Pour vérifier
l'identité des octets, téléchargez `Dataset_5971.zip` dans un navigateur et comparez-le à l'empreinte ci-dessus.

### 2.2 Redistribution

- Mendeley (CC BY 4.0) est versionné dans `data/raw/mendeley_smishing/` avec attribution.
- SmishTank et ExAIS n'ont pas de licence explicite. Leurs fichiers bruts et dérivés (`data/external/`,
  `data/processed/external_test.csv`) sont **exclus de git** (`.gitignore`) et se reconstruisent avec
  `python -m src.data.fetch`, qui vérifie le SHA-256.
- Les rapports versionnés (`reports/`, notebooks exécutés) ne contiennent **aucun texte** externe : seulement des ids
  (`ext_smishtank_…`, `ext_exais_…`), des scores et des agrégats. Le test
  `test_external_text_not_written_to_versioned_reports` le vérifie.
- Les anciens fichiers du lab (`data/messages*.csv`, `data/sms_spam_collection.tsv`) restent en place, sans
  modification.

---

## 3. Schéma canonique

| Colonne | Description |
|---|---|
| `id` | Identifiant stable (`mdl_<ligne brute>`, `ext_<source>_<n>`, `rob_<n>`) |
| `text` | Texte nettoyé et anonymisé (voir § 4) : c'est l'entrée de tous les modèles |
| `label` | 0 = Legit, 1 = Phishing, **vide = spam (exclu de la tâche binaire)** |
| `label_original` | Label de la source, en minuscules (`ham`, `smishing`, `spam`) |
| `source` | `mendeley_smishing_2022`, `smishtank_2024`, `exais_sms_2015`, `legacy_synthetic_lab04`, `hard_cases_handwritten` |
| `origin` | Sous-provenance dans Mendeley : `uci_sms_spam_2011` (texte présent dans la UCI SMS Spam Collection) ou `mendeley_other` |
| `category` | Catégorie SmishTank, ou catégorie de difficulté pour les cas synthétiques |
| `channel`, `language` | `sms`, `en` |
| `is_synthetic` | 0 = réel, 1 = synthétique |
| `group_id` | Groupe de quasi-doublons ou de gabarit (voir § 5) |
| `split` | `train`, `val`, `test`, `external`, `robustness` |
| `has_url`, `has_phone`, `n_chars`, `n_tokens` | Descripteurs calculés (EDA, analyses conditionnelles) |

Les identifiants de partition sont aussi dans `data/processed/splits.csv`.

---

## 4. Transformations (trace complète dans `reports/metrics/data_build_log.json`)

| Étape | Effet sur le corpus principal (5 971 lignes brutes) |
|---|---|
| Fusion des variantes de casse des labels (`Smishing`/`smishing`, `Spam`/`spam`) | 639 lignes |
| `clean_text` : `html.unescape` (`&lt;#&gt;` devient `<num>` ; c'est le masque des nombres du corpus NUS, présent **uniquement dans le ham**), NFKC, guillemets et tirets typographiques remplacés par l'ASCII, U+FFFD et caractères de contrôle remplacés par un espace, espaces normalisés | 1 374 lignes modifiées, dont **161 tabulations ou espaces initiaux** (19,6 % des smishing bruts contre 0,1 % des ham : un raccourci d'OCR) et 145 U+FFFD |
| Anonymisation (`mask_pii`) : e-mails remplacés par `<email>`, numéros de téléphone (≥ 7 chiffres, hors URL) par `<phone>`, valeurs après `password:` ou `username:` par `<secret>`. **Appliquée de la même façon à toutes les sources.** | 727 téléphones, 23 e-mails, 4 secrets |
| Valeurs manquantes ou textes vides | 0 |
| Conflits de labels (même texte normalisé, labels différents) : **groupe entier supprimé** | 37 textes, 74 lignes (tous spam + smishing) |
| Doublons exacts (texte normalisé identique, même label) : première occurrence conservée | 229 supprimés (smishing 189, spam 22, ham 18) |
| Groupes de quasi-doublons et de gabarits (cosinus des n-grammes de caractères 3-5 ≥ 0,9, composantes connexes, calcul sans les labels) | 225 paires, 141 groupes de plus d'un message (334 messages), groupe max = 7, 13 groupes mixtes spam/smishing |
| **Corpus final** | **5 668 messages** : 4 826 ham, 412 smishing, 430 spam |

Le test externe suit les mêmes fonctions. On conserve uniquement les messages ExAIS **reçus** (scénario de
déploiement), puis on retire 304 conflits HAM/SPAM et 1 190 doublons exacts. **Le chevauchement avec le corpus
principal a été contrôlé** sur toutes les lignes et toutes les partitions : 1 doublon exact (un « Ok » ExAIS), retiré,
et 0 quasi-doublon. Résultat : 950 smishing SmishTank, 1 561 ham ExAIS et 1 251 spam ExAIS (sonde).

Robustesse : les 2 000 messages synthétiques legacy passent à 1 548 après déduplication (452 doublons exacts dans
le générateur), plus 40 cas écrits à la main (24 légitimes, 16 phishing). Tous portent `is_synthetic = 1`.

Aucun lien contenu dans les messages n'a été visité.

---

## 5. Partitions

Split **70 / 15 / 15** construit à partir de 20 plis `StratifiedGroupKFold` (14 / 3 / 3), avec seed 42. La
stratification porte sur le label original à 3 classes ; les groupes sont les quasi-doublons. Les assertions
automatiques sont vérifiées au build et par `tests/test_data_integrity.py` : aucun groupe et aucun texte normalisé
n'est partagé entre partitions.

| Partition | Ham | Smishing | Spam (sonde) | Taux de phishing (tâche binaire) |
|---|---|---|---|---|
| train | 3 379 | 288 | 303 | 7,85 % |
| val | 723 | 62 | 64 | 7,90 % |
| test | 724 | 62 | 63 | 7,89 % |

**Pourquoi 70/15/15 et pas une validation croisée seule ?** Les réseaux ont besoin d'un ensemble de validation fixe
pour l'early stopping et le choix du seuil, et le protocole doit être identique pour les quatre modèles. Le prix à payer
est un test de seulement 62 positifs. On le compense par des IC bootstrap, cinq graines et une **re-exécution sur 5
autres splits** (`reports/metrics/split_robustness.csv`).

**Pas de split temporel** : le corpus principal n'a pas de dates. Le test externe (2022-2023, autre pays) joue le rôle
d'un test « futur et hors domaine ».

---

## 6. Limites et biais connus

- **Peu de positifs uniques** : 412 smishing, dont 219 issus de la collection UCI de 2011. Le smishing appris est
  surtout britannique, ancien et orienté numéro surtaxé : 74 % contiennent un téléphone et 21 % une URL.
  Dans SmishTank, c'est l'inverse : 9 % de téléphones et 85 % d'URL. **Décalage de domaine majeur.**
- **Biais de source dans les négatifs** : 91 % du ham (4 375 / 4 826) provient de la UCI SMS Spam Collection,
  elle-même tirée en majorité du corpus NUS (étudiants de Singapour), d'où le style « lor », « ü », « da »… Un SMS légitime formel (alerte bancaire, notification de livraison) est
  sous-représenté. Le ham ExAIS (alertes bancaires nigérianes) teste précisément ce point.
- **Raccourcis possibles** : `<phone>`, « £ », « claim », « prize », longueur. Les messages smishing comptent au moins
  36 caractères, tandis que la médiane du ham est de 52 caractères. Le nettoyage supprime les artefacts non textuels
  (tabulations d'OCR, entités HTML), mais pas ces corrélations de contenu, qui sont réelles dans la source.
- **Frontière spam / smishing floue** : 37 conflits exacts et 13 groupes mixtes. Le corpus Mendeley classe
  certaines promotions comme smishing et inversement.
- **Test externe composite** : positifs et négatifs viennent de deux sources, pays et époques différents. Une AUC
  « globale » mélange donc la séparation des classes et celle des sources. C'est pourquoi le rappel SmishTank et le
  taux de fausses alertes ExAIS sont aussi rapportés **séparément**.
- **Anonymisation partielle** : les noms propres ne sont pas masqués (pas de NER fiable sur ce type de texte).
- **Langue et canal uniques** : SMS en anglais. Aucune conclusion n'est tirée pour les e-mails ou d'autres langues.
