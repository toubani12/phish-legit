"""Write the two notebooks (code + commentary). Execute them with:

  python notebooks/build_notebooks.py
  jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb notebooks/02_model_comparison.ipynb

The commentary was written after reading the executed outputs; every number shown in an output cell is
computed live from the data / saved results, so re-running the notebooks re-checks the report.
"""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
SETUP = """import sys, json
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import pandas as pd, numpy as np
from IPython.display import Image, display, Markdown
pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 120)
from src.paths import FIGURES, METRICS"""


def md(s):
    return nbf.v4.new_markdown_cell(s)


def code(s):
    return nbf.v4.new_code_cell(s)


def eda():
    cells = [
        md("# 01 — Analyse exploratoire (EDA) · Phish or Legit v2\n\n"
           "Corpus principal : *SMS Phishing Dataset* (Mishra & Soni, 2022). Tâche binaire **ham (0) vs smishing (1)** ; "
           "le spam est conservé à part, comme sonde. Les statistiques qui servent à régler les modèles (vocabulaire, "
           "troncature) sont calculées **sur le train uniquement**."),
        code(SETUP + "\nfrom src.evaluation import eda\nout = eda.main()   # recalcule tout + figures\n"
             "corpus, ext, rob = eda.load_all()"),
        md("## 1. Taille, classes, déséquilibre"),
        code("print('messages (corpus final):', out['n_messages_corpus'])\n"
             "display(pd.Series(out['class_counts_corpus'], name='n').to_frame().assign(share=pd.Series(out['class_share_corpus'])))\n"
             "print('Tâche binaire:', out['binary_task'])\n"
             "display(pd.crosstab(corpus.split, corpus.label_original, margins=True))"),
        md("**Lecture.** Après nettoyage, il reste 412 smishing contre 4 826 ham : **7,9 % de positifs, soit un ratio "
           "de 11,7 légitimes pour 1 phishing**. Un classifieur qui répond toujours « légitime » obtiendrait 92 % "
           "d'accuracy. L'accuracy n'est donc **pas** une métrique de sélection : on utilise l'Average Precision, le F1, "
           "le rappel et la spécificité de la classe Phishing. Le split groupé garde la même prévalence (≈ 7,9 %) dans "
           "les trois partitions."),
        md("## 2. Sources, canal, langue, réel vs synthétique"),
        code("display(pd.Series(out['by_source']).rename('n').to_frame())\n"
             "print('canal:', out['by_channel'], '| langue:', out['by_language'], '| réel/synthétique:', out['real_vs_synthetic'])\n"
             "display(pd.crosstab(corpus.origin, corpus.label_original))\n"
             "display(Image(str(FIGURES / 'eda_class_source_distribution.png')))"),
        md("**Lecture.** Un seul canal (SMS) et une seule langue (anglais), mais trois populations distinctes. "
           "(1) Le corpus principal : 91 % de son ham et 53 % de ses smishing (219/412) sont des textes de la UCI SMS "
           "Spam Collection de 2011. (2) Le test externe : smishing américain de 2022-2023 et ham nigérian de 2014-2015. "
           "(3) Les jeux synthétiques, qui ne servent **qu'aux tests de robustesse**. Les données réelles et "
           "synthétiques ne sont jamais mélangées à l'entraînement."),
        md("## 3. Longueurs (caractères, tokens) et choix de la longueur de séquence"),
        code("display(pd.DataFrame(out['chars_by_class']).T)\ndisplay(pd.DataFrame(out['tokens_by_class']).T)\n"
             "print('train binaire, tokens:', out['tokens_train_binary'])\n"
             "display(pd.DataFrame({'tous': out['truncation_rate_train'], 'phishing': out['truncation_rate_train_phishing']}).T)\n"
             "display(Image(str(FIGURES / 'eda_length_distributions.png')))\ndisplay(Image(str(FIGURES / 'eda_truncation_rate.png')))"),
        md("**Lecture.** Les smishing sont plus longs (médiane 29 tokens contre 14 pour le ham) et **jamais très courts** "
           "(au moins 8 tokens). La longueur est donc un indice fort, et un raccourci potentiel. Sur le train, le "
           "95ᵉ percentile vaut 40 tokens et le 99ᵉ, 63. **Choix : `max_len` ∈ {48, 64}** dans la recherche "
           "d'hyperparamètres. À 48, on tronque 2,0 % des messages ; à 64, 1,0 % (et 0,3 % des phishing). Au-delà, "
           "on paierait du calcul pour presque rien. Le test externe SmishTank est plus long (p95 ≈ 76 tokens) : "
           "une partie de ses messages sera tronquée, ce qui est un effet du décalage de domaine."),
        md("## 4. Vocabulaire et taux de mots hors vocabulaire (OOV)"),
        code("print('types distincts (train):', out['vocab_train_all_types'], '| tokens:', out['vocab_train_tokens_total'])\n"
             "display(pd.DataFrame(out['oov_by_min_freq']).T)\ndisplay(Image(str(FIGURES / 'eda_oov_vocab.png')))"),
        md("**Lecture.** Le vocabulaire du train compte environ 6 200 types. Avec `min_freq = 2`, on garde environ "
           "2 900 types pour un OOV de 8,5 % sur la validation. Les mots vus une seule fois ne reçoivent pas "
           "d'embedding utile. **Choix : `min_freq = 2`** pour le RNN et le LSTM (vocabulaire partagé, token `<oov>` = 1, "
           "`<pad>` = 0 masqué par *packing*). Le taux d'OOV **double sur le test externe** (17 % sur SmishTank, 22 % "
           "sur le ham ExAIS) : premier signe chiffré du décalage de domaine."),
        md("## 5. Mots et n-grammes fréquents ou distinctifs (train)"),
        code("for k in ('top_unigrams_phishing','top_unigrams_legit','top_bigrams_phishing','top_bigrams_legit','top_trigrams_phishing'):\n"
             "    print(k, out[k][:12])\n"
             "display(pd.DataFrame(out['distinctive_phishing'], columns=['token','log-odds','n_phish','n_legit']))\n"
             "display(Image(str(FIGURES / 'eda_distinctive_tokens.png')))"),
        md("**Lecture.** Les tokens les plus associés au phishing sont `claim`, `prize`, `won`, `<phone>`, `guaranteed`, "
           "`ppm`, `£` et `awarded` : le vocabulaire des loteries britanniques à numéro surtaxé. Côté légitime, on trouve "
           "des mots du langage courant (`how`, `my`, `then`, `come`, `got`, `but`) et du singlish (`lor`, `ü`). "
           "Ces mots outils sont **gardés** : supprimer les stop words effacerait les négations (`not`, `don't`, "
           "`never`) et le style conversationnel, qui est précisément discriminant. On n'applique ni stemming ni "
           "lemmatisation : rien dans l'EDA ne montre une dispersion morphologique qui le justifierait, et l'ablation "
           "de normalisation montre que les variantes saturent déjà (AP ≥ 0,99)."),
        md("## 6. URL, téléphones, artefacts : audit des raccourcis et du décalage de domaine"),
        code("print('URL par classe:', out['url_rate_by_class']); print('téléphone par classe:', out['phone_rate_by_class'])\n"
             "print('URL externe:', out['url_rate_external']); print('téléphone externe:', out['phone_rate_external'])\n"
             "print('URL/message:', out['urls_per_message_by_class'])\n"
             "print('TLD corpus smishing:', out['top_tlds_corpus_smishing']); print('TLD SmishTank:', out['top_tlds_smishtank'])\n"
             "display(pd.DataFrame(out['raw_artefacts_by_label']))\ndisplay(Image(str(FIGURES / 'eda_domain_shift.png')))"),
        md("**Lecture.** C'est la figure clé du projet :\n"
           "- Dans le corpus, **74 % des smishing contiennent un numéro de téléphone et 21 % une URL**. Dans SmishTank, "
           "c'est l'inverse : **9 % de téléphones, 85 % d'URL**. Un modèle qui a appris « téléphone ⇒ phishing » ne "
           "transférera pas.\n"
           "- Les TLD changent aussi : `.co.uk` et `.com` d'un côté ; `.com`, `.info`, `.ly`, `.us`, `.top` de l'autre.\n"
           "- **Artefacts de collecte supprimés par `clean_text`** : 19,6 % des smishing bruts commencent par une "
           "tabulation (OCR), contre 0,1 % des ham ; l'entité `&lt;#&gt;` n'existe que dans le ham. Gardés, ces "
           "artefacts auraient permis de reconnaître la *source* au lieu du *contenu*. Le symbole `£` (29 % des "
           "smishing, 0,1 % du ham) est un vrai contenu et reste, mais c'est un marqueur géographique."),
        md("## 7. Valeurs manquantes et doublons"),
        code("print('valeurs manquantes (brut):', out['missing_values_raw'])\nprint(json.dumps(out['duplicates'], indent=1))"),
        md("**Lecture.** Il n'y a aucune valeur manquante. En revanche, **189 des 638 smishing (30 %) étaient des doublons "
           "exacts**, et 37 textes portaient deux labels différents (spam et smishing). Sans déduplication, ni "
           "regroupement des quasi-doublons (141 groupes, 334 messages), des copies se retrouveraient en train et en "
           "test : c'était le cas du projet initial."),
        md("## 8. Risques identifiés et décisions qui en découlent\n\n"
           "| Risque | Constat EDA | Décision |\n|---|---|---|\n"
           "| Déséquilibre | 7,9 % de positifs | métriques de la classe positive ; `class_weight` / `pos_weight` testés ; seuil choisi sur validation |\n"
           "| Fuite (doublons, gabarits) | 30 % de doublons parmi les smishing, 141 groupes | déduplication + split **groupé** + assertions |\n"
           "| Biais de source | ham à 91 % UCI/NUS ; smishing OCR | nettoyage des artefacts ; test externe d'une autre source ; analyse par `origin` |\n"
           "| Raccourcis | `<phone>`, `£`, longueur | analyse conditionnelle (URL / téléphone / longueur) ; test externe |\n"
           "| Décalage de domaine | téléphone 74 % → 9 %, URL 21 % → 85 %, OOV × 2 | test externe **séparé**, jamais utilisé pour régler |\n"
           "| Données synthétiques | gabarits très répétitifs (452 doublons sur 2 000) | exclues de l'entraînement, robustesse seulement |\n"
           "| Surapprentissage | 288 positifs d'entraînement | régularisation, early stopping, courbes d'apprentissage, 5 graines |\n"
           "| Longueur des séquences | p95 = 40, p99 = 63 tokens | `max_len` ∈ {48, 64} ; troncature mesurée |\n"
           "| Vocabulaire | OOV val 8,5 % à `min_freq = 2` | vocabulaire du train seul, `<oov>`, `<pad>` masqué |"),
    ]
    nb = nbf.v4.new_notebook(); nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, HERE / "01_eda.ipynb")


def comparison():
    cells = [
        md("# 02 — Comparaison des 4 modèles · Phish or Legit v2\n\n"
           "Ce notebook **ne ré-entraîne rien**. Il recharge les modèles sauvegardés (`artifacts/`), vérifie qu'ils "
           "reproduisent les prédictions enregistrées, puis présente les résultats produits par "
           "`src.training.search`, `src.training.final`, `src.training.learning_curves` et `src.evaluation.evaluate_all`."),
        code(SETUP + "\nfrom src.models.registry import MODEL_NAMES, DISPLAY, load_model\nfrom src.paths import ARTIFACTS\n"
             "from src.data.loaders import load_sets\nfrom src.evaluation.metrics import compute_metrics\nS = load_sets()\n"
             "manifest = json.loads((ARTIFACTS / 'manifest.json').read_text())\nprint(json.dumps(manifest['environment'], indent=1))"),
        md("## 1. Architectures retenues et nombre de paramètres"),
        code("sel = json.loads((METRICS / 'selected_configs.json').read_text())\n"
             "for n in MODEL_NAMES:\n    m = load_model(n, ARTIFACTS)\n"
             "    print(f\"{DISPLAY[n]:<20} params={m.n_params():>11,}  baseline={sel['_baselines'][n]}\\n{'':<20} optimisé={sel[n]}\")\n"
             "print(sel['_budget'])"),
        md("## 2. Recherche d'hyperparamètres (validation uniquement)"),
        code("pre = json.loads((METRICS / 'selected_preprocessing.json').read_text()); print(pre['chosen_variant']); display(pd.DataFrame(pre['cv_table']))\n"
             "for n in MODEL_NAMES:\n    d = pd.read_csv(METRICS / f'search_{n}.csv')\n"
             "    print(DISPLAY[n], len(d), 'configs'); display(d.sort_values('val_ap', ascending=False).head(5).round(4))"),
        md("## 3. Vérification : les modèles sauvegardés reproduisent les prédictions enregistrées"),
        code("preds = pd.read_csv(METRICS / 'predictions.csv.gz')\nfor n in MODEL_NAMES:\n"
             "    d = preds[(preds.model==n)&(preds.variant=='optimized')&(preds.seed==0)&(preds.set=='test')]\n"
             "    p = load_model(n, ARTIFACTS).predict_proba(S['test'].set_index('id').loc[d.id, 'text'])\n"
             "    print(f'{DISPLAY[n]:<20} max |Δp| = {np.abs(p - d.p.values).max():.2e}')"),
        md("## 4. Résultats — test interne et test externe"),
        code("s = pd.read_csv(METRICS / 'summary_metrics.csv')\ncols = ['set','model','variant','threshold_rule','n_seeds','f1_mean','f1_std','precision_mean','recall_mean','specificity_mean','balanced_accuracy_mean','average_precision_mean','roc_auc_mean','brier_mean','threshold_mean']\n"
             "display(s[s.set.isin(['test','external'])][cols].round(3))"),
        code("ci = json.loads((METRICS / 'confidence_intervals_deployed.json').read_text())\n"
             "display(pd.DataFrame({k: {m: f\"{v[m]['point']:.3f} [{v[m]['ci95'][0]:.3f}, {v[m]['ci95'][1]:.3f}]\" for m in ('f1','recall','precision','specificity','average_precision')} for k, v in ci.items()}).T)\n"
             "display(pd.read_csv(METRICS / 'mcnemar_pairwise.csv').round(4))"),
        code("for f in ('performance_comparison','roc_test','pr_test','confusion_test','roc_external','pr_external','confusion_external','threshold_tradeoff_val'):\n"
             "    display(Image(str(FIGURES / f'{f}.png')))"),
        md("## 5. Test externe : détail par source, catégorie et sonde spam"),
        code("e = pd.read_csv(METRICS / 'external_breakdown.csv')\n"
             "display(e[(e.threshold_rule=='val_opt')&(e.category.isin(['ALL','has_url=1','has_url=0','has_phone=1','has_phone=0']))].pivot_table(index=['source','category'], columns='model', values='flag_rate_mean').round(3))\n"
             "display(e[(e.threshold_rule=='val_opt')&(e.source=='smishtank_2024')&(~e.category.str.contains('=|ALL'))].pivot_table(index=['category','n'], columns='model', values='flag_rate_mean').round(3))\n"
             "display(pd.read_csv(METRICS / 'spam_probe.csv').round(3))\ndisplay(Image(str(FIGURES / 'external_recall_by_category.png')))"),
        md("## 6. Dans quelles conditions les modèles diffèrent-ils ?"),
        code("c = pd.read_csv(METRICS / 'conditions_test.csv')\ndisplay(c.pivot_table(index=['condition','value','n','n_pos'], columns='model', values=['recall','fpr']).round(3))"),
        md("## 7. Courbes d'apprentissage, robustesse au split, entraînement"),
        code("lc = pd.read_csv(METRICS / 'learning_curves.csv')\ndisplay(lc.groupby(['model','fraction'])[['n_train_pos','val_ap','val_best_f1','external_ap']].agg(['mean','std']).round(3))\n"
             "display(Image(str(FIGURES / 'learning_curves.png'))); display(Image(str(FIGURES / 'training_curves.png')))\n"
             "sr = pd.read_csv(METRICS / 'split_robustness.csv'); display(sr.groupby('model')[['test_ap','test_f1_at_val_thr','test_recall_at_val_thr','external_ap','external_recall_at_val_thr','external_fpr_at_val_thr']].agg(['mean','std']).round(3))"),
        md("## 8. Calibration, complexité, robustesse synthétique, erreurs"),
        code("display(Image(str(FIGURES / 'calibration_test.png'))); display(pd.read_csv(METRICS / 'complexity.csv').round(3))\n"
             "display(Image(str(FIGURES / 'complexity_comparison.png')))\n"
             "r = pd.read_csv(METRICS / 'robustness_summary.csv'); display(r.pivot_table(index=['source','category','n'], columns='model', values='accuracy_mean').round(2))\n"
             "err = pd.read_csv(METRICS / 'errors_deployed_models.csv')\nprint(err.groupby(['set','error_type','n_models_wrong']).size())\n"
             "display(err[(err.set=='test')].sort_values('n_models_wrong', ascending=False)[['error_type','n_models_wrong','text']].head(12))"),
        md("## 9. Conclusion\n\nVoir `EXPERIMENTS.md` (§ 12, « Réponse à la question scientifique », et § 9 pour la sensibilité au split) : la réponse à la question scientifique y est argumentée "
           "à partir des tableaux ci-dessus."),
    ]
    nb = nbf.v4.new_notebook(); nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, HERE / "02_model_comparison.ipynb")


if __name__ == "__main__":
    eda(); comparison()
