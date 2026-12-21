"""Phish or Legit v2 - démonstration comparative de 4 modèles (LR, MLP, SimpleRNN, LSTM).

Lancer depuis 04_phish_or_legit/ :   streamlit run app/streamlit_app.py
L'application NE ré-entraîne rien : elle charge les modèles et préprocesseurs sauvegardés dans artifacts/.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np                                   # noqa: E402
import pandas as pd                                  # noqa: E402
import streamlit as st                               # noqa: E402

from src.models.registry import DISPLAY, MODEL_NAMES, load_model      # noqa: E402
from src.paths import ARTIFACTS, FIGURES, METRICS                     # noqa: E402
from src.preprocessing.features import feature_names                  # noqa: E402
from src.preprocessing.text import normalize, tokenize                # noqa: E402

st.set_page_config(page_title="Phish or Legit v2", page_icon="🎣", layout="wide")

EXAMPLES = {
    "Arnaque au lot (style corpus)": "URGENT! You have won a guaranteed £1000 cash prize. To claim call 09061701461 now. Valid 12hrs only.",
    "Colis bloqué (smishing moderne)": "USPS: your package could not be delivered due to an incomplete address. Confirm here: usps-redelivery.top/track",
    "Compte bancaire (smishing moderne)": "Chase Alert: we placed a hold on your debit card. Verify your identity at chase-secure-verify.com to restore access.",
    "Message amical": "Are we still on for dinner at 7? I'll bring the dessert :)",
    "Légitime avec termes sensibles": "Your verification code is 482913. We will never ask you for this code by phone. Do not share it.",
    "Alerte banque légitime (Nigeria, ext.)": "Acct: ******1736 Amt: NGN6,000.00 DR Desc: CASH WDL Bal: NGN12,410.50",
}


@st.cache_resource(show_spinner="Chargement des 4 modèles sauvegardés…")
def load_all():
    models = {n: load_model(n, ARTIFACTS) for n in MODEL_NAMES}
    thresholds = json.loads((ARTIFACTS / "thresholds.json").read_text())
    manifest = json.loads((ARTIFACTS / "manifest.json").read_text())
    return models, thresholds, manifest


@st.cache_data
def load_tables():
    out = {}
    for name in ("summary_metrics", "complexity", "spam_probe", "external_breakdown", "robustness_summary",
                 "learning_curves", "split_robustness", "mcnemar_pairwise"):
        f = METRICS / f"{name}.csv"
        if f.exists():
            out[name] = pd.read_csv(f)
    f = METRICS / "confidence_intervals_deployed.json"
    out["ci"] = json.loads(f.read_text()) if f.exists() else {}
    return out


def lr_contributions(model, text, k=8):
    """Contribution of each TF-IDF feature to the logit z = w·x + b of the logistic regression."""
    vec, clf = model.pipe.named_steps["tfidf"], model.pipe.named_steps["clf"]
    x = vec.transform([text]).tocoo()
    names = feature_names(vec)
    contrib = sorted(((names[j], float(v * clf.coef_[0][j])) for j, v in zip(x.col, x.data)), key=lambda t: -abs(t[1]))
    return contrib[:k], float(clf.intercept_[0])


models, THR, MANIFEST = load_all()
T = load_tables()

# ------------------------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Seuil de décision")
    mode = st.radio("Règle de seuil", ["Optimisé sur validation (par modèle)", "Référence 0.5", "Personnalisé"],
                    help="Le seuil optimisé maximise le F1 de la classe Phishing sur l'ensemble de VALIDATION "
                         "(jamais sur le test).")
    custom = st.slider("Seuil personnalisé", 0.01, 0.99, 0.5, 0.01, disabled=mode != "Personnalisé")
    st.caption("Score ≥ seuil → « Phishing ». Baisser le seuil attrape plus d'arnaques mais crée plus de "
               "fausses alertes ; le monter fait l'inverse.")
    st.dataframe(pd.DataFrame({"modèle": [DISPLAY[n] for n in MODEL_NAMES],
                               "seuil validation": [round(THR[n]["val_f1_optimal"], 3) for n in MODEL_NAMES]}),
                 hide_index=True, width="stretch")
    st.divider()
    st.caption(f"Modèles entraînés le {MANIFEST['environment']['date_utc'][:10]} · "
               f"seed déployée {MANIFEST['seeds']['deployed_seed']} · CPU · torch {MANIFEST['environment']['torch']}")


def threshold_for(name):
    if mode.startswith("Optimisé"):
        return THR[name]["val_f1_optimal"]
    return 0.5 if mode.startswith("Référence") else custom


st.title("🎣 Phish or Legit ? — comparaison de 4 modèles NLP")
st.warning("**Outil pédagogique d'aide à la décision, pas une protection garantie.** Il ne bloque ni ne supprime "
           "aucun message. Entraîné sur des SMS anglais publics collectés avant 2022 (corpus Mendeley, en grande partie issu de la collection UCI de 2011), il se trompe souvent sur le smishing "
           "récent (voir l'onglet *Test externe*).  \n*This tool supports a human decision and does not block "
           "messages by itself. It is a research demo, not a production security system.*")

tab_cls, tab_res, tab_ext, tab_lim, tab_meth = st.tabs(
    ["Analyser un message", "Résultats comparatifs", "Test externe & robustesse", "Limites", "Méthode"])

# ------------------------------------------------------------------------------------------- classify
with tab_cls:
    c1, c2 = st.columns([3, 2])
    with c2:
        st.write("**Exemples** (écrits pour la démo, aucun message réel de particulier) :")
        for name, ex in EXAMPLES.items():
            if st.button(name, width="stretch"):
                st.session_state["msg"] = ex
    with c1:
        st.session_state.setdefault("msg", EXAMPLES["Colis bloqué (smishing moderne)"])
        text = st.text_area("Message (SMS, en anglais) :", key="msg", height=150)
        view = st.radio("Affichage", ["Comparer les 4 modèles", "Un seul modèle"], horizontal=True)
        single = st.selectbox("Modèle", MODEL_NAMES, format_func=DISPLAY.get, disabled=view != "Un seul modèle")
    if not text.strip():
        st.info("Collez un message pour l'analyser.")
    else:
        names = MODEL_NAMES if view.startswith("Comparer") else [single]
        rows = []
        for n in names:
            p = float(models[n].predict_proba([text])[0])
            t = threshold_for(n)
            rows.append({"Modèle": DISPLAY[n], "Score phishing": p, "Seuil": t,
                         "Décision": "🚨 Phishing" if p >= t else "✅ Légitime"})
        res = pd.DataFrame(rows)
        st.dataframe(res, hide_index=True, width="stretch", column_config={
            "Score phishing": st.column_config.ProgressColumn("Score phishing", min_value=0.0, max_value=1.0, format="%.3f"),
            "Seuil": st.column_config.NumberColumn(format="%.3f")})
        votes = int((res["Score phishing"] >= res["Seuil"]).sum())
        if len(names) > 1:
            st.write(f"**{votes} modèle(s) sur 4** classent ce message comme phishing."
                     + (" Les modèles ne sont pas d'accord : examinez le message avec attention." if 0 < votes < 4 else ""))
        with st.expander("Comment lire le score et le seuil ?"):
            st.markdown(
                "- Le **score** est la sortie sigmoïde du modèle, σ(z) ∈ [0, 1]. Ce n'est une probabilité fiable "
                "que si le modèle est bien calibré (voir le diagramme de fiabilité dans *Résultats*).\n"
                "- La **décision** compare le score au seuil. Le seuil « validation » de chaque modèle maximise le "
                "F1 de la classe Phishing sur l'ensemble de validation ; il diffère d'un modèle à l'autre parce que "
                "leurs scores ne sont pas calibrés de la même façon.\n"
                "- Un score élevé signifie « ressemble aux smishing du corpus d'entraînement », pas « est dangereux ».")
        toks = tokenize(normalize(text))
        st.caption(f"Texte normalisé vu par les modèles ({len(toks)} tokens) :")
        st.code(" ".join(toks), language=None, wrap_lines=True)
        if "logreg" in names:
            top, b = lr_contributions(models["logreg"], text)
            if top:
                st.subheader("Pourquoi ? (régression logistique : contribution = TF-IDF × poids)")
                df = pd.DataFrame(top, columns=["feature", "contribution au logit"]).set_index("feature")
                st.bar_chart(df, horizontal=True)
                st.caption(f"Positif = pousse vers phishing ; négatif = vers légitime. Biais b = {b:.2f}. "
                           "Les réseaux MLP/RNN/LSTM n'ont pas d'explication aussi directe.")

# ------------------------------------------------------------------------------------------- results
with tab_res:
    s = T.get("summary_metrics")
    if s is None:
        st.info("Lancez `python -m src.evaluation.evaluate_all` pour générer les résultats.")
    else:
        st.subheader("Test interne (786 SMS, 62 phishing) — moyenne ± écart-type sur les graines")
        st.caption("La régression logistique (liblinear) est déterministe : une seule exécution, donc pas d'écart-type. Les réseaux sont entraînés avec 5 graines.")
        which = st.radio("Seuil", ["val_opt", "0.5"], horizontal=True,
                         format_func=lambda x: "optimisé validation" if x == "val_opt" else "0.5")
        for set_name in ("test", "external"):
            sub = s[(s.set == set_name) & (s.threshold_rule == which)].copy()
            sub["Modèle"] = sub.model.map(DISPLAY)
            tbl = pd.DataFrame({"Modèle": sub["Modèle"], "Version": sub.variant, "graines": sub.n_seeds,
                                **{m: [f"{a:.3f}" if n == 1 else f"{a:.3f} ± {b:.3f}"
                                      for a, b, n in zip(sub[f"{m}_mean"], sub[f"{m}_std"].fillna(0), sub.n_seeds)]
                                   for m in ("f1", "precision", "recall", "specificity", "average_precision", "roc_auc")}})
            st.markdown(f"**{'Test interne' if set_name == 'test' else 'Test externe (SmishTank + ham ExAIS)'}**")
            st.dataframe(tbl, hide_index=True, width="stretch")
        if "mcnemar_pairwise" in T:
            st.subheader("Différences significatives ? (McNemar exact apparié, Bonferroni)")
            mc = T["mcnemar_pairwise"].copy()
            mc["paire"] = mc.model_a.map(DISPLAY) + " vs " + mc.model_b.map(DISPLAY)
            mc["significatif (α = 0,05)"] = mc.p_value_bonferroni < 0.05
            st.dataframe(mc[["set", "paire", "a_right_b_wrong", "a_wrong_b_right", "p_value_bonferroni",
                             "significatif (α = 0,05)"]].round(4), hide_index=True)
            st.caption("Test interne : aucune paire significative (62 positifs seulement). Test externe : MLP et LSTM "
                       "font mieux que la LR et le SimpleRNN sur ce split.")
        if "split_robustness" in T:
            st.subheader("Sensibilité au split (5 autres partitions, graine 0)")
            sr = T["split_robustness"]
            cols = ["test_f1_at_val_thr", "test_f1_at_0.5", "test_ap", "external_ap", "external_recall_at_val_thr",
                    "external_fpr_at_val_thr"]
            agg = sr.groupby("model")[cols].agg(["mean", "std"])
            st.dataframe(pd.DataFrame({c: [f"{agg.loc[m, (c, 'mean')]:.3f} ± {agg.loc[m, (c, 'std')]:.3f}"
                                           for m in agg.index] for c in cols},
                                      index=[DISPLAY[m] for m in agg.index]), width="stretch")
            st.caption("Robuste : LR ≈ MLP ≈ LSTM en distribution ; le MLP devance toujours la LR en AP externe ; la LR est la dernière sur ces 5 splits. "
                       "Non robuste : l'ordre des réseaux sur le test externe change d'un split à l'autre.")
        if "complexity" in T:
            st.subheader("Complexité (modèles déployés)")
            st.dataframe(T["complexity"].assign(model=T["complexity"].model.map(DISPLAY)).round(3), hide_index=True)
        for f, cap in (("performance_comparison.png", "Comparaison des performances"),
                       ("roc_test.png", "ROC — test interne"), ("pr_test.png", "Précision-rappel — test interne"),
                       ("confusion_test.png", "Matrices de confusion — test interne"),
                       ("learning_curves.png", "Courbes d'apprentissage"), ("training_curves.png", "Courbes d'entraînement"),
                       ("calibration_test.png", "Calibration"), ("complexity_comparison.png", "Complexité")):
            if (FIGURES / f).exists():
                st.image(str(FIGURES / f), caption=cap)

# ------------------------------------------------------------------------------------------- external
with tab_ext:
    st.markdown("**Test externe réel** : 950 smishing signalés sur SmishTank (USA, 2022-2023) + 1 561 SMS légitimes "
                "reçus par des volontaires au Nigeria (ExAIS, 2014-2015). Jamais utilisé pour entraîner, régler ou "
                "choisir quoi que ce soit. **Tests synthétiques** : cas difficiles écrits à la main et messages "
                "générés du lab d'origine ; ils ne mesurent pas une performance réelle.")
    for f, cap in (("external_recall_by_category.png", "Rappel par catégorie SmishTank"),
                   ("roc_external.png", "ROC — externe"), ("pr_external.png", "Précision-rappel — externe"),
                   ("confusion_external.png", "Matrices de confusion — externe")):
        if (FIGURES / f).exists():
            st.image(str(FIGURES / f), caption=cap)
    if "spam_probe" in T:
        st.subheader("Sonde spam (le spam n'est pas du phishing)")
        st.dataframe(T["spam_probe"].round(3), hide_index=True)
    if "robustness_summary" in T:
        st.subheader("Robustesse (données synthétiques)")
        st.dataframe(T["robustness_summary"].round(3), hide_index=True)

# ------------------------------------------------------------------------------------------- limits
with tab_lim:
    st.markdown("""
- **Données d'entraînement anciennes et étroites** : 412 smishing uniques après déduplication (dont 219 issus de la
  collection UCI de 2011, surtout des arnaques britanniques aux numéros surtaxés). Le smishing moderne (liens courts,
  colis, banques américaines) est très différent.
- **Généralisation faible** : la performance chute fortement sur le test externe (voir l'onglet dédié).
- **Raccourcis appris** : la présence d'un numéro de téléphone, de « £ » ou de « claim/prize » suffit souvent à déclencher
  une alerte ; un SMS légitime contenant ces éléments peut être signalé.
- **Langue et canal** : SMS en anglais uniquement ; pas d'e-mails, pas d'autres langues.
- **Scores ≠ probabilités** : la calibration est imparfaite et dépend du modèle.
- **Adversaires** : un attaquant qui connaît les mots déclencheurs peut les éviter ; un réentraînement régulier serait nécessaire.
- **Éthique** : outil d'aide à la décision, pas de blocage automatique. Ne collez pas de données personnelles sensibles.
""")

# ------------------------------------------------------------------------------------------- method
with tab_meth:
    st.markdown(f"""
**Données** : SMS Phishing Dataset (Mishra & Soni, Mendeley 2022, CC BY 4.0) ; tâche binaire *ham* (0) vs *smishing* (1).
Le spam est exclu (ce n'est pas du phishing) et sert seulement de sonde.
Split 70/15/15 stratifié **par groupes de quasi-doublons** (aucun groupe partagé entre partitions).

**Modèles** (mêmes données, même sélection : AP de validation, puis log-loss, puis nombre de paramètres) :
- *Logistic Regression* : TF-IDF → z = wᵀx + b → σ(z) — config {MANIFEST['configs']['logreg']}
- *MLP* : mêmes features TF-IDF → Dense → ReLU → Dropout → … → Dense(1) — config {MANIFEST['configs']['mlp']}
- *SimpleRNN* : ids → Embedding → h_t = tanh(W_xh x_t + W_hh h_(t-1) + b) → h_T → Dense(1) — config {MANIFEST['configs']['simplernn']}
- *LSTM* : ids → Embedding → LSTM (portes f, i, o, état c_t) → h_T → Dense(1) — config {MANIFEST['configs']['lstm']}

Paramètres entraînables : {", ".join(f"{DISPLAY[k]} {v:,}" for k, v in MANIFEST['n_params'].items())}.
""")
