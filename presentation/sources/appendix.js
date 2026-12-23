// Annexes techniques
const L = require("./lib");
const { HEX, MODEL, MODELS, fr, pct, int, card, text, titledCard, pill, circleNum, arrow, line, stat, chartOpts, modelChip } = L;
const FIG = "/mnt/user-data/uploads/Lab04_Phish_or_Legit_Guide/04_phish_or_legit/reports/figures/";
const MONO = "Courier New";

const H = (t, o = {}) => ({ text: t, options: Object.assign({ bold: true, color: HEX.white, fill: { color: HEX.navy }, fontSize: 11.5 }, o) });
const Cc = (t, o = {}) => ({ text: String(t), options: Object.assign({ fontSize: 11.5, color: HEX.ink }, o) });
const M = (m) => ({ text: MODEL[m].name, options: { bold: true, color: HEX.white, fill: { color: MODEL[m].color }, fontSize: 11.5 } });
const tbl = (s, rows, x, y, w, colW, rowH = 0.33, extra = {}) => s.addTable(rows, Object.assign({ x, y, w, colW, rowH, border: { type: "solid", color: HEX.line, pt: 0.5 }, fill: { color: HEX.white }, valign: "middle", fontSize: 11.5 }, extra));

function build(deck, D, FX) {
  const pres = deck.pres;
  let s;
  deck.addSection("Annexes");
  s = deck.slide("annexes", "SECTION", { kicker: "ANNEXES TECHNIQUES", title: "Annexes", body: "A1 Datasets · A2 Sources et empreintes · A3 Paramètres · A4 Tenseurs · A5 Hyperparamètres · A6 Formules · A7 Équations récurrentes · A8 Courbes d'apprentissage · A9 Statistiques · A10 Six découpages · A11 Erreurs · A12 Calibration · A13 Ablation · A14 Menaces · A15 Références" });

  // A1
  s = deck.slide("a_datasets", "CONTENT", { kicker: "ANNEXE A1", title: "Structure complète des jeux de données" });
  tbl(s, [[H("Fichier"), H("Lignes"), H("Contenu"), H("Rôle")],
    [Cc("data/processed/corpus.csv", { fontFace: MONO }), Cc("5 668"), Cc("4 826 ham · 412 smishing · 430 spam (label vide)"), Cc("Train / val / test + sonde spam")],
    [Cc("data/processed/splits.csv", { fontFace: MONO }), Cc("5 668"), Cc("id → split (train, val, test)"), Cc("Partitions figées, graine 42")],
    [Cc("data/processed/external_test.csv", { fontFace: MONO }), Cc("3 762"), Cc("950 smishing SmishTank · 1 561 ham ExAIS · 1 251 spam ExAIS"), Cc("Généralisation (non versionné)")],
    [Cc("data/processed/robustness.csv", { fontFace: MONO }), Cc("1 588"), Cc("40 cas écrits à la main (24 legit, 16 phishing) + 1 548 générés v1"), Cc("Robustesse qualitative")],
    [Cc("data/interim/label_conflicts.csv", { fontFace: MONO }), Cc("74"), Cc("37 textes spam + smishing"), Cc("Traçabilité")]],
    0.6, 1.55, 12.13, [3.6, 1.0, 4.9, 2.63], 0.42);
  tbl(s, [[H("Partition"), H("Ham"), H("Smishing"), H("Spam (sonde)"), H("Tâche binaire"), H("Taux de phishing")],
    [Cc("train", { bold: true }), Cc("3 379"), Cc("288"), Cc("303"), Cc("3 667"), Cc("7,85 %")], [Cc("val", { bold: true }), Cc("723"), Cc("62"), Cc("64"), Cc("785"), Cc("7,90 %")],
    [Cc("test", { bold: true }), Cc("724"), Cc("62"), Cc("63"), Cc("786"), Cc("7,89 %")], [Cc("total corpus", { bold: true }), Cc("4 826"), Cc("412"), Cc("430"), Cc("5 238"), Cc("7,87 %")],
    [Cc("externe", { bold: true }), Cc("1 561"), Cc("950"), Cc("1 251"), Cc("2 511"), Cc("37,8 %")]],
    0.6, 4.25, 12.13, [2.4, 1.8, 1.8, 2.0, 2.0, 2.13], 0.38);
  text(s, "Source : data_build_log.json, external_build_log.json, eda_summary.json, wc -l des fichiers.", 0.6, 6.6, 12, 0.3, { fontSize: 11, italic: true, color: HEX.muted });

  // A2
  s = deck.slide("a_sources", "CONTENT", { kicker: "ANNEXE A2", title: "Sources, licences et empreintes SHA-256" });
  tbl(s, [[H("Élément"), H("Référence"), H("Licence"), H("SHA-256 (début)")],
    [Cc("Mendeley brut"), Cc("Mishra & Soni (2022), SMS Phishing Dataset, Mendeley Data, DOI 10.17632/f45bkkt8pr.1 ; copie SMISH_DT, commit cf4756f"), Cc("CC BY 4.0"), Cc("649844f1c62a…", { fontFace: MONO })],
    [Cc("SmishTank"), Cc("Timko & Rahman (2024), Smishing Dataset I, CODASPY ; arXiv 2402.18430 ; via SMISH_DT"), Cc("Non précisée"), Cc("55dd9a19d48b…", { fontFace: MONO })],
    [Cc("ExAIS_SMS"), Cc("Abayomi-Alli et al., ExAIS SMS Spam Dataset (GitHub AbayomiAlli/SMS-Spam-Dataset, commit 2284081)"), Cc("Non précisée"), Cc("5911f5bb… (ZIP)", { fontFace: MONO })],
    [Cc("corpus.csv"), Cc("Corpus canonique construit (build_dataset.py)"), Cc("Dérivé CC BY 4.0"), Cc("f1dd5796c223…", { fontFace: MONO })],
    [Cc("external_test.csv"), Cc("Test externe construit (build_external.py), non redistribué"), Cc("—"), Cc("559afd0d52e7…", { fontFace: MONO })]],
    0.6, 1.55, 12.13, [2.0, 6.33, 1.6, 2.2], 0.6);
  card(pres, s, 0.6, 5.35, 12.13, 1.25, { fill: HEX.amberL });
  text(s, "Note de vérification : DATASET_CARD.md indique eacc42cd0131… pour external_test.csv ; le fichier actuel, external_build_log.json et manifest.json donnent 559afd0d52e7… (valeur retenue ici). Les 1 190 doublons externes de la carte = 1 089 ExAIS + 101 SmishTank (journal).",
    0.8, 5.4, 11.8, 1.15, { fontSize: 12.5, valign: "middle" });

  // A3
  s = deck.slide("a_params", "CONTENT", { kicker: "ANNEXE A3", title: "Calcul détaillé du nombre de paramètres (PyTorch)" });
  tbl(s, [[H("Modèle"), H("Bloc"), H("Formule"), H("Valeur")],
    [M("logreg"), Cc("w, b"), Cc("36 811 + 1", { fontFace: MONO }), Cc("36 812", { bold: true })],
    [M("mlp"), Cc("Dense 1 · Dense 2 · Sortie"), Cc("36 811×512+512 · 512×128+128 · 128+1", { fontFace: MONO }), Cc("18 847 744 + 65 664 + 129 = 18 913 537", { bold: true })],
    [M("simplernn"), Cc("Embedding · RNN · Sortie"), Cc("2 876×128 · (64×128 + 64×64 + 2×64) · 64+1", { fontFace: MONO }), Cc("368 128 + 12 416 + 65 = 380 609", { bold: true })],
    [M("lstm"), Cc("Embedding · LSTM · Sortie"), Cc("2 876×64 · 4×(128×64 + 128×128 + 2×128) · 128+1", { fontFace: MONO }), Cc("184 064 + 99 328 + 129 = 283 521", { bold: true })]],
    0.6, 1.55, 12.13, [1.9, 2.6, 4.5, 3.13], 0.6);
  card(pres, s, 0.6, 4.75, 5.95, 1.9, { fill: HEX.soft });
  text(s, "Formules fermées (torch_models.py)", 0.8, 4.83, 5.6, 0.35, { fontSize: 14, bold: true, color: HEX.navy });
  text(s, "RNN/LSTM : V·d + G·(H·d + H·H + 2H) + H + 1, G = 1 (RNN) ou 4 (LSTM)\nMLP : Σ (dₖ·dₖ₊₁ + dₖ₊₁) + d_L + 1", 0.8, 5.25, 5.6, 1.3, { fontSize: 12.5, fontFace: MONO });
  card(pres, s, 6.78, 4.75, 5.95, 1.9, { fill: HEX.ice });
  text(s, "Vérifications", 6.98, 4.83, 5.6, 0.35, { fontSize: 14, bold: true, color: HEX.navy });
  text(s, "count_parameters() sur les modèles chargés = formule (forward_examples.py) ; tests/test_dimensions.py. Keras (1 biais par porte) : LSTM 283 009, SimpleRNN 380 545. La ligne <pad> de l'embedding est comptée (gradient nul).", 6.98, 5.25, 5.6, 1.35, { fontSize: 12.5 });

  // A4
  s = deck.slide("a_tensors", "CONTENT", { kicker: "ANNEXE A4", title: "Dimensions des tenseurs (lot de taille B)" });
  const rowsT = [[H("Étape"), H("LR"), H("MLP"), H("SimpleRNN"), H("LSTM")],
    [Cc("Entrée"), Cc("X : B × 36 811 (creux)"), Cc("X : B × 36 811 (dense)"), Cc("ids : B × 64 (int64), lengths : B"), Cc("ids : B × 64, lengths : B")],
    [Cc("Représentation"), Cc("—"), Cc("—"), Cc("Embedding : B × 64 × 128"), Cc("Embedding : B × 64 × 64")],
    [Cc("Couche 1"), Cc("wᵀx : B"), Cc("ReLU(W₁x) : B × 512"), Cc("hₜ : B × 64, t ≤ longueur"), Cc("hₜ, cₜ : B × 128 ; portes B × 512")],
    [Cc("Couche 2"), Cc("—"), Cc("ReLU(W₂h₁) : B × 128"), Cc("h_T : B × 64"), Cc("h_T : B × 128")],
    [Cc("Sortie"), Cc("z : B → σ"), Cc("z : B → σ"), Cc("Dropout 0,5 → z : B"), Cc("Dropout 0,5 → z : B")],
    [Cc("Poids principaux"), Cc("w : 36 811"), Cc("W₁ : 512 × 36 811"), Cc("W_ih : 64 × 128 · W_hh : 64 × 64"), Cc("W_ih : 512 × 64 · W_hh : 512 × 128")]];
  tbl(s, rowsT, 0.6, 1.55, 12.13, [2.0, 2.2, 2.4, 2.8, 2.73], 0.55);
  text(s, "pack_padded_sequence : la récurrence s'arrête au dernier vrai token ; h_T est l'état à la position « longueur » de chaque séquence. Formes vérifiées dans test_dimensions.py et forward_examples.json (param_shapes).", 0.6, 5.6, 12.1, 0.7, { fontSize: 12.5, color: HEX.muted, italic: true });

  // A5
  s = deck.slide("a_hyper", "CONTENT", { kicker: "ANNEXE A5", title: "Hyperparamètres exacts et espaces de recherche" });
  tbl(s, [[H("Modèle"), H("Baseline (avant recherche)"), H("Espace de recherche"), H("Retenu (déployé)"), H("AP val. min–max")],
    [M("logreg"), Cc("word12, C = 1"), Cc("grille 42 : 3 features × 7 C × 2 class_weight"), Cc("word12+char25, C = 0,3, class_weight None"), Cc("0,970 – 0,992")],
    [M("mlp"), Cc("[256, 64], dropout 0,3, batch 64"), Cc("16 tirées sur 192 (couches, dropout, lr, wd, batch, pos_weight)"), Cc("[512, 128], dropout 0,2, lr 1e-3, wd 0, batch 32, pos_weight aucun"), Cc("0,993 – 0,998")],
    [M("simplernn"), Cc("emb 64, h 64, dropout 0,3, batch 64"), Cc("16 tirées sur 384 (emb, hidden, dropout, lr, wd, batch, max_len, pos_weight)"), Cc("emb 128, h 64, dropout 0,5, lr 1e-3, batch 32, max_len 64"), Cc("0,942 – 0,982")],
    [M("lstm"), Cc("emb 64, h 64, dropout 0,3, batch 64"), Cc("les mêmes 16 configurations que le SimpleRNN"), Cc("emb 64, h 128, dropout 0,5, lr 1e-3, batch 32, pos_weight équilibré (11,7)"), Cc("0,969 – 0,987")]],
    0.6, 1.55, 12.13, [1.7, 2.5, 3.4, 3.13, 1.4], 0.72);
  const BV = D.summary["test/val_opt/baseline"], OV = D.summary["test/val_opt/optimized"];
  tbl(s, [[H("F1 test (seuil val.)")].concat(MODELS.map(m => H(MODEL[m].name))),
    [Cc("Baseline", { bold: true })].concat(MODELS.map(m => Cc(fr(BV[m].f1)))), [Cc("Optimisé", { bold: true })].concat(MODELS.map(m => Cc(fr(OV[m].f1))))],
    0.6, 5.35, 12.13, [2.93, 2.3, 2.3, 2.3, 2.3], 0.36);
  text(s, "Commun : Adam, clipping 1,0, early stopping sur l'AP de validation (patience 6, max 40), min_freq 2, max_len 64. Baseline et optimisé sont indistinguables en interne.", 0.6, 6.5, 12.1, 0.4, { fontSize: 11.5, italic: true, color: HEX.muted });

  // A6
  s = deck.slide("a_formules", "CONTENT", { kicker: "ANNEXE A6", title: "Formules : TF-IDF, BCE et métriques" });
  const F = [["TF-IDF (sublinear, smooth_idf)", "tf′ = 1 + ln tf(t,d)\nidf(t) = ln((1+N)/(1+df(t))) + 1\nx = tf′·idf, puis x ← x / ‖x‖₂"],
    ["BCE avec logits", "ℒ = −(1/n) Σ [w₊ yᵢ ln σ(zᵢ) + (1−yᵢ) ln(1−σ(zᵢ))]\nσ(z) = 1/(1+e^(−z))"],
    ["Précision · Rappel · F1", "P = VP/(VP+FP)   R = VP/(VP+FN)\nF1 = 2PR/(P+R)   Spécificité = VN/(VN+FP)"],
    ["Average Precision", "AP = Σₙ (Rₙ − Rₙ₋₁) Pₙ   (seuils décroissants)\nhasard : AP ≈ prévalence"],
    ["ROC-AUC · balanced accuracy", "AUC = P(score⁺ > score⁻)\nBA = (TPR + TNR)/2"],
    ["Calibration", "Brier = (1/n) Σ (ŷᵢ − yᵢ)²\nECE = Σ_b (n_b/n) |acc_b − conf_b|  (10 classes)"]];
  F.forEach(([t, f], i) => {
    const x = 0.6 + (i % 2) * 6.1, y = 1.55 + Math.floor(i / 2) * 1.7;
    card(pres, s, x, y, 5.95, 1.58, { fill: i % 2 ? HEX.soft : HEX.ice });
    text(s, t, x + 0.2, y + 0.08, 5.6, 0.35, { fontSize: 14, bold: true, color: HEX.navy });
    text(s, f, x + 0.2, y + 0.48, 5.6, 1.05, { fontSize: 13, fontFace: MONO });
  });

  // A7
  s = deck.slide("a_equations", "CONTENT", { kicker: "ANNEXE A7", title: "Équations récurrentes et rétropropagation dans le temps" });
  card(pres, s, 0.6, 1.55, 5.95, 2.4, { fill: HEX.soft });
  text(s, "SimpleRNN (Elman, tanh)", 0.8, 1.63, 5.6, 0.35, { fontSize: 14, bold: true, color: HEX.rnn });
  text(s, "hₜ = tanh(W_ih xₜ + b_ih + W_hh hₜ₋₁ + b_hh)\nh₀ = 0, t = 1…T (T = longueur réelle)\nz = w_oᵀ Dropout(h_T) + b_o", 0.8, 2.05, 5.6, 1.8, { fontSize: 13, fontFace: MONO });
  card(pres, s, 6.78, 1.55, 5.95, 2.4, { fill: HEX.soft });
  text(s, "BPTT et gradient évanescent", 6.98, 1.63, 5.6, 0.35, { fontSize: 14, bold: true, color: HEX.red });
  text(s, "∂ℒ/∂h_k = ∂ℒ/∂h_T · Π_{t=k+1..T} J_t\nJ_t = diag(1 − hₜ²) W_hh\n‖Π J_t‖ ≤ (γ‖W_hh‖)^(T−k), γ = max tanh′ ≤ 1", 6.98, 2.05, 5.6, 1.8, { fontSize: 13, fontFace: MONO });
  card(pres, s, 0.6, 4.1, 12.13, 2.55, { fill: HEX.ice });
  text(s, "LSTM (ordre PyTorch des blocs : i, f, g, o)", 0.8, 4.18, 11.7, 0.35, { fontSize: 14, bold: true, color: HEX.lstm });
  text(s, "[iₜ; fₜ; gₜ; oₜ] = W_ih xₜ + b_ih + W_hh hₜ₋₁ + b_hh   (W_ih : 4H × d, W_hh : 4H × H)\niₜ, fₜ, oₜ = σ(·)   gₜ = tanh(·)\ncₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ gₜ     hₜ = oₜ ⊙ tanh(cₜ)\n∂cₜ/∂cₜ₋₁ = diag(fₜ) + … : chemin additif contrôlé par la porte d'oubli", 0.8, 4.6, 11.7, 2.0, { fontSize: 13, fontFace: MONO });

  // A8
  s = deck.slide("a_learning", "CONTENT", { kicker: "ANNEXE A8", title: "Courbes d'apprentissage : tableau complet" });
  const LC = D.learning_curves, fr5 = [0.1, 0.25, 0.5, 0.75, 1.0];
  const g = (m, f, k) => LC.find(r => r.model === m && Math.abs(r.fraction - f) < 1e-9)[k];
  tbl(s, [[H("Fraction (positifs)")].concat(MODELS.map(m => H(MODEL[m].short + " val."))).concat(MODELS.map(m => H(MODEL[m].short + " ext.")))]
    .concat(fr5.map(f => [Cc(`${Math.round(f * 100)} % (${Math.round(g("logreg", f, "n_train_pos"))})`, { bold: true })].concat(MODELS.map(m => Cc(fr(g(m, f, "val_ap"))))).concat(MODELS.map(m => Cc(fr(g(m, f, "external_ap"), 2)))))),
    0.6, 1.55, 12.13, [2.13, 1.25, 1.25, 1.25, 1.25, 1.25, 1.25, 1.25, 1.25], 0.42);
  s.addImage({ path: FIG + "learning_curves.png", x: 3.6, y: 4.2, w: 6.1, h: 2.45, sizing: { type: "contain", w: 6.1, h: 2.45 } });
  text(s, "AP moyenne sur 3 tirages groupés. Figure : reports/figures/learning_curves.png.", 0.6, 6.68, 12, 0.28, { fontSize: 10.5, italic: true, color: HEX.muted });

  // A9
  s = deck.slide("a_stats", "CONTENT", { kicker: "ANNEXE A9", title: "Analyses statistiques : IC bootstrap et McNemar" });
  const ci = D.ci;
  tbl(s, [[H("Modèle (graine 0)"), H("F1 test [IC 95 %]"), H("AP test [IC 95 %]"), H("F1 externe [IC 95 %]"), H("AP externe [IC 95 %]")]].concat(MODELS.map(m => {
    const f = (k, st) => `${fr(ci[`${m}/${st}`][k].point)} [${fr(ci[`${m}/${st}`][k].ci95[0])} ; ${fr(ci[`${m}/${st}`][k].ci95[1])}]`;
    return [M(m), Cc(f("f1", "test")), Cc(f("average_precision", "test")), Cc(f("f1", "external")), Cc(f("average_precision", "external"))];
  })), 0.6, 1.5, 12.13, [2.13, 2.5, 2.5, 2.5, 2.5], 0.3, { fontSize: 10.5, margin: [1, 4, 1, 4] });
  const mc = D.mcnemar;
  const fp = (p) => p < 1e-3 ? p.toExponential(1).replace(".", ",") : fr(p, 3);
  tbl(s, [[H("Jeu"), H("Paire A / B"), H("A juste, B faux"), H("A faux, B juste"), H("p brut"), H("p Bonferroni")]].concat(mc.map(r => [Cc(r.set === "test" ? "Test" : "Externe"), Cc(`${MODEL[r.model_a].short} / ${MODEL[r.model_b].short}`), Cc(r.a_right_b_wrong), Cc(r.a_wrong_b_right), Cc(fp(r.p_value)), Cc(fp(r.p_value_bonferroni), { bold: r.p_value_bonferroni < 0.05, color: r.p_value_bonferroni < 0.05 ? HEX.phish : HEX.ink })])),
    0.6, 3.2, 12.13, [1.6, 2.83, 1.9, 1.9, 1.9, 2.0], 0.22, { fontSize: 9.5, margin: [1, 4, 1, 4] });

  // A10
  s = deck.slide("a_splits", "CONTENT", { kicker: "ANNEXE A10", title: "Résultats des six découpages (graine 0)" });
  const SR = D.split_robustness, dep = (st, r, m) => D.deployed[`${st}/${r}/${m}`];
  const splitRows = (getMain, getAlt) => ["Principal", 1, 2, 3, 4, 5].map(k => [Cc(k === "Principal" ? "Principal" : `Split ${k}`, { bold: true })].concat(MODELS.map(m => Cc(fr(k === "Principal" ? getMain[0](m) : getAlt[0](SR.find(r => r.split_seed === k && r.model === m)))))).concat(MODELS.map(m => Cc(fr(k === "Principal" ? getMain[1](m) : getAlt[1](SR.find(r => r.split_seed === k && r.model === m))), { bold: true }))));
  const hdrS = (a1, a2) => [[H("Split")].concat(MODELS.map(m => H(`${a1} ${MODEL[m].short}`))).concat(MODELS.map(m => H(`${a2} ${MODEL[m].short}`)))];
  tbl(s, hdrS("F1 test", "AP ext.").concat(splitRows([m => dep("test", "val_opt", m).f1, m => dep("external", "val_opt", m).average_precision], [r => r.test_f1_at_val_thr, r => r.external_ap])), 0.6, 1.5, 12.13, [1.33, 1.35, 1.35, 1.35, 1.35, 1.35, 1.35, 1.35, 1.35], 0.3, { fontSize: 10.5, margin: [1, 4, 1, 4] });
  tbl(s, hdrS("Rappel ext.", "FA ExAIS").concat(splitRows([m => dep("external", "val_opt", m).recall, m => dep("external", "val_opt", m).fpr], [r => r.external_recall_at_val_thr, r => r.external_fpr_at_val_thr])), 0.6, 3.95, 12.13, [1.33, 1.35, 1.35, 1.35, 1.35, 1.35, 1.35, 1.35, 1.35], 0.3, { fontSize: 10.5, margin: [1, 4, 1, 4] });
  text(s, "Graine 0, seuil de validation. FA = fausses alertes sur le ham ExAIS. Le MLP a une AP externe supérieure à la LR sur les 6 lignes ; le rappel externe et les fausses alertes des réseaux varient fortement d'un split à l'autre.", 0.6, 6.5, 12.1, 0.45, { fontSize: 11.5, italic: true, color: HEX.muted });

  // A11
  s = deck.slide("a_erreurs", "CONTENT", { kicker: "ANNEXE A11", title: "Analyse des erreurs : conditions, spam et cas synthétiques" });
  const CO = D.conditions, gc = (c, v, m) => CO.find(r => r.condition === c && String(r.value) === v && r.model === m);
  const conds = [["has_phone", "0", "Sans téléphone"], ["has_phone", "1", "Avec téléphone"], ["has_url", "1", "Avec URL"], ["length_bin", "11-25 tokens", "11-25 tokens"], ["length_bin", ">25 tokens", "> 25 tokens"], ["origin", "uci_sms_spam_2011", "UCI 2011"], ["origin", "mendeley_other", "Autre provenance"]];
  tbl(s, [[H("Condition (test interne)"), H("n (positifs)")].concat(MODELS.map(m => H("Rappel " + MODEL[m].short)))].concat(conds.map(([c, v, lab]) => { const r0 = gc(c, v, "logreg"); return [Cc(lab, { bold: true }), Cc(`${r0.n} (${r0.n_pos})`)].concat(MODELS.map(m => Cc(fr(gc(c, v, m).recall, 2)))); })),
    0.6, 1.5, 7.4, [2.0, 1.2, 1.05, 1.05, 1.05, 1.05], 0.3, { fontSize: 10.5 });
  const RB = D.robustness;
  const rcat = [...new Set(RB.filter(r => r.source === "hard_cases_handwritten" || r.category === "ALL").map(r => r.category))];
  tbl(s, [[H("Cas synthétiques (accuracy)"), H("n")].concat(MODELS.map(m => H(MODEL[m].short)))].concat(rcat.map(c => { const r0 = RB.find(r => r.category === c); return [Cc(c === "ALL" ? "générés v1 (tous)" : c), Cc(r0.n)].concat(MODELS.map(m => { const r = RB.find(x => x.category === c && x.model === m); return Cc(r ? fr(r.accuracy_mean, 2) : "–"); })); })),
    0.6, 4.1, 7.4, [2.6, 0.6, 1.05, 1.05, 1.05, 1.05], 0.25, { fontSize: 10 });
  card(pres, s, 8.25, 1.5, 4.48, 5.15, { fill: HEX.soft });
  text(s, "Lecture", 8.45, 1.58, 4.1, 0.35, { fontSize: 14, bold: true, color: HEX.navy });
  text(s, [{ text: "Sans numéro, le rappel chute pour tous (0,59-0,79) : raccourci <phone>.", options: { bullet: true, breakLine: true } },
    { text: "Messages longs : la LR (0,96) reste devant le LSTM (0,87) ; pas d'avantage séquentiel.", options: { bullet: true, breakLine: true } },
    { text: "Spam signalé : 57-73 % (corpus), 24-39 % (ExAIS).", options: { bullet: true, breakLine: true } },
    { text: "Cas synthétiques : 4 à 7 par catégorie ; une erreur = 14 à 25 points. Qualitatif seulement.", options: { bullet: true } }], 8.45, 2.0, 4.1, 4.5, { fontSize: 12.5, paraSpaceAfter: 8 });

  // A12
  s = deck.slide("a_calibration", "CONTENT", { kicker: "ANNEXE A12", title: "Calibration, seuils et courbes d'entraînement" });
  s.addImage({ path: FIG + "calibration_test.png", x: 0.6, y: 1.5, w: 4.0, h: 2.6, sizing: { type: "contain", w: 4.0, h: 2.6 } });
  s.addImage({ path: FIG + "threshold_tradeoff_val.png", x: 4.75, y: 1.5, w: 4.0, h: 2.6, sizing: { type: "contain", w: 4.0, h: 2.6 } });
  s.addImage({ path: FIG + "training_curves.png", x: 0.6, y: 4.2, w: 8.15, h: 2.45, sizing: { type: "contain", w: 8.15, h: 2.45 } });
  const cal = D.calibration;
  card(pres, s, 8.95, 1.5, 3.78, 5.15, { fill: HEX.soft });
  text(s, "Brier · ECE (test)", 9.15, 1.58, 3.4, 0.35, { fontSize: 14, bold: true, color: HEX.navy });
  MODELS.forEach((m, i) => text(s, [{ text: MODEL[m].short + " : ", options: { bold: true } }, { text: `${fr(cal[m].brier)} · ${fr(cal[m].ece_10bins)}` }], 9.15, 2.0 + i * 0.38, 3.4, 0.35, { fontSize: 13 }));
  text(s, "La LR est sous-confiante : sa tranche de scores la plus haute (score moyen 0,49) contient 77 % de smishing. Hors distribution, le Brier externe vaut 0,24 à 0,30 : aucun score ne doit être lu comme une probabilité. Le MLP sur-apprend dès l'époque 2 (graine 0) : l'early stopping restaure le meilleur point.", 9.15, 3.65, 3.4, 2.9, { fontSize: 12 });

  // A13
  s = deck.slide("a_ablation", "CONTENT", { kicker: "ANNEXE A13", title: "Ablation du prétraitement (validation croisée groupée, 5 plis)" });
  const cv = D.selected_preprocessing.cv_table, vars = [...new Set(cv.map(r => r.variant))];
  tbl(s, [[H("Variante de normalisation"), H("AP · word 1-2"), H("AP · char 2-5")]].concat(vars.map(v => { const a = cv.find(r => r.variant === v && r.features === "word12"), b = cv.find(r => r.variant === v && r.features === "char25"); return [Cc(v, { bold: v.includes("default") }), Cc(`${fr(a.cv_ap_mean, 4)} ± ${fr(a.cv_ap_std, 4)}`), Cc(`${fr(b.cv_ap_mean, 4)} ± ${fr(b.cv_ap_std, 4)}`)]; })),
    0.6, 1.55, 8.0, [3.4, 2.3, 2.3], 0.45);
  card(pres, s, 8.85, 1.55, 3.88, 3.4, { fill: HEX.soft });
  text(s, "Règle fixée à l'avance", 9.05, 1.63, 3.5, 0.35, { fontSize: 14, bold: true, color: HEX.navy });
  text(s, "Garder le défaut sauf si une variante le bat de plus d'une erreur standard sur les deux familles de features. « minuscules » gagne sur les mots, pas sur les caractères : défaut conservé. Écarts ≤ 0,003 : bruit. Une LR sert de sonde.", 9.05, 2.03, 3.5, 2.85, { fontSize: 12.5 });
  text(s, "Source : selected_preprocessing.json ; un premier essai sur la seule validation (62 positifs) était trop bruité (search_preprocessing_ablation_single_val.csv).", 0.6, 5.3, 12, 0.5, { fontSize: 11.5, italic: true, color: HEX.muted });

  // A14
  s = deck.slide("a_menaces", "CONTENT", { kicker: "ANNEXE A14", title: "Menaces à la validité" });
  const thr = [["Validité interne", "Test de 62 positifs (IC ≈ ± 0,04) ; recherche limitée à 16 configs par réseau ; graine déployée fixée à 0 ; LR évaluée une seule fois (déterministe)."],
    ["Validité externe", "Test composite (US 2022-23 / Nigeria 2014-15) : le modèle peut séparer des sources ; prévalence 37,8 % contre 7,9 % ; anglais et SMS uniquement."],
    ["Validité de construit", "Labels « smishing » attribués par les auteurs du jeu ; 37 conflits spam/smishing et 13 groupes mixtes : frontière floue."],
    ["Fuites contrôlées", "Quasi-doublons groupés ; aucun texte commun entre splits ; 1 recouvrement externe retiré ; ajustements sur le train ; test jamais utilisé pour décider."],
    ["Reproductibilité", "uv.lock ; graines ; algorithmes déterministes ; prédictions reproduites à 1e-5 ; oneDNN désactivé pour le passage récurrent (sorties identiques, vérifié)."],
    ["Documentation", "Une empreinte de DATASET_CARD.md est obsolète (voir A2) ; les journaux bruts font foi."]];
  thr.forEach(([t, b], i) => titledCard(pres, s, 0.6 + (i % 2) * 6.1, 1.55 + Math.floor(i / 2) * 1.72, 5.95, 1.6, t, b, { fill: i % 2 ? HEX.soft : HEX.ice, titleSize: 15, bodySize: 12.5 }));

  // A15
  s = deck.slide("a_refs", "CONTENT", { kicker: "ANNEXE A15", title: "Références" });
  const refs = [
    "Mishra, S. & Soni, D. (2022). SMS Phishing Dataset for Machine Learning and Pattern Recognition. Mendeley Data, V1. DOI 10.17632/f45bkkt8pr.1 (CC BY 4.0).",
    "Timko, D. & Rahman, M. L. (2024). Smishing Dataset I: Phishing SMS Dataset from Smishtank.com. ACM CODASPY 2024 ; arXiv:2402.18430.",
    "Abayomi-Alli, O. et al. ExAIS_SMS: SMS Spam Dataset. github.com/AbayomiAlli/SMS-Spam-Dataset.",
    "Almeida, T. A., Gómez Hidalgo, J. M. & Yamakami, A. (2011). Contributions to the Study of SMS Spam Filtering. ACM DocEng (UCI SMS Spam Collection).",
    "Hochreiter, S. & Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation 9(8).",
    "Elman, J. L. (1990). Finding Structure in Time. Cognitive Science 14(2).",
    "Bengio, Y., Simard, P. & Frasconi, P. (1994). Learning Long-Term Dependencies with Gradient Descent is Difficult. IEEE TNN 5(2).",
    "Salton, G. & Buckley, C. (1988). Term-Weighting Approaches in Automatic Text Retrieval. Information Processing & Management 24(5).",
    "Kingma, D. P. & Ba, J. (2015). Adam: A Method for Stochastic Optimization. ICLR.",
    "Saito, T. & Rehmsmeier, M. (2015). The Precision-Recall Plot Is More Informative than the ROC Plot on Imbalanced Datasets. PLoS ONE 10(3).",
    "McNemar, Q. (1947). Note on the Sampling Error of the Difference Between Correlated Proportions. Psychometrika 12(2) ; Dietterich, T. G. (1998). Neural Computation 10(7).",
    "Quiñonero-Candela, J. et al. (2009). Dataset Shift in Machine Learning. MIT Press.",
  ];
  text(s, refs.map((r, i) => ({ text: r, options: { bullet: { type: "number" }, breakLine: i < refs.length - 1 } })), 0.6, 1.5, 12.1, 5.2, { fontSize: 12, paraSpaceAfter: 5 });
}

const N = (say) => ({ time: "annexe (non présentée)", say, numbers: "", args: "", transition: "", objections: "" });
const notes = {
  annexes: N("Annexes techniques : à ouvrir seulement pour répondre à une question précise."),
  a_datasets: N("Structure de tous les fichiers produits et effectifs par partition. Utile pour « pourquoi 5 238 », « combien de spams », « quelle prévalence »."),
  a_sources: N("Références exactes, licences et empreintes. Signaler honnêtement l'empreinte obsolète dans DATASET_CARD.md si on me la montre."),
  a_params: N("Calcul complet des paramètres. Insister sur la convention PyTorch à deux biais par porte et sur la vérification par count_parameters."),
  a_tensors: N("Formes des tenseurs à chaque étape, pour un lot de taille B."),
  a_hyper: N("Hyperparamètres exacts, espaces de recherche et comparaison baseline / optimisé (indistinguables en interne)."),
  a_formules: N("Toutes les formules utilisées : TF-IDF, BCE, métriques, calibration."),
  a_equations: N("Équations complètes du SimpleRNN et du LSTM, et argument du gradient évanescent."),
  a_learning: N("Courbes d'apprentissage complètes : LR sature à 25 %, MLP progresse aussi en externe (0,47 → 0,60)."),
  a_stats: N("IC bootstrap des modèles déployés et les 12 tests de McNemar. En interne rien n'est significatif ; en externe MLP > LR, LSTM > LR, MLP > RNN, LSTM > RNN."),
  a_splits: N("Les 6 découpages : sert à défendre « MLP > LR sur 6/6 » et « ordre entre réseaux instable »."),
  a_erreurs: N("Analyse conditionnelle des erreurs : raccourci téléphone, longueur, provenance ; spam et cas synthétiques."),
  a_calibration: N("Diagrammes de fiabilité, compromis du seuil sur la validation et courbes d'entraînement (sur-apprentissage du MLP dès l'époque 2)."),
  a_ablation: N("Choix de la normalisation par validation croisée groupée : défaut conservé, écarts de l'ordre du bruit."),
  a_menaces: N("Menaces à la validité, classées."),
  a_refs: N("Références principales des données et des méthodes."),
};

module.exports = { build, notes };
