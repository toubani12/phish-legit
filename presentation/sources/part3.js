// Sections 8-10 : protocole, évaluation, généralisation, démo, conclusion
const L = require("./lib");
const { HEX, MODEL, MODELS, fr, pct, int, card, text, titledCard, pill, circleNum, arrow, line, stat, chartOpts, modelChip, confusion } = L;
const IMG = "/home/claude/deck/img/";

function build(deck, D, FX) {
  const pres = deck.pres;
  const T = D.summary["test/val_opt/optimized"], X = D.summary["external/val_opt/optimized"];
  const dep = (set, rule, m) => D.deployed[`${set}/${rule}/${m}`];
  let s;

  // ============================================================ 26. PROTOCOLE : PARTITIONS & ANTI-FUITE
  deck.addSection("8 · Protocole");
  s = deck.slide("protocole", "CONTENT", { kicker: "8 · APPRENTISSAGE ET PROTOCOLE EXPÉRIMENTAL", title: "Quatre partitions, quatre rôles, aucune fuite" });
  const parts = [["Train", "3 667 SMS · 288 smishing", "Apprentissage", "TF-IDF, vocabulaire et poids ajustés ici seulement", HEX.navy],
    ["Validation", "785 SMS · 62 smishing", "Sélection", "Hyperparamètres, early stopping, seuil, normalisation", HEX.elec],
    ["Test interne", "786 SMS · 62 smishing", "Évaluation finale", "Lu une seule fois, à la fin", HEX.legit],
    ["Test externe", "2 511 SMS · 950 smishing", "Généralisation", "Jamais utilisé pour décider quoi que ce soit", HEX.phish]];
  parts.forEach(([t, n, role, d, c], i) => {
    const x = 0.6 + i * 3.07;
    card(pres, s, x, 1.55, 2.87, 2.5, { fill: c });
    text(s, t, x + 0.2, 1.65, 2.5, 0.45, { fontSize: 20, bold: true, color: HEX.white });
    text(s, n, x + 0.2, 2.1, 2.5, 0.35, { fontSize: 13, color: "DBEAFE" });
    text(s, "→ " + role, x + 0.2, 2.55, 2.5, 0.45, { fontSize: 18, bold: true, color: HEX.white });
    text(s, d, x + 0.2, 3.05, 2.5, 0.9, { fontSize: 13, color: HEX.white });
    if (i < 3) arrow(pres, s, x + 2.88, 2.8, x + 3.06, 2.8, HEX.muted, 2);
  });
  const chk = [["Quasi-doublons groupés avant le split", "141 groupes (cos ≥ 0,9) ; un groupe = un seul split"], ["StratifiedGroupKFold, 20 plis", "14 / 3 / 3 plis ; stratifié sur le label à 3 classes ; graine 42"],
    ["Ajustements sur le train seul", "Pipeline scikit-learn / fit(train) explicite"], ["Aucun texte partagé", "Vérifié par test_data_integrity.py"],
    ["Recouvrement externe contrôlé", "1 doublon exact retiré, 0 quasi-doublon"], ["Reproductibilité", "uv.lock, graines fixées, algorithmes déterministes, SHA-256"]];
  text(s, "Contrôles contre le data leakage", 0.6, 4.25, 8, 0.38, { fontSize: 16, bold: true, color: HEX.navy });
  chk.forEach(([t, b], i) => {
    const x = 0.6 + (i % 3) * 4.07, y = 4.7 + Math.floor(i / 3) * 1.0;
    card(pres, s, x, y, 3.92, 0.88, { fill: HEX.soft });
    circleNum(pres, s, "✓", x + 0.12, y + 0.22, 0.42, HEX.legit, HEX.white, 14);
    text(s, t, x + 0.65, y + 0.08, 3.2, 0.35, { fontSize: 13.5, bold: true, color: HEX.navy });
    text(s, b, x + 0.65, y + 0.43, 3.2, 0.42, { fontSize: 11.5, color: HEX.muted });
  });

  // ============================================================ 27. ENTRAÎNEMENT & SÉLECTION
  s = deck.slide("entrainement", "CONTENT", { kicker: "8 · APPRENTISSAGE ET PROTOCOLE EXPÉRIMENTAL", title: "Entraînement, sélection et incertitude" });
  card(pres, s, 0.6, 1.55, 6.0, 1.6, { fill: HEX.navy });
  text(s, "Perte : entropie croisée binaire (BCEWithLogitsLoss)", 0.8, 1.62, 5.6, 0.35, { fontSize: 14, bold: true, color: "67E8F9" });
  text(s, "ℒ = −[ w₊ · y · ln σ(z) + (1 − y) · ln(1 − σ(z)) ]", 0.8, 2.02, 5.6, 0.45, { fontSize: 17, bold: true, color: HEX.white });
  text(s, "w₊ = pos_weight : 11,7 pour le LSTM (équilibré), 1 sinon · LR : L2, C = 0,3", 0.8, 2.5, 5.6, 0.55, { fontSize: 12.5, color: "BFDBFE" });
  const tc = [["Optimisation (réseaux)", "Adam, lr = 10⁻³, batch 32, clipping de norme 1,0, 4 threads CPU."],
    ["Early stopping", "Sur l'AP de validation, patience 6, max 40 époques, meilleurs poids restaurés. Époques retenues : MLP 4,2 · RNN 7,2 · LSTM 5,8."],
    ["Recherche (validation seule)", "LR : grille de 42 · MLP : 16 tirées sur 192 · SimpleRNN : 16 sur 384 · LSTM : les mêmes 16."],
    ["Règle de sélection", "AP de validation → log-loss (écart < 0,002 d'AP) → moins de paramètres. Correction documentée avant toute lecture du test."]];
  tc.forEach(([t, b], i) => titledCard(pres, s, 0.6 + (i % 2) * 3.05, 3.3 + Math.floor(i / 2) * 1.7, 2.9, 1.55, t, b, { fill: HEX.soft, titleSize: 14, bodySize: 12, pad: 0.16 }));
  card(pres, s, 6.85, 1.55, 5.88, 2.5, { fill: HEX.soft });
  text(s, "Seuil choisi sur la validation (max F1 phishing)", 7.05, 1.62, 5.5, 0.35, { fontSize: 14, bold: true, color: HEX.navy });
  MODELS.forEach((m, i) => {
    const y = 2.0 + i * 0.4;
    modelChip(pres, s, m, 7.05, y, 1.9, 0.34, 12);
    const v = D.thresholds[m];
    s.addShape(pres.shapes.RECTANGLE, { x: 9.1, y: y + 0.1, w: 2.8, h: 0.14, fill: { color: "E2E8F0" }, line: { type: "none" } });
    s.addShape(pres.shapes.OVAL, { x: 9.1 + 2.8 * v - 0.09, y: y + 0.08, w: 0.18, h: 0.18, fill: { color: MODEL[m].color }, line: { type: "none" } });
    text(s, fr(v), 12.0, y, 0.65, 0.34, { fontSize: 13, bold: true, align: "right", valign: "middle" });
  });
  text(s, "LR sous-confiante (0,187) ; LSTM poussé vers le haut par pos_weight (0,918).", 7.05, 3.68, 5.6, 0.3, { fontSize: 11, color: HEX.muted, italic: true });
  card(pres, s, 6.85, 4.2, 5.88, 2.45, { fill: HEX.white, line: HEX.line });
  text(s, "Mesurer l'incertitude", 7.05, 4.27, 5.5, 0.35, { fontSize: 14, bold: true, color: HEX.navy });
  text(s, [{ text: "5 graines (0-4) par réseau ; modèle déployé = graine 0, fixée à l'avance", options: { bullet: true, breakLine: true } },
    { text: "IC bootstrap à 95 % (2 000 tirages stratifiés)", options: { bullet: true, breakLine: true } },
    { text: "McNemar exact apparié + correction de Bonferroni (6 paires)", options: { bullet: true, breakLine: true } },
    { text: "5 autres splits groupés : sensibilité au découpage", options: { bullet: true, breakLine: true } },
    { text: "Courbes d'apprentissage : 5 fractions × 3 tirages", options: { bullet: true } }], 7.05, 4.65, 5.55, 1.95, { fontSize: 13, paraSpaceAfter: 4 });

  // ============================================================ 28. MÉTRIQUES
  deck.addSection("9 · Évaluation");
  s = deck.slide("metriques", "CONTENT", { kicker: "9 · ÉVALUATION ET COMPARAISON", title: "Avec 7,9 % de positifs, l'accuracy est trompeuse" });
  card(pres, s, 0.6, 1.55, 5.2, 5.1, { fill: HEX.navy });
  text(s, "Classifieur « toujours Legit »", 0.85, 1.68, 4.8, 0.4, { fontSize: 16, bold: true, color: "67E8F9" });
  text(s, "92,1 %", 0.85, 2.1, 4.8, 0.95, { fontSize: 60, bold: true, color: HEX.white });
  text(s, "d'accuracy sur le test interne (724 / 786)…", 0.85, 3.05, 4.8, 0.4, { fontSize: 15, color: "BFDBFE" });
  text(s, "… avec un rappel phishing de 0 % et un F1 nul.", 0.85, 3.45, 4.8, 0.4, { fontSize: 15, bold: true, color: "FDBA74" });
  confusion(pres, s, 1.0, 4.05, 1.05, { tn: 724, fp: 0, fn: 62, tp: 0 }, { fs: 18 });
  const mdefs = [["Précision", "VP / (VP + FP)", "Parmi les alertes, combien sont justes ?"], ["Rappel", "VP / (VP + FN)", "Parmi les smishing, combien sont détectés ?"],
    ["F1", "2PR / (P + R)", "Compromis, à un seuil donné"], ["Average Precision", "Σₙ (Rₙ − Rₙ₋₁) · Pₙ", "Aire sous la courbe PR, tous seuils confondus. Hasard = prévalence (0,079 interne ; 0,378 externe)"],
    ["ROC-AUC · balanced acc.", "(TPR + TNR) / 2", "Insensibles au déséquilibre : utiles mais optimistes"]];
  mdefs.forEach(([t, f, d], i) => {
    const y = 1.55 + i * 1.03;
    card(pres, s, 6.05, y, 6.68, 0.92, { fill: i === 3 ? HEX.ice : HEX.soft });
    text(s, t, 6.25, y + 0.08, 2.4, 0.38, { fontSize: 15, bold: true, color: i === 3 ? HEX.elec : HEX.navy });
    text(s, f, 6.25, y + 0.47, 2.4, 0.38, { fontSize: 13, color: HEX.ink, fontFace: "Courier New" });
    text(s, d, 8.75, y + 0.08, 3.85, 0.8, { fontSize: 12.5, valign: "middle" });
  });

  // ============================================================ 29. [A] RÉSULTATS INTERNES
  s = deck.slide("resultats_internes", "CONTENT", { kicker: "9 · ÉVALUATION ET COMPARAISON · TEST INTERNE", title: "Sur le test interne, les quatre modèles sont excellents" });
  s.addChart(pres.charts.BAR, MODELS.map(m => ({ name: MODEL[m].name, labels: ["F1 (seuil val.)", "Average Precision", "Rappel", "Précision"], values: [T[m].f1, T[m].average_precision, T[m].recall, T[m].precision] })),
    chartOpts({ x: 0.6, y: 1.5, w: 6.4, h: 4.25, barDir: "col", barGrouping: "clustered", chartColors: MODELS.map(m => MODEL[m].color), valAxisMinVal: 0.8, valAxisMaxVal: 1.0, valAxisLabelFormatCode: "0.00",
      showValue: true, dataLabelFormatCode: "0.00", dataLabelPosition: "outEnd", dataLabelFontSize: 9, showLegend: true, legendPos: "b", showTitle: true, title: "Test interne · 786 SMS · 62 smishing · moyenne sur 5 graines" }));
  s.addImage({ path: IMG + "pr_test_fr.png", x: 7.2, y: 1.5, w: 5.53, h: 4.15 });
  card(pres, s, 0.6, 5.9, 12.13, 0.78, { fill: HEX.legitL });
  text(s, [{ text: "Aucune différence significative : ", options: { bold: true, color: HEX.legit } }, { text: "LR F1 0,951 · MLP 0,920 · LSTM 0,911 · SimpleRNN 0,886. McNemar avec Bonferroni : p brut ≥ 0,146. Les IC à 95 % du F1 se recouvrent tous." }],
    0.8, 5.95, 11.8, 0.68, { fontSize: 14.5, valign: "middle" });
  text(s, "Courbes PR : modèles déployés (graine 0).", 7.2, 5.62, 5.5, 0.25, { fontSize: 10.5, italic: true, color: HEX.muted });

  // ============================================================ 30. ERREURS ET SIGNIFICATIVITÉ
  s = deck.slide("significativite", "CONTENT", { kicker: "9 · ÉVALUATION ET COMPARAISON · TEST INTERNE", title: "Quelques erreurs d'écart : impossible de départager" });
  MODELS.forEach((m, i) => {
    const d = dep("test", "val_opt", m), x = 0.6 + i * 3.07;
    modelChip(pres, s, m, x + 0.95, 1.5, 1.9, 0.36, 12);
    confusion(pres, s, x, 1.95, 0.95, d, { fs: 17 });
    text(s, `seuil ${fr(d.threshold)} · ${d.fp + d.fn} erreurs`, x + 0.95, 4.2, 1.95, 0.3, { fontSize: 11.5, color: HEX.muted, align: "center" });
  });
  // forest plot F1 CI
  card(pres, s, 0.6, 4.6, 7.4, 2.05, { fill: HEX.soft });
  text(s, "IC bootstrap à 95 % du F1 (modèles déployés)", 0.8, 4.66, 7, 0.32, { fontSize: 13.5, bold: true, color: HEX.navy });
  const x0 = 2.6, x1 = 7.7, lo = 0.8, hi = 1.0, px = v => x0 + (v - lo) / (hi - lo) * (x1 - x0);
  [0.8, 0.85, 0.9, 0.95, 1.0].forEach(v => { line(pres, s, px(v), 5.05, px(v), 6.3, "D5DEE9", 0.75); text(s, fr(v, 2), px(v) - 0.3, 6.3, 0.6, 0.25, { fontSize: 10, color: HEX.muted, align: "center" }); });
  MODELS.forEach((m, i) => {
    const c = D.ci[`${m}/test`].f1, y = 5.15 + i * 0.29;
    text(s, MODEL[m].short, 0.8, y - 0.06, 1.7, 0.26, { fontSize: 11.5, bold: true, color: MODEL[m].color });
    line(pres, s, px(c.ci95[0]), y + 0.07, px(c.ci95[1]), y + 0.07, MODEL[m].color, 3);
    s.addShape(pres.shapes.OVAL, { x: px(c.point) - 0.08, y: y - 0.01, w: 0.16, h: 0.16, fill: { color: MODEL[m].color }, line: { color: HEX.white, width: 1 } });
  });
  card(pres, s, 8.2, 4.6, 4.53, 2.05, { fill: HEX.navy });
  text(s, "McNemar (paires, test interne)", 8.4, 4.68, 4.2, 0.32, { fontSize: 13.5, bold: true, color: "67E8F9" });
  text(s, "Désaccords de 6 à 12 messages par paire. Exemple LR / SimpleRNN : 9 contre 3, p = 0,146 (Bonferroni : 0,876). Avec 62 positifs, le test manque de puissance.", 8.4, 5.05, 4.2, 1.1, { fontSize: 12.5, color: HEX.white });
  text(s, "Absence de différence ≠ équivalence démontrée.", 8.4, 6.2, 4.2, 0.35, { fontSize: 13, bold: true, color: "FDBA74" });

  // ============================================================ 32. [B] LA QUESTION
  deck.addSection("10 · Généralisation");
  s = deck.slide("question_externe", "SECTION", { kicker: "10 · APPLICATION RÉELLE ET GÉNÉRALISATION", title: "Et sur des SMS jamais vus, venus d'ailleurs ?", body: "Mêmes modèles, mêmes seuils, aucun réglage supplémentaire." });
  const tl = [["2011", "Corpus d'entraînement", "UK · Singapour · numéros surtaxés", HEX.elec], ["2014", "Négatifs externes", "Nigeria · ExAIS · 1 561 SMS reçus", HEX.legit], ["2022-23", "Positifs externes", "États-Unis · SmishTank · 950 smishing", HEX.phish]];
  line(pres, s, 1.0, 5.85, 12.3, 5.85, "3B5B8C", 2);
  tl.forEach(([y, t, d, c], i) => {
    const x = 1.0 + i * 4.1;
    s.addShape(pres.shapes.OVAL, { x: x + 0.05, y: 5.7, w: 0.3, h: 0.3, fill: { color: c }, line: { type: "none" } });
    text(s, y, x + 0.5, 5.48, 1.6, 0.45, { fontSize: 22, bold: true, color: c });
    text(s, t, x + 0.5, 5.95, 3.5, 0.35, { fontSize: 15, bold: true, color: HEX.white });
    text(s, d, x + 0.5, 6.3, 3.5, 0.35, { fontSize: 13, color: "BFDBFE" });
  });

  // ============================================================ 33. [C] LA CHUTE
  s = deck.slide("chute", "CONTENT", { kicker: "10 · APPLICATION RÉELLE ET GÉNÉRALISATION · TEST EXTERNE", title: "Tous les modèles s'effondrent : de 35 à 49 points d'AP perdus" });
  s.addChart(pres.charts.BAR, [
    { name: "AP test interne", labels: MODELS.map(m => MODEL[m].short), values: MODELS.map(m => T[m].average_precision) },
    { name: "AP test externe", labels: MODELS.map(m => MODEL[m].short), values: MODELS.map(m => X[m].average_precision) },
  ], chartOpts({ x: 0.6, y: 1.5, w: 6.4, h: 4.3, barDir: "col", barGrouping: "clustered", chartColors: [HEX.navy3, HEX.phish], valAxisMinVal: 0, valAxisMaxVal: 1.1, valAxisMajorUnit: 0.2, valAxisLabelFormatCode: "0.0",
    showValue: true, dataLabelFormatCode: "0.00", dataLabelPosition: "outEnd", showLegend: true, legendPos: "b", showTitle: true, title: "Average Precision · moyenne sur 5 graines", catAxisLabelFontSize: 14 }));
  s.addImage({ path: IMG + "pr_external_fr.png", x: 7.2, y: 1.5, w: 5.53, h: 4.15 });
  const drops = MODELS.map(m => Math.round((T[m].average_precision - X[m].average_precision) * 100));
  card(pres, s, 0.6, 5.9, 12.13, 0.78, { fill: HEX.phishL });
  text(s, [{ text: "Perte d'AP : ", options: { bold: true, color: HEX.phish } }, { text: `LR −${drops[0]} · MLP −${drops[1]} · SimpleRNN −${drops[2]} · LSTM −${drops[3]} points. ` },
    { text: "Au-dessus du hasard (prévalence), la LR passe de 0,98 à 0,19 de l'écart maximal possible." }], 0.8, 5.95, 11.8, 0.68, { fontSize: 14.5, valign: "middle" });
  text(s, "Courbes PR : modèles déployés (graine 0).", 7.2, 5.62, 5.5, 0.25, { fontSize: 10.5, italic: true, color: HEX.muted });

  // ============================================================ 34. [D] POURQUOI ?
  s = deck.slide("causes", "CONTENT", { kicker: "10 · APPLICATION RÉELLE ET GÉNÉRALISATION", title: "Pourquoi ? Un décalage de domaine sur cinq axes" });
  const causes = [["Temporel", "2011 → 2022-2023", "Le smishing a évolué : colis, banques, liens courts.", HEX.navy],
    ["Géographique", "UK / Singapour → USA / Nigeria", "Marques, devises, formats de numéros différents.", HEX.elec],
    ["Lexical", "OOV 8,5 % → 17,2 % / 22,1 %", "« package », « usps », « incomplete » : inconnus du vocabulaire.", HEX.rnn],
    ["URL et téléphones", "tél. 73,8 % → 9,2 % · URL 21,4 % → 84,5 %", "Le raccourci « numéro = arnaque » ne tient plus.", HEX.phish],
    ["Provenance des classes", "Positifs US, négatifs nigérians", "Le modèle peut séparer des sources ; ham ExAIS : 15,5 % de numéros.", HEX.red]];
  causes.forEach(([t, v, d, c], i) => {
    const y = 1.55 + i * 0.83;
    card(pres, s, 0.6, y, 7.6, 0.73, { fill: HEX.soft });
    circleNum(pres, s, i + 1, 0.75, y + 0.15, 0.43, c, HEX.white, 14);
    text(s, t, 1.35, y + 0.05, 2.3, 0.63, { fontSize: 15, bold: true, color: c, valign: "middle" });
    text(s, v, 3.6, y + 0.05, 2.4, 0.63, { fontSize: 12.5, bold: true, valign: "middle" });
    text(s, d, 6.0, y + 0.05, 2.1, 0.63, { fontSize: 11.5, valign: "middle", color: HEX.muted });
  });
  card(pres, s, 8.45, 1.55, 4.28, 2.55, { fill: HEX.navy });
  text(s, "Ce que ce test n'est pas", 8.65, 1.65, 3.9, 0.35, { fontSize: 15, bold: true, color: "67E8F9" });
  text(s, "Une estimation de la performance en production : il est composite (deux pays, deux époques) et sa prévalence (37,8 %) est arbitraire.", 8.65, 2.05, 3.95, 1.95, { fontSize: 13, color: HEX.white });
  card(pres, s, 8.45, 4.25, 4.28, 2.4, { fill: HEX.phishL });
  text(s, "Ce qu'il montre", 8.65, 4.35, 3.9, 0.35, { fontSize: 15, bold: true, color: HEX.phish });
  text(s, "Les scores internes de 0,93-0,99 d'AP mesurent la capacité à reconnaître le smishing de 2011, pas le smishing en général.", 8.65, 4.75, 3.95, 1.8, { fontSize: 13 });
  text(s, "Rappel SmishTank et fausses alertes ExAIS sont toujours rapportés séparément.", 0.6, 5.75, 7.6, 0.3, { fontSize: 12, italic: true, color: HEX.muted });

  // ============================================================ 35. OÙ ÉCHOUENT-ILS
  s = deck.slide("categories", "CONTENT", { kicker: "10 · APPLICATION RÉELLE ET GÉNÉRALISATION", title: "Où les modèles échouent : les arnaques conversationnelles" });
  const EB = D.external_breakdown.filter(r => r.threshold_rule === "val_opt");
  const cats = [["Account Alert", "Account Alert\n(275)"], ["Delivery", "Delivery\n(141)"], ["Prize/Contest", "Prize/Contest\n(53)"], ["Advertisement", "Advertisement\n(237)"], ["Finance/Crypto", "Finance/Crypto\n(60)"], ["Wrong Number/Romance Scam", "Wrong Number /\nRomance (65)"], ["has_url=0", "Sans URL\n(147)"]];
  const gv = (m, c) => EB.find(r => r.model === m && r.source === "smishtank_2024" && r.category === c).flag_rate_mean;
  s.addChart(pres.charts.BAR, MODELS.map(m => ({ name: MODEL[m].name, labels: cats.map(c => c[1]), values: cats.map(c => gv(m, c[0])) })),
    chartOpts({ x: 0.6, y: 1.5, w: 8.6, h: 5.1, barDir: "col", barGrouping: "clustered", chartColors: MODELS.map(m => MODEL[m].color), valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: "0%",
      showLegend: true, legendPos: "b", showTitle: true, title: "Rappel sur SmishTank par catégorie (seuil de validation, moyenne 5 graines)", catAxisLabelFontSize: 11 }));
  const fa = MODELS.map(m => EB.find(r => r.model === m && r.source === "exais_sms_2015" && r.category === "ham").flag_rate_mean);
  card(pres, s, 9.45, 1.55, 3.28, 2.55, { fill: HEX.redL });
  text(s, "Wrong Number / Romance", 9.65, 1.65, 2.95, 0.35, { fontSize: 14, bold: true, color: HEX.red });
  text(s, "6 % (LR) à 35 % (SimpleRNN) de rappel : ces arnaques conversationnelles n'existent pas dans le corpus d'entraînement.", 9.65, 2.05, 2.95, 1.95, { fontSize: 13 });
  card(pres, s, 9.45, 4.25, 3.28, 2.4, { fill: HEX.soft });
  text(s, "Fausses alertes ExAIS", 9.65, 4.35, 2.95, 0.35, { fontSize: 14, bold: true, color: HEX.navy });
  MODELS.forEach((m, i) => text(s, [{ text: MODEL[m].short + " : ", options: { bold: true, color: MODEL[m].color === HEX.lr ? HEX.navy : MODEL[m].color } }, { text: pct(fa[i]) }], 9.65, 4.78 + i * 0.4, 2.95, 0.36, { fontSize: 14 }));

  // ============================================================ 36. EFFET DU SEUIL (2 étapes)
  const z5 = dep("external", "0.5", "logreg"), zv = dep("external", "val_opt", "logreg");
  [[z5, "0,5"], [zv, "0,187"]].forEach(([d, lab], st) => {
    s = deck.slide("seuil", "CONTENT", { kicker: "10 · APPLICATION RÉELLE ET GÉNÉRALISATION", title: st === 0 ? "Effet du seuil : la LR au seuil 0,5 sur le test externe" : "Effet du seuil : la LR au seuil de validation 0,187", step: `${st + 1}/2` });
    // threshold scale
    text(s, "Seuil τ", 0.6, 1.6, 1.0, 0.35, { fontSize: 14, bold: true, color: HEX.navy });
    s.addShape(pres.shapes.RECTANGLE, { x: 1.6, y: 1.72, w: 10.5, h: 0.12, fill: { color: "E2E8F0" }, line: { type: "none" } });
    [0, 0.187, 0.5, 1].forEach(v => text(s, fr(v, v === 0.187 ? 3 : 1), 1.6 + 10.5 * v - 0.4, 1.9, 0.8, 0.28, { fontSize: 11, color: HEX.muted, align: "center" }));
    const tv = st === 0 ? 0.5 : 0.187;
    s.addShape(pres.shapes.OVAL, { x: 1.6 + 10.5 * tv - 0.16, y: 1.62, w: 0.32, h: 0.32, fill: { color: st === 0 ? HEX.navy : HEX.phish }, line: { color: HEX.white, width: 2 } });
    if (st === 1) { s.addShape(pres.shapes.OVAL, { x: 1.6 + 10.5 * 0.5 - 0.12, y: 1.66, w: 0.24, h: 0.24, fill: { color: "CBD5E1" }, line: { type: "none" } }); arrow(pres, s, 1.6 + 10.5 * 0.5 - 0.2, 1.78, 1.6 + 10.5 * 0.187 + 0.22, 1.78, HEX.phish, 2); }
    text(s, `Matrice de confusion externe (2 511 SMS), seuil ${lab}`, 0.6, 2.4, 5.6, 0.35, { fontSize: 14, bold: true, color: HEX.navy });
    confusion(pres, s, 0.6, 2.8, 1.65, d, { fs: 26 });
    const st3 = [["Rappel SmishTank", pct(d.recall), HEX.elec], ["Précision", pct(d.precision), HEX.navy], ["Fausses alertes ExAIS", pct(d.fpr), HEX.phish]];
    st3.forEach(([t, v, c], i) => { card(pres, s, 5.35, 2.45 + i * 1.12, 3.3, 1.0, { fill: HEX.soft }); text(s, v, 5.5, 2.48 + i * 1.12, 3.0, 0.55, { fontSize: 28, bold: true, color: c }); text(s, t, 5.5, 3.02 + i * 1.12, 3.0, 0.35, { fontSize: 13, color: HEX.muted }); });
    card(pres, s, 8.9, 2.45, 3.83, 3.25, { fill: st === 0 ? HEX.navy : HEX.phishL });
    if (st === 0) {
      text(s, "Constat", 9.1, 2.55, 3.5, 0.35, { fontSize: 15, bold: true, color: "67E8F9" });
      text(s, "La LR ne détecte que 48 smishing sur 950. Ses scores sont tassés vers le bas (L2, 7,9 % de positifs) : au seuil 0,5, elle ne dit presque jamais « phishing ». Même en interne, son F1 tombe à 0,819.", 9.1, 2.95, 3.5, 2.65, { fontSize: 13.5, color: HEX.white });
    } else {
      text(s, "Un compromis, pas un gain gratuit", 9.1, 2.55, 3.5, 0.6, { fontSize: 15, bold: true, color: HEX.phish });
      text(s, [{ text: `+${zv.tp - z5.tp} smishing détectés`, options: { bold: true, breakLine: true } }, { text: `mais +${zv.fp - z5.fp} fausses alertes : 1 SMS légitime sur 3 est signalé.`, options: { breakLine: true } }, { text: "Le seuil vient de la validation interne : il transfère mal hors distribution." }],
        9.1, 3.15, 3.5, 2.45, { fontSize: 13.5, paraSpaceAfter: 6 });
    }
    text(s, "Le choix du seuil et la calibration comptent autant que le modèle. Le test externe n'a jamais servi à fixer ce seuil.", 0.6, 6.4, 12.1, 0.35, { fontSize: 13, italic: true, color: HEX.muted });
  });

  // ============================================================ 37. CE QUI EST ROBUSTE
  s = deck.slide("robustesse", "CONTENT", { kicker: "10 · APPLICATION RÉELLE ET GÉNÉRALISATION", title: "Ce qui résiste au changement de split… et ce qui ne résiste pas" });
  const SR = D.split_robustness, main = { logreg: dep("external", "val_opt", "logreg").average_precision, mlp: dep("external", "val_opt", "mlp").average_precision, simplernn: dep("external", "val_opt", "simplernn").average_precision, lstm: dep("external", "val_opt", "lstm").average_precision };
  const labs = ["Principal", "Split 1", "Split 2", "Split 3", "Split 4", "Split 5"];
  s.addChart(pres.charts.LINE, MODELS.map(m => ({ name: MODEL[m].name, labels: labs, values: [main[m]].concat([1, 2, 3, 4, 5].map(k => SR.find(r => r.split_seed === k && r.model === m).external_ap)) })),
    chartOpts({ x: 0.6, y: 1.5, w: 7.4, h: 5.1, chartColors: MODELS.map(m => MODEL[m].color), lineSize: 3, lineDataSymbol: "circle", lineDataSymbolSize: 8, valAxisMinVal: 0.45, valAxisMaxVal: 0.62, valAxisLabelFormatCode: "0.00",
      showLegend: true, legendPos: "b", showTitle: true, title: "AP externe par split (graine 0)" }));
  card(pres, s, 8.25, 1.55, 4.48, 2.35, { fill: HEX.legitL });
  text(s, "Robuste", 8.45, 1.63, 4.1, 0.35, { fontSize: 16, bold: true, color: HEX.legit });
  text(s, "MLP > LR sur 6 splits sur 6 (+0,03 à +0,09 d'AP). Sur le split principal : 174 contre 82 désaccords, McNemar p < 10⁻⁶. La LR a l'AP externe la plus basse sur les 5 splits alternatifs.", 8.45, 2.03, 4.1, 1.8, { fontSize: 13 });
  card(pres, s, 8.25, 4.05, 4.48, 2.6, { fill: HEX.redL });
  text(s, "Pas robuste", 8.45, 4.13, 4.1, 0.35, { fontSize: 16, bold: true, color: HEX.red });
  text(s, "LSTM > SimpleRNN sur le split principal (p = 0,001), mais le SimpleRNN dépasse le LSTM sur 3 splits sur 5. Rappel externe du LSTM : ± 0,13 selon la graine. L'ordre entre réseaux dépend du découpage.", 8.45, 4.53, 4.1, 2.05, { fontSize: 13 });

  // ============================================================ 31. PERFORMANCE VS COÛT
  s = deck.slide("cout", "CONTENT", { kicker: "10 · APPLICATION RÉELLE ET GÉNÉRALISATION", title: "Performance contre complexité, en interne et en externe" });
  const C = D.complexity;
  const panel = (px0, title, key, ylo, yhi, fmt, getter) => {
    const W0 = 5.6, H0 = 3.9, py0 = 1.65;
    card(pres, s, px0, py0, W0, H0 + 0.75, { fill: HEX.soft });
    text(s, title, px0 + 0.2, py0 + 0.08, W0 - 0.4, 0.35, { fontSize: 14, bold: true, color: HEX.navy });
    const ax0 = px0 + 0.75, ax1 = px0 + W0 - 0.35, ay0 = py0 + H0 + 0.05, ay1 = py0 + 0.6;
    const X = v => ax0 + (Math.log10(v) - 4) / (7.6 - 4) * (ax1 - ax0), Y = v => ay0 - (v - ylo) / (yhi - ylo) * (ay0 - ay1);
    line(pres, s, ax0, ay0, ax1, ay0, HEX.muted, 1); line(pres, s, ax0, ay0, ax0, ay1, HEX.muted, 1);
    [1e4, 1e5, 1e6, 1e7].forEach(v => text(s, ["10⁴", "10⁵", "10⁶", "10⁷"][Math.log10(v) - 4], X(v) - 0.3, ay0 + 0.05, 0.6, 0.25, { fontSize: 10.5, color: HEX.muted, align: "center" }));
    const ticks = []; for (let v = ylo; v <= yhi + 1e-9; v += (yhi - ylo) / 4) ticks.push(v);
    ticks.forEach(v => { text(s, fmt(v), ax0 - 0.62, Y(v) - 0.13, 0.55, 0.26, { fontSize: 10.5, color: HEX.muted, align: "right" }); line(pres, s, ax0, Y(v), ax1, Y(v), "DCE3EC", 0.5); });
    text(s, "Paramètres (échelle log)", ax0, ay0 + 0.3, ax1 - ax0, 0.25, { fontSize: 10.5, color: HEX.muted, align: "center" });
    MODELS.forEach(m => {
      const v = getter(m), xx = X(C[m].n_params), yy = Y(v);
      s.addShape(pres.shapes.OVAL, { x: xx - 0.14, y: yy - 0.14, w: 0.28, h: 0.28, fill: { color: MODEL[m].color }, line: { color: HEX.white, width: 1.5 } });
      text(s, `${MODEL[m].short} ${fr(v)}`, xx + 0.18, yy - 0.16, 1.7, 0.3, { fontSize: 12, bold: true, color: MODEL[m].color === HEX.lr ? HEX.navy : MODEL[m].color });
    });
  };
  panel(0.6, "F1 sur le test interne (moyenne 5 graines)", "f1", 0.85, 1.0, v => fr(v, 2), m => T[m].f1);
  panel(6.43, "AP sur le test externe (moyenne 5 graines)", "ap", 0.45, 0.65, v => fr(v, 2), m => X[m].average_precision);
  text(s, "Entraînement : LR 0,5 s · SimpleRNN 11 s · LSTM 23 s · MLP 27 s. Latence pour 1 SMS : 0,15 à 3,3 ms, tous utilisables en temps réel. Le seul gain du MLP apparaît hors distribution.", 0.6, 6.45, 12.1, 0.45, { fontSize: 13, italic: true, color: HEX.muted });

  // ============================================================ 38. DÉMO STREAMLIT
  s = deck.slide("demo", "CONTENT", { kicker: "10 · APPLICATION RÉELLE ET GÉNÉRALISATION", title: "Démonstration : l'application Streamlit" });
  s.addImage({ path: IMG + "app_full.png", x: 0.6, y: 1.5, w: 7.2, h: 4.5 });
  s.addShape(pres.shapes.RECTANGLE, { x: 0.6, y: 1.5, w: 7.2, h: 4.5, fill: { type: "none" }, line: { color: HEX.line, width: 1 } });
  text(s, "Capture réelle · modèles déployés · seuils de validation · ../.venv/bin/streamlit run app/streamlit_app.py", 0.6, 6.05, 7.2, 0.3, { fontSize: 10.5, italic: true, color: HEX.muted });
  const sc = [["Arnaque au lot (style corpus)", [0.895, 1.0, 0.985, 1.0], "4 / 4 alertes", HEX.legit],
    ["Colis bloqué (smishing moderne)", [0.207, 0.987, 0.739, 0.566], "LSTM le laisse passer", HEX.phish],
    ["Alerte banque légitime (Nigeria)", [0.203, 0.977, 0.996, 0.006], "3 fausses alertes, LSTM correct", HEX.red],
    ["Légitime avec termes sensibles", [0.138, 0.031, 0.0, 0.0], "0 / 4 alerte, correct", HEX.legit]];
  const hdr = [{ text: "Exemple (synthétique)", options: { bold: true, color: HEX.white, fill: { color: HEX.navy } } }].concat(MODELS.map(m => ({ text: MODEL[m].short, options: { bold: true, color: HEX.white, fill: { color: MODEL[m].color }, align: "center" } })));
  const rowsT = [hdr];
  sc.forEach(([t, v]) => rowsT.push([{ text: t, options: { bold: true } }].concat(v.map((x, i) => ({ text: fr(x), options: { align: "center", bold: x >= D.thresholds[MODELS[i]], color: x >= D.thresholds[MODELS[i]] ? HEX.phish : HEX.legit } })))));
  s.addTable(rowsT, { x: 8.05, y: 1.5, w: 4.68, colW: [1.88, 0.7, 0.7, 0.7, 0.7], rowH: [0.38, 0.62, 0.62, 0.62, 0.62], fontSize: 11.5, border: { type: "solid", color: HEX.line, pt: 0.75 }, fill: { color: HEX.white }, valign: "middle" });
  text(s, "Score σ(z) ; orange = au-dessus du seuil de validation du modèle (alerte).", 8.05, 4.42, 4.68, 0.45, { fontSize: 11, italic: true, color: HEX.muted });
  card(pres, s, 8.05, 4.9, 4.68, 1.45, { fill: HEX.phishL });
  text(s, "Au seuil 0,5, « Colis bloqué » s'inverse : la LR (0,207) devient Légitime, le LSTM (0,566) devient Phishing. Le seuil change la décision.", 8.2, 4.95, 4.4, 1.35, { fontSize: 12.5, valign: "middle" });

  // ============================================================ 39. LIMITES
  s = deck.slide("limites", "CONTENT", { kicker: "10 · APPLICATION RÉELLE ET GÉNÉRALISATION", title: "Limites et menaces à la validité" });
  const lim = [["Petit test interne", "62 positifs : IC du F1 larges (≈ 0,08), McNemar peu puissant.", HEX.navy],
    ["Corpus ancien et étroit", "412 smishing, dont 219 de 2011 ; smishing britannique à numéro surtaxé.", HEX.navy],
    ["Test externe composite", "Positifs US 2022-23, négatifs Nigeria 2014-15 ; prévalence 37,8 % arbitraire.", HEX.phish],
    ["Biais géographiques et temporels", "Les modèles peuvent apprendre la source plutôt que l'intention frauduleuse.", HEX.phish],
    ["Complexité du MLP", "18,9 M paramètres, 72,8 Mo pour un gain externe de +0,03 à +0,09 d'AP.", HEX.mlp],
    ["Généralisation insuffisante", "AP externe ≤ 0,61 ; seuil mal transféré ; anglais et SMS uniquement ; 40 cas synthétiques seulement.", HEX.red]];
  lim.forEach(([t, b, c], i) => {
    const x = 0.6 + (i % 3) * 4.07, y = 1.55 + Math.floor(i / 3) * 2.3;
    card(pres, s, x, y, 3.92, 2.1, { fill: HEX.soft });
    circleNum(pres, s, i + 1, x + 0.2, y + 0.2, 0.5, c, HEX.white, 16);
    text(s, t, x + 0.85, y + 0.2, 2.9, 0.55, { fontSize: 16, bold: true, color: HEX.navy, valign: "middle" });
    text(s, b, x + 0.2, y + 0.9, 3.55, 1.1, { fontSize: 13.5 });
  });
  text(s, "Labels : la frontière spam / smishing dépend des annotateurs (37 conflits). Ce n'est pas un système de sécurité : il ne bloque rien.", 0.6, 6.32, 12.1, 0.35, { fontSize: 12.5, italic: true, color: HEX.muted });

  // ============================================================ 40. RECOMMANDATIONS & CONCLUSION
  s = deck.slide("conclusion", "CONTENT", { kicker: "CONCLUSION", title: "Pas de vainqueur universel : un modèle par scénario" });
  const rec = [["Déploiement léger et explicable", "logreg", "LR + seuil de validation (0,187) : 37 k paramètres, 0,5 s, explication xⱼ·wⱼ."],
    ["Smishing récent, hors distribution", "mlp", "MLP en second avis : meilleure AP externe sur 6 splits / 6."],
    ["Limiter les fausses alertes", "lstm", "LSTM : 19,7 % de fausses alertes ExAIS, mais instable selon la graine et le split."],
    ["Peu de données annotées", "logreg", "LR : sature dès 25 % du train ; les réseaux ont besoin de tout."]];
  rec.forEach(([sc2, m, d], i) => {
    const y = 1.55 + i * 0.95;
    card(pres, s, 0.6, y, 7.4, 0.83, { fill: HEX.soft });
    text(s, sc2, 0.8, y + 0.05, 2.55, 0.73, { fontSize: 14, bold: true, color: HEX.navy, valign: "middle" });
    modelChip(pres, s, m, 3.4, y + 0.23, 1.45, 0.38, 12);
    text(s, d, 5.0, y + 0.05, 2.9, 0.73, { fontSize: 12, valign: "middle" });
  });
  card(pres, s, 0.6, 5.4, 7.4, 1.25, { fill: HEX.redL });
  text(s, [{ text: "Arnaques conversationnelles (wrong number, romance) : ", options: { bold: true, color: HEX.red } }, { text: "aucun modèle fiable (rappel ≤ 35 %). La réponse est la collecte de données, pas l'architecture." }], 0.8, 5.45, 7.0, 1.15, { fontSize: 13.5, valign: "middle" });
  card(pres, s, 8.25, 1.55, 4.48, 5.1, { fill: HEX.navy });
  text(s, "Réponse à la question", 8.45, 1.65, 4.1, 0.38, { fontSize: 16, bold: true, color: "67E8F9" });
  text(s, [{ text: "En distribution : ", options: { bold: true, color: HEX.white } }, { text: "non-linéarité et séquence n'apportent rien de mesurable.", options: { color: "BFDBFE", breakLine: true } },
    { text: "Hors distribution : ", options: { bold: true, color: HEX.white } }, { text: "le MLP aide un peu (+0,03 à +0,09 d'AP), mais tous perdent 35 à 49 points.", options: { color: "BFDBFE", breakLine: true } },
    { text: "Le facteur limitant : ", options: { bold: true, color: "FDBA74" } }, { text: "la donnée, pas l'architecture.", options: { color: "FDBA74", bold: true, breakLine: true } },
    { text: "Suite : ", options: { bold: true, color: HEX.white } }, { text: "données récentes et multi-sources, recalibrage du seuil, réentraînement régulier, puis transformers fine-tunés.", options: { color: "BFDBFE" } }],
    8.45, 2.1, 4.1, 4.45, { fontSize: 14, paraSpaceAfter: 10 });

  // ============================================================ 41. QUESTIONS
  s = deck.slide("questions", "TITLE_DARK", { title: "Merci. Questions ?", body: "Des performances internes élevées ne garantissent pas la généralisation. Le modèle le plus complexe n'est pas nécessairement le plus adapté." });
  text(s, "Annexes techniques à la suite : paramètres, tenseurs, formules, statistiques, 6 splits, erreurs, références.", 0.8, 5.7, 11, 0.4, { fontSize: 14, color: "93A9C9" });
}

const notes = {
  protocole: { time: "20 s", say: "Le protocole repose sur quatre partitions aux rôles stricts. Le train sert à apprendre, y compris le vocabulaire et le TF-IDF. La validation sert à tout sélectionner : hyperparamètres, époque d'arrêt, seuil. Le test interne est lu une seule fois. Et le test externe ne sert qu'à mesurer la généralisation. Contre la fuite de données : groupes de quasi-doublons, split stratifié et groupé, et des tests automatiques qui vérifient qu'aucun texte n'est partagé.", numbers: "70/15/15 ; StratifiedGroupKFold 20 plis → 14/3/3 ; graine 42 ; 141 groupes.", args: "Toute décision prise sur le test rendrait son score optimiste ; c'est pourquoi la règle de sélection a été corrigée et documentée avant de lire le test.", transition: "Comment les modèles ont-ils été entraînés et sélectionnés ?", objections: "« Comment évitez-vous les doublons entre partitions ? » — Doublons exacts retirés, quasi-doublons (cos ≥ 0,9 sur n-grammes de caractères 3-5) regroupés en composantes connexes, et chaque groupe affecté à un seul split ; test_data_integrity.py le vérifie." },
  entrainement: { time: "20 s", say: "Tous les modèles minimisent l'entropie croisée binaire. Le LSTM a retenu une pondération des positifs de 11,7 ; les autres non. Les réseaux utilisent Adam avec un early stopping sur l'AP de validation. La recherche d'hyperparamètres est faite uniquement sur la validation. Le seuil de chaque modèle maximise le F1 sur la validation : 0,187 pour la LR, 0,918 pour le LSTM. Et pour l'incertitude : 5 graines, bootstrap, McNemar et 5 autres découpages.", numbers: "Seuils 0,187 / 0,493 / 0,417 / 0,918 ; recherche 42 / 16 / 16 / 16 ; patience 6 ; Adam 10⁻³.", args: "La graine déployée (0) est fixée à l'avance : on ne choisit pas la meilleure graine. La règle de sélection v1 a été corrigée (départage par log-loss) car elle choisissait une LR avec F1 = 0 au seuil 0,5.", transition: "Avant les résultats, une question de métrique.", objections: "« Pourquoi le seuil 0,187 ? » — La régularisation L2 et 7,9 % de positifs tassent les scores de la LR vers le bas ; le seuil qui maximise le F1 de validation compense, sans toucher au test." },
  metriques: { time: "20 s", say: "Avec 7,9 % de positifs, un classifieur qui répond toujours « légitime » obtient 92,1 % d'accuracy… et ne détecte aucun smishing. L'accuracy ne sert donc à rien ici. On utilise la précision, le rappel, le F1 à un seuil donné, et surtout l'Average Precision, l'aire sous la courbe précision-rappel, qui ne dépend pas du seuil. Attention : l'AP d'un modèle aléatoire vaut la prévalence : 0,079 en interne, 0,378 en externe.", numbers: "724 / 786 = 92,1 % ; AP hasard 0,079 / 0,378.", args: "AP ≠ F1 ≠ accuracy : l'AP résume le classement sur tous les seuils ; le F1 juge une décision à un seuil ; l'accuracy est dominée par la classe majoritaire.", transition: "Voyons les résultats sur le test interne.", objections: "« Pourquoi pas la ROC-AUC ? » — Elle est rapportée, mais avec beaucoup de négatifs elle reste élevée même quand la précision est faible ; l'AP est plus informative sur la classe rare." },
  resultats_internes: { time: "25 s", say: "Sur le test interne, les quatre modèles sont excellents. La régression logistique a le meilleur F1, 0,951, et la meilleure AP. Le MLP, le LSTM et le SimpleRNN suivent de près. Mais aucune différence n'est significative : les intervalles de confiance se recouvrent et le test de McNemar ne trouve rien. À ce stade, la conclusion serait : la complexité n'apporte rien.", numbers: "F1 : LR 0,951 · MLP 0,920 · LSTM 0,911 · SimpleRNN 0,886 ; AP : 0,986 / 0,978 / 0,931 / 0,931.", args: "Le corpus est presque linéairement séparable par des indices lexicaux ; la non-linéarité et l'ordre des mots n'ont rien à exploiter de plus. Confirmé sur 5 autres splits (F1 de 0,955 à 0,961 pour LR, MLP, LSTM).", transition: "Regardons les erreurs de plus près.", objections: "« La LR est-elle meilleure ? » — Non : on ne peut pas le conclure. Elle est au moins aussi bonne, pour un coût bien plus faible." },
  significativite: { time: "20 s", say: "Les matrices de confusion montrent que les modèles ne diffèrent que de quelques erreurs : de 6 à 12 messages. Les intervalles de confiance du F1 se chevauchent tous. Et attention à l'interprétation : l'absence de différence significative ne prouve pas que les modèles sont équivalents. Avec 62 positifs, le test n'a simplement pas assez de puissance.", numbers: "Erreurs : LR 6 · MLP 9 · SimpleRNN 12 · LSTM 8 ; IC F1 LR [0,909 ; 0,984] ; LR vs SimpleRNN 9 contre 3, p = 0,146.", args: "Pour conclure à l'équivalence, il faudrait un test d'équivalence (TOST) avec une marge définie à l'avance, et plus de positifs.", transition: "Si les modèles sont si proches en interne, que se passe-t-il sur des données venues d'ailleurs ?", objections: "« Comment interpréter un p non significatif ? » — Comme une absence de preuve d'une différence, pas comme une preuve d'égalité ; la puissance dépend du nombre de désaccords, ici très faible." },
  cout: { time: "10 s", say: "Mettons tout cela en regard du coût. À gauche, le F1 interne en fonction du nombre de paramètres, en échelle logarithmique : le modèle le plus simple est en haut. À droite, l'AP externe : là, le MLP, le plus gros, passe devant. C'est le seul endroit où la complexité paie, et le gain est modeste. Tous les modèles restent utilisables en temps réel.", numbers: "36 812 → 18,9 M paramètres ; 0,5 s → 27 s ; latence 0,15-3,3 ms.", args: "Le compromis performance/complexité dépend de la distribution d'évaluation : c'est le cœur de la suite.", transition: "Voyons à quoi cela ressemble dans l'application.", objections: "« 18,9 M paramètres pour +0,03 à +0,09 d'AP, est-ce rentable ? » — En production légère, non : la LR reste préférable ; le MLP se justifie en second avis." },
  question_externe: { time: "10 s", say: "Jusqu'ici, tout est dans le même corpus. Maintenant, la vraie question : que se passe-t-il sur des SMS jamais vus, venus d'autres pays et d'autres époques ? Mêmes modèles, mêmes seuils, aucun réglage.", numbers: "2011 → 2014 → 2022-2023.", args: "Le test externe ne sert qu'une fois : c'est ce qui le rend crédible.", transition: "Voici le résultat.", objections: "—" },
  chute: { time: "30 s", say: "Tous les modèles s'effondrent. L'AP perd entre 35 et 49 points. La régression logistique, qui était la meilleure en interne, devient la moins bonne : de 0,99 à 0,50. Le MLP résiste le mieux, à 0,60. Et rappelons que le hasard vaut 0,378 ici : au-dessus du hasard, il ne reste qu'une petite partie de la performance. Les courbes précision-rappel, à droite, restent presque plates autour de 0,6.", numbers: "AP : LR 0,986 → 0,498 (−49) · MLP 0,978 → 0,598 (−38) · SimpleRNN 0,931 → 0,504 (−43) · LSTM 0,931 → 0,578 (−35).", args: "Le classement des modèles s'inverse entre interne et externe : une sélection sur le seul test interne aurait choisi le modèle qui généralise le moins bien.", transition: "Pourquoi une telle chute ?", objections: "« Comparer des AP à prévalences différentes est-il valide ? » — Avec prudence : c'est pourquoi je rapporte aussi la prévalence (hasard) et l'écart normalisé au-dessus du hasard, ainsi que le rappel et les fausses alertes séparément." },
  causes: { time: "25 s", say: "La chute s'explique par un décalage de domaine sur cinq axes. Temporel : de 2011 à 2023, le smishing a changé. Géographique : d'autres marques, d'autres devises. Lexical : deux fois plus de mots inconnus. URL et téléphones : le raccourci « numéro = arnaque » ne tient plus. Et provenance : positifs américains, négatifs nigérians, donc le modèle peut séparer des sources. Ce test n'est pas une estimation de production ; il montre que nos scores internes mesuraient surtout la reconnaissance du smishing de 2011.", numbers: "OOV 8,5 → 17,2 / 22,1 % ; tél. 73,8 → 9,2 % ; URL 21,4 → 84,5 % ; ham ExAIS 15,5 % de numéros.", args: "Ces décalages ont été mesurés dans l'EDA avant tout modèle : l'explication n'est pas construite a posteriori.", transition: "Où, précisément, les modèles échouent-ils ?", objections: "« Qu'est-ce que le domain shift ? » — Un changement de la distribution des données entre entraînement et usage : P(x) change (covariate shift : vocabulaire, URL) et la relation entre indices et classe peut changer aussi (numéro ≠ arnaque au Nigeria)." },
  categories: { time: "20 s", say: "Par catégorie, les alertes de compte et les colis sont bien détectés par la LR et le MLP, autour de 80 à 90 %. Mais les arnaques conversationnelles, « wrong number » ou romance, passent presque toutes : 6 % de rappel pour la LR. Ce type d'arnaque n'existe pas dans le corpus. Côté fausses alertes, la LR signale 32 % des SMS légitimes nigérians, le LSTM 20 %.", numbers: "Account Alert 0,92 (LR, MLP) ; Wrong Number 0,06-0,35 ; fausses alertes 32,2 / 26,9 / 25,2 / 19,7 %.", args: "C'est la seule catégorie où un modèle séquentiel (SimpleRNN) fait mieux que les modèles TF-IDF, mais avec un rappel de 0,35 seulement.", transition: "Et un facteur souvent oublié : le seuil.", objections: "« Les catégories sont-elles fiables ? » — Elles viennent de SmishTank ; certaines ont peu d'exemples (Loans/Credit : 4), elles ne sont donc pas affichées." },
  seuil: { time: "30 s (2 clics)", say: "Au seuil standard de 0,5, la régression logistique ne détecte que 5 % des smishing externes : 48 sur 950. Ses scores sont tassés vers le bas. Clic. Au seuil de validation, 0,187, le rappel monte à 70 %. Mais ce n'est pas gratuit : les fausses alertes passent de 9 % à 32 % ; un SMS légitime sur trois est signalé. La précision monte aussi, de 25 % à 57 %, parce que presque tout ce qui était signalé à 0,5 était faux. Le seuil compte autant que le modèle.", numbers: "Seuil 0,5 : VP 48, FP 147, rappel 5,1 %, précision 24,6 %, FPR 9,4 %. Seuil 0,187 : VP 670, FP 502, rappel 70,5 %, précision 57,2 %, FPR 32,2 %.", args: "Le seuil vient de la validation interne ; il transfère mal hors distribution, comme le montre la variabilité du rappel externe entre splits (jusqu'à ± 0,17).", transition: "Quels résultats survivent quand on change le découpage des données ?", objections: "« Pourquoi ne pas choisir le seuil sur l'externe ? » — Ce serait de la fuite : le test externe ne mesurerait plus la généralisation. En production, on recalibrerait sur un échantillon récent annoté, distinct du test." },
  robustesse: { time: "20 s", say: "On a répété tout le protocole sur cinq autres découpages. Un résultat tient : le MLP a une meilleure AP externe que la LR sur les six splits, de 3 à 9 points. Un autre ne tient pas : le LSTM bat le SimpleRNN sur le split principal, mais pas sur trois des cinq autres. Je ne conclus donc pas que les portes généralisent mieux.", numbers: "MLP − LR : +0,03 à +0,09 (6/6) ; McNemar principal p < 10⁻⁶ ; SimpleRNN > LSTM sur 3/5 splits.", args: "Rapporter ce qui ne se réplique pas est aussi important que rapporter ce qui se réplique.", transition: "Que vaut ce gain face au coût des modèles ?", objections: "« Comment interpréter les tests statistiques ici ? » — McNemar compare des désaccords appariés sur les mêmes messages ; Bonferroni corrige les 6 comparaisons. Significatif sur un split ne suffit pas : la réplication sur 6 splits est l'argument le plus fort." },
  demo: { time: "25 s", say: "Voici l'application Streamlit, capture réelle avec les modèles déployés. L'arnaque au lot, de style corpus, est détectée par les quatre modèles. Le colis bloqué, smishing moderne, divise les modèles : le LSTM le laisse passer. L'alerte bancaire légitime déclenche trois fausses alertes. Et si l'on passe au seuil 0,5, le colis bloqué change de décision pour la LR et le LSTM. L'application affiche aussi ses limites : elle ne bloque rien.", numbers: "Arnaque 4/4 ; Colis 3/4 (LSTM 0,566 < 0,918) ; Banque légitime 3 fausses alertes (LSTM 0,006).", args: "Une démo qui montre aussi les erreurs est plus honnête et illustre directement les résultats externes.", transition: "Résumons les limites.", objections: "« Le modèle est-il applicable en production ? » — Pas en l'état : AP externe ≤ 0,61 et un tiers de fausses alertes. Il faudrait des données récentes et locales, un recalibrage du seuil, une surveillance de la dérive et un humain dans la boucle." },
  limites: { time: "20 s", say: "Les limites principales : un petit test interne, 62 positifs ; un corpus ancien ; un test externe composite et une prévalence arbitraire ; des biais géographiques et temporels ; un MLP très coûteux pour un gain modeste ; et une généralisation insuffisante. J'ajoute que l'étude ne couvre que des SMS en anglais.", numbers: "62 positifs ; 219 / 412 de 2011 ; prévalence externe 37,8 % ; AP externe ≤ 0,61.", args: "Menaces à la validité classées : interne (taille, recherche limitée), externe (composite), de construit (labels spam/smishing).", transition: "Pour conclure.", objections: "« Vos conclusions tiennent-elles avec si peu de positifs ? » — Les conclusions internes sont prudentes (pas de différence démontrée) ; la conclusion externe principale (MLP > LR) est répliquée sur 6 splits." },
  conclusion: { time: "30 s", say: "Il n'y a pas de vainqueur universel. Pour un déploiement léger et explicable, la LR avec son seuil de validation. Pour du smishing récent, le MLP en second avis. Pour limiter les fausses alertes, le LSTM, avec prudence. Avec peu de données, la LR. Et pour les arnaques conversationnelles, aucun modèle n'est fiable. Réponse à la question : en distribution, la complexité n'apporte rien ; hors distribution, le MLP aide un peu, mais tous s'effondrent. Le facteur limitant, c'est la donnée, pas l'architecture.", numbers: "MLP +0,03 à +0,09 d'AP externe ; perte 35-49 points ; LR 37 k paramètres.", args: "Des performances internes élevées ne garantissent pas la généralisation ; le modèle le plus complexe n'est pas nécessairement le plus adapté.", transition: "Merci, je suis prêt pour vos questions.", objections: "« Alors à quoi bon les réseaux ? » — Ils deviennent utiles avec assez de données et hors distribution ; le MLP est le seul gain robuste. Mais l'effort suivant doit porter sur les données." },
  questions: { time: "5 s", say: "Merci pour votre attention. Je suis prêt pour vos questions ; des annexes techniques détaillent les calculs.", numbers: "—", args: "—", transition: "Annexes si besoin.", objections: "Voir Questions_Reponses_Jury.md." },
};

module.exports = { build, notes };
