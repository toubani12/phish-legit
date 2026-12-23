// Sections 4-7 : prétraitement, représentation, choix des modèles, architectures
const L = require("./lib");
const { HEX, MODEL, MODELS, fr, pct, int, card, text, titledCard, pill, circleNum, arrow, line, stat, chartOpts, modelChip } = L;
const MONO = "Courier New";

function runs(segs, base = {}) {
  return segs.map(([t, c, extra]) => ({ text: t, options: Object.assign({ fontFace: MONO, color: c || HEX.ink, bold: !!c }, base, extra || {}) }));
}

function build(deck, D, FX) {
  const pres = deck.pres;
  const LR = FX.models.logreg, MLPx = FX.models.mlp, RNN = FX.models.simplernn, LSTM = FX.models.lstm;
  let s;

  // ============================================================ 15. PIPELINE (2 étapes)
  deck.addSection("4 · Prétraitement");
  const stages = [
    ["0", "SMS brut", "synthétique", HEX.muted, runs([["⇥", HEX.red], ["WINNER!! Your bank acc0unt is on hold "], ["&amp;", HEX.red], [" a £900 refund awaits. Call "], ["09061701461", HEX.phish], [" or visit www.secure-refund.top/verify , reply PIN: "], ["4821", HEX.phish]])],
    ["1", "clean_text", "HTML · NFKC · contrôle · espaces", HEX.navy, runs([["WINNER!! Your bank acc0unt is on hold "], ["&", HEX.legit], [" a £900 refund awaits. Call 09061701461 or visit www.secure-refund.top/verify , reply PIN: 4821"]])],
    ["2", "mask_pii", "téléphones · e-mails · secrets", HEX.navy3, runs([["WINNER!! Your bank acc0unt is on hold & a £900 refund awaits. Call "], ["<phone>", HEX.elec], [" or visit www.secure-refund.top/verify , reply PIN: "], ["<secret>", HEX.elec]])],
    ["3", "normalize", "minuscules · <url> · <num>", HEX.elec, runs([["winner!! your bank acc0unt is on hold & a £ "], ["<num>", HEX.rnn], [" refund awaits. call <phone> or visit "], ["<url>", HEX.rnn], [" , reply pin: <secret>"]])],
  ];
  const tokens = FX.pipeline_example.tokens;
  for (let st = 1; st <= 2; st++) {
    s = deck.slide("pipeline", "CONTENT", { kicker: "4 · PRÉTRAITEMENT NLP", title: "Le parcours d'un message dans le pipeline", step: `${st}/2` });
    const nShow = st === 1 ? 3 : 4;
    stages.forEach(([n, t, sub, c, r], i) => {
      const y = 1.55 + i * 0.98;
      if (i >= nShow) { card(pres, s, 0.6, y, 12.13, 0.85, { fill: HEX.white, line: "E2E8F0" }); return; }
      card(pres, s, 0.6, y, 2.75, 0.85, { fill: c });
      text(s, `${n} · ${t}`, 0.75, y + 0.08, 2.5, 0.38, { fontSize: 16, bold: true, color: HEX.white });
      text(s, sub, 0.75, y + 0.45, 2.5, 0.35, { fontSize: 11.5, color: "DBEAFE" });
      card(pres, s, 3.45, y, 9.28, 0.85, { fill: HEX.soft });
      text(s, r, 3.6, y + 0.05, 9.0, 0.75, { fontSize: 12.5, valign: "middle" });
      if (i > 0) arrow(pres, s, 1.97, y - 0.13, 1.97, y - 0.01, HEX.muted, 1.5);
    });
    const y4 = 1.55 + 4 * 0.98;
    if (st === 1) {
      card(pres, s, 0.6, y4, 12.13, 1.05, { fill: HEX.white, line: "E2E8F0" });
      text(s, "Les artefacts (tabulation OCR, entités HTML) disparaissent ; les données personnelles sont masquées pour toutes les sources de la même façon.", 0.6, 6.55, 12.1, 0.35, { fontSize: 12.5, italic: true, color: HEX.muted });
    } else {
      card(pres, s, 0.6, y4, 2.75, 1.05, { fill: HEX.cyan });
      text(s, "4 · tokenize", 0.75, y4 + 0.08, 2.5, 0.38, { fontSize: 16, bold: true, color: HEX.white });
      text(s, `regex commune · ${tokens.length} tokens`, 0.75, y4 + 0.48, 2.5, 0.4, { fontSize: 11.5, color: HEX.white });
      let x = 3.45, y = y4 + 0.03;
      tokens.forEach((t) => {
        const w = Math.max(0.3, 0.09 * t.length + 0.18);
        if (x + w > 12.73) { x = 3.45; y += 0.5; }
        const special = t.startsWith("<"), keep = t === "acc0unt" || t === "!" || t === "£";
        pill(pres, s, t, x, y, w, 0.4, special ? HEX.ice : keep ? HEX.phishL : HEX.soft2, special ? HEX.elec : keep ? HEX.phish : HEX.ink, 11, special || keep);
        x += w + 0.06;
      });
      text(s, [{ text: "Préservé : ", options: { bold: true, color: HEX.navy } }, { text: "« ! », « £ », « acc0unt » (char n-grams), négations ; pas de stop words ni de stemming. " }, { text: "Déduplication et regroupement : ", options: { bold: true, color: HEX.navy } }, { text: "sur le texte normalisé, avant le split." }],
        0.6, 6.55, 12.1, 0.42, { fontSize: 12.5, color: HEX.ink });
    }
  }

  // ============================================================ 16. TF-IDF
  deck.addSection("5 · Représentation");
  s = deck.slide("tfidf", "CONTENT", { kicker: "5 · REPRÉSENTATION TEXTUELLE · BRANCHE A (LR, MLP)", title: "Du texte à un vecteur TF-IDF de 36 811 dimensions" });
  card(pres, s, 0.6, 1.55, 3.2, 2.2, { fill: HEX.soft });
  text(s, "Texte normalisé", 0.78, 1.65, 2.9, 0.35, { fontSize: 15, bold: true, color: HEX.navy });
  text(s, "« urgent! you have won a guaranteed £ <num> cash prize. to claim call <phone> now… »", 0.78, 2.05, 2.9, 1.6, { fontSize: 13, fontFace: MONO });
  arrow(pres, s, 3.85, 2.25, 4.35, 1.95, HEX.elec, 2); arrow(pres, s, 3.85, 3.05, 4.35, 3.35, HEX.elec, 2);
  titledCard(pres, s, 4.4, 1.55, 3.6, 1.0, "Mots 1-2 grammes", `${int(LR.word_features)} features · « claim », « call <phone> »`, { fill: HEX.ice, titleSize: 14, bodySize: 12.5, pad: 0.15 });
  titledCard(pres, s, 4.4, 2.75, 3.6, 1.0, "Caractères 2-5 (char_wb)", `${int(LR.char_features)} features · « acc0 », « ypa1 »`, { fill: HEX.ice, titleSize: 14, bodySize: 12.5, pad: 0.15 });
  arrow(pres, s, 8.05, 2.05, 8.55, 2.55, HEX.elec, 2); arrow(pres, s, 8.05, 3.25, 8.55, 2.75, HEX.elec, 2);
  card(pres, s, 8.6, 1.55, 4.13, 2.2, { fill: HEX.navy });
  text(s, "x ∈ ℝ^36 811", 8.8, 1.65, 3.8, 0.55, { fontSize: 24, bold: true, color: HEX.white });
  text(s, "Vecteur creux : 310 valeurs non nulles pour ce SMS (0,84 %)", 8.8, 2.2, 3.8, 0.6, { fontSize: 13, color: "BFDBFE" });
  // sparse vector illustration
  for (let i = 0; i < 34; i++) {
    const hot = [3, 9, 10, 17, 25, 30].includes(i);
    s.addShape(pres.shapes.RECTANGLE, { x: 8.8 + i * 0.112, y: 2.95, w: 0.1, h: 0.5, fill: { color: hot ? HEX.cyan : HEX.navy3 }, line: { type: "none" } });
  }
  text(s, "→ LR et MLP (même vectoriseur)", 8.8, 3.45, 3.8, 0.3, { fontSize: 12, color: "67E8F9" });
  // formula
  card(pres, s, 0.6, 4.0, 6.0, 2.65, { fill: HEX.soft });
  text(s, "Formules (scikit-learn, sublinear_tf)", 0.8, 4.1, 5.6, 0.35, { fontSize: 15, bold: true, color: HEX.navy });
  text(s, [
    { text: "tf′(t, d) = 1 + ln tf(t, d)", options: { breakLine: true, fontFace: MONO, bold: true } },
    { text: "idf(t) = ln[(1 + N) / (1 + df(t))] + 1", options: { breakLine: true, fontFace: MONO, bold: true } },
    { text: "xₜ = tf′(t, d) · idf(t), puis ‖x‖₂ = 1 par bloc", options: { breakLine: true, fontFace: MONO, bold: true } },
    { text: "N = 3 667 SMS du train · min_df = 2 : un n-gramme vu dans un seul SMS est ignoré." },
  ], 0.8, 4.55, 5.65, 2.0, { fontSize: 13.5, paraSpaceAfter: 8 });
  // real feature values
  card(pres, s, 6.85, 4.0, 5.88, 2.65, { fill: HEX.white, line: HEX.line });
  text(s, "Valeurs réelles pour « Arnaque au lot » (extrait)", 7.05, 4.1, 5.5, 0.35, { fontSize: 15, bold: true, color: HEX.navy });
  const top = LR.examples.arnaque_lot.top.slice(0, 6);
  const rows = [[{ text: "feature", options: { bold: true, color: HEX.muted } }, { text: "xⱼ (TF-IDF)", options: { bold: true, color: HEX.muted, align: "right" } }]]
    .concat(top.map(t => [{ text: t[0].replace("word:", "mot : "), options: { fontFace: MONO } }, { text: fr(t[1]), options: { align: "right" } }]));
  s.addTable(rows, { x: 7.05, y: 4.5, w: 5.45, colW: [3.6, 1.85], rowH: 0.29, fontSize: 12.5, color: HEX.ink, border: { type: "none" }, fill: { color: HEX.white } });
  text(s, "Ajusté sur le train seul · les char n-grams captent fautes et substitutions (acc0unt, paypa1).", 0.6, 6.72, 12.1, 0.28, { fontSize: 11.5, italic: true, color: HEX.muted });

  // ============================================================ 17. TOKENS → IDS → EMBEDDINGS (2 étapes)
  const ex = LSTM.examples.colis_bloque;
  for (let st = 1; st <= 2; st++) {
    s = deck.slide("embedding", "CONTENT", { kicker: "5 · REPRÉSENTATION TEXTUELLE · BRANCHE B (SIMPLERNN, LSTM)", title: "Des tokens aux indices, puis aux embeddings", step: `${st}/2` });
    text(s, "« USPS: your package could not be delivered due to an incomplete address. Confirm here: usps-redelivery.top/track »", 0.6, 1.5, 12.1, 0.35, { fontSize: 13, italic: true, color: HEX.muted });
    text(s, "tokens", 0.6, 1.98, 0.9, 0.3, { fontSize: 13, bold: true, color: HEX.navy });
    text(s, "ids", 0.6, 2.53, 0.9, 0.3, { fontSize: 13, bold: true, color: HEX.navy });
    const cw = 0.6;
    ex.tokens.forEach((t, i) => {
      const x = 1.35 + i * (cw + 0.03), oov = ex.ids[i] === 1;
      pill(pres, s, t, x, 1.95, cw, 0.36, oov ? HEX.phishL : HEX.soft2, oov ? HEX.phish : HEX.ink, t.length > 8 ? 8.5 : 10.5, oov);
      arrow(pres, s, x + cw / 2, 2.33, x + cw / 2, 2.47, HEX.muted, 1);
      s.addShape(pres.shapes.RECTANGLE, { x, y: 2.5, w: cw, h: 0.36, fill: { color: oov ? HEX.phish : HEX.navy }, line: { type: "none" } });
      text(s, String(ex.ids[i]), x, 2.5, cw, 0.36, { fontSize: 12, bold: true, color: HEX.white, align: "center", valign: "middle" });
    });
    text(s, [{ text: "3 tokens sur 18 sont hors vocabulaire (id 1 = <oov>) : ", options: { bold: true, color: HEX.phish } }, { text: "« usps », « package », « incomplete » n'existent pas dans le vocabulaire appris sur le corpus. Indices réels du vocabulaire déployé (2 876 entrées, <pad> = 0, <oov> = 1)." }],
      0.6, 3.0, 12.1, 0.55, { fontSize: 13 });
    if (st === 1) {
      card(pres, s, 0.6, 3.75, 12.13, 2.9, { fill: HEX.white, line: "E2E8F0" });
      text(s, "Étape suivante : padding, masquage et embeddings", 0.6, 4.95, 12.13, 0.5, { fontSize: 16, color: HEX.line, align: "center" });
      continue;
    }
    // padding row
    text(s, "padding à max_len = 64", 0.6, 3.75, 4, 0.3, { fontSize: 13, bold: true, color: HEX.navy });
    for (let i = 0; i < 64; i++) {
      const real = i < ex.ids.length;
      s.addShape(pres.shapes.RECTANGLE, { x: 0.6 + i * 0.19, y: 4.1, w: 0.17, h: 0.32, fill: { color: real ? (ex.ids[i] === 1 ? HEX.phish : HEX.navy) : HEX.soft2 }, line: { type: "none" } });
    }
    text(s, "18 indices réels", 0.6, 4.47, 3.4, 0.3, { fontSize: 12, color: HEX.navy });
    text(s, "46 × <pad> = 0, ignorés grâce à pack_padded_sequence (longueur = 18)", 4.2, 4.47, 8.4, 0.3, { fontSize: 12, color: HEX.muted });
    // embedding
    card(pres, s, 0.6, 4.95, 3.7, 1.7, { fill: HEX.soft });
    text(s, "Embedding E ∈ ℝ^(2 876 × d)", 0.78, 5.03, 3.4, 0.35, { fontSize: 14.5, bold: true, color: HEX.navy });
    text(s, "Une ligne apprise par mot : e = E[id]\nd = 128 (SimpleRNN), d = 64 (LSTM)", 0.78, 5.42, 3.4, 1.1, { fontSize: 13 });
    arrow(pres, s, 4.35, 5.8, 4.75, 5.8, HEX.elec, 2);
    card(pres, s, 4.8, 4.95, 3.6, 1.7, { fill: HEX.ice });
    text(s, "Séquence X ∈ ℝ^(64 × d)", 4.98, 5.03, 3.3, 0.35, { fontSize: 14.5, bold: true, color: HEX.navy });
    text(s, "Tenseur du lot : ids (B, 64) → (B, 64, d) → RNN/LSTM → h_T (B, H) → z (B)", 4.98, 5.42, 3.3, 1.15, { fontSize: 12.5 });
    card(pres, s, 8.65, 4.95, 4.08, 1.7, { fill: HEX.navy });
    text(s, "Lexical ou séquentiel ?", 8.85, 5.03, 3.7, 0.35, { fontSize: 14.5, bold: true, color: "67E8F9" });
    text(s, "TF-IDF : sac de n-grammes, ordre local seulement, 36 811 dim. creuses.\nTokens : ordre complet, vecteurs denses appris, mais vocabulaire fermé.", 8.85, 5.42, 3.75, 1.2, { fontSize: 12.5, color: HEX.white });
  }

  // ============================================================ 18. PROGRESSION DES MODÈLES
  deck.addSection("6 · Choix des modèles");
  s = deck.slide("progression", "CONTENT", { kicker: "6 · CHOIX ET JUSTIFICATION DES MODÈLES", title: "Une progression : un seul ingrédient ajouté à chaque marche" });
  const prog = [
    ["logreg", "Linéarité", "Référence : z = wᵀx + b", "TF-IDF", "Si elle suffit, la complexité est inutile."],
    ["mlp", "Non-linéarité", "+ couches cachées ReLU", "TF-IDF (identique)", "Interactions entre n-grammes."],
    ["simplernn", "Séquentialité", "+ ordre des mots, état caché", "ids + embeddings", "Le sens dépend de la position."],
    ["lstm", "Mémoire contrôlée", "+ portes et état de cellule", "ids + embeddings (identiques)", "Dépendances plus longues, gradient plus stable."],
  ];
  prog.forEach(([m, t, add, inp, why], i) => {
    const x = 0.6 + i * 3.07, y = 4.0 - i * 0.6, h = 2.45 + i * 0.6;
    card(pres, s, x, y, 2.87, h, { fill: HEX.soft });
    modelChip(pres, s, m, x + 0.18, y + 0.18, 2.51, 0.42, 14);
    text(s, t, x + 0.18, y + 0.72, 2.5, 0.45, { fontSize: 19, bold: true, color: MODEL[m].color === HEX.lr ? HEX.navy : MODEL[m].color });
    text(s, add, x + 0.18, y + 1.18, 2.5, 0.4, { fontSize: 13.5, bold: true });
    text(s, "Entrée : " + inp, x + 0.18, y + 1.58, 2.5, 0.4, { fontSize: 12.5, color: HEX.muted });
    text(s, why, x + 0.18, y + 1.98, 2.5, 0.45, { fontSize: 12.5, italic: true });
    if (i > 0) arrow(pres, s, x - 0.22, y + 0.95, x - 0.02, y + 0.65, HEX.elec, 2);
  });
  card(pres, s, 0.6, 1.55, 5.95, 1.7, { fill: HEX.white, line: HEX.elec });
  text(s, "Paires contrôlées", 0.8, 1.65, 5.5, 0.35, { fontSize: 15, bold: true, color: HEX.elec });
  text(s, [{ text: "LR → MLP : mêmes 36 811 features → effet de la non-linéarité seule.", options: { bullet: true, breakLine: true } }, { text: "SimpleRNN → LSTM : même vocabulaire et mêmes tokens → effet des portes seul.", options: { bullet: true } }], 0.8, 2.05, 5.6, 1.3, { fontSize: 13.5, paraSpaceAfter: 6 });
  text(s, "Attention : LR/MLP contre RNN/LSTM change aussi la représentation (TF-IDF contre embeddings). Ces écarts ne sont pas attribuables à l'architecture seule.", 0.6, 6.62, 12.1, 0.38, { fontSize: 12.5, bold: true, color: HEX.phish });

  // ============================================================ 19. AVANTAGES / LIMITES / EXCLUSIONS
  s = deck.slide("exclusions", "CONTENT", { kicker: "6 · CHOIX ET JUSTIFICATION DES MODÈLES", title: "Avantages, limites et modèles volontairement exclus" });
  const hd = (t) => ({ text: t, options: { bold: true, color: HEX.white, fill: { color: HEX.navy }, fontSize: 13 } });
  const c = (t, o = {}) => ({ text: t, options: Object.assign({ fontSize: 12.5, color: HEX.ink }, o) });
  const mrow = (m) => ({ text: MODEL[m].name, options: { bold: true, color: HEX.white, fill: { color: MODEL[m].color }, fontSize: 13 } });
  s.addTable([
    [hd("Modèle"), hd("Avantage"), hd("Limite"), hd("Complexité"), hd("Besoin en données")],
    [mrow("logreg"), c("Rapide, explicable (xⱼ·wⱼ), stable"), c("Frontière linéaire, scores sous-confiants"), c("36 812 param. · 0,5 s"), c("Faible : sature à 25 % du train")],
    [mrow("mlp"), c("Interactions non linéaires, mieux calibré"), c("Boîte noire, 1ʳᵉ couche énorme"), c("18,9 M param. · 27 s"), c("Moyen : dépasse la LR dès 50 %")],
    [mrow("simplernn"), c("Lit l'ordre, paramètres partagés"), c("Gradient évanescent, variance élevée"), c("381 k param. · 11 s"), c("Élevé : progresse jusqu'à 100 %")],
    [mrow("lstm"), c("Mémoire à portes, apprentissage plus fiable"), c("Plus lent, sensible au seuil (0,918)"), c("284 k param. · 23 s"), c("Élevé : progresse jusqu'à 100 %")],
  ], { x: 0.6, y: 1.55, w: 12.13, colW: [2.0, 3.1, 3.0, 2.0, 2.03], rowH: [0.42, 0.55, 0.55, 0.55, 0.55], border: { type: "solid", color: HEX.line, pt: 0.75 }, fill: { color: HEX.white }, valign: "middle" });
  const exc = [["GRU", "Même question que le LSTM avec moins de portes : n'isole pas un nouveau facteur."], ["CNN 1D", "Détecte des n-grammes locaux : déjà couverts par les n-grammes mots et caractères."],
    ["SVM linéaire", "Même famille que la LR (frontière linéaire sur TF-IDF) : redondant."], ["Transformer (BERT)", "Hors cahier des charges ; et la limite mise en évidence est la donnée, qu'un modèle plus gros ne corrige pas seul."]];
  text(s, "Exclus de la comparaison principale", 0.6, 4.4, 8, 0.38, { fontSize: 16, bold: true, color: HEX.navy });
  exc.forEach(([t, b], i) => titledCard(pres, s, 0.6 + i * 3.07, 4.85, 2.87, 1.8, t, b, { fill: HEX.soft, titleSize: 15, bodySize: 12.5 }));

  // ============================================================ 20. LR
  deck.addSection("7 · Architectures");
  s = deck.slide("arch_lr", "CONTENT", { kicker: "7 · ARCHITECTURES ET MODÉLISATION MATHÉMATIQUE", title: "Logistic Regression : une somme pondérée et une sigmoïde" });
  const ea = LR.examples.arnaque_lot, ec = LR.examples.colis_bloque;
  const feats = ea.top.slice(0, 5);
  feats.forEach((f, i) => {
    const y = 1.75 + i * 0.78;
    pill(pres, s, f[0].replace("word:", ""), 0.6, y, 1.75, 0.45, HEX.soft2, HEX.ink, 12.5, true);
    text(s, [{ text: `x = ${fr(f[1])}`, options: { color: HEX.muted } }, { text: `   w = ${fr(f[2], 2)}`, options: { color: HEX.elec, bold: true } }], 2.45, y + 0.02, 2.1, 0.4, { fontSize: 12, valign: "middle" });
    line(pres, s, 4.5, y + 0.22, 5.0, 3.62, HEX.lr, 1.5);
  });
  text(s, "… + 305 autres features non nulles", 0.6, 5.65, 3.5, 0.3, { fontSize: 12, italic: true, color: HEX.muted });
  s.addShape(pres.shapes.OVAL, { x: 5.0, y: 3.12, w: 1.0, h: 1.0, fill: { color: HEX.navy }, line: { type: "none" } });
  text(s, "Σ + b", 5.0, 3.12, 1.0, 1.0, { fontSize: 17, bold: true, color: HEX.white, align: "center", valign: "middle" });
  arrow(pres, s, 6.05, 3.62, 6.55, 3.62, HEX.navy, 2);
  card(pres, s, 6.6, 3.17, 0.9, 0.9, { fill: HEX.elec, r: 0.1 });
  text(s, "σ", 6.6, 3.17, 0.9, 0.9, { fontSize: 26, bold: true, color: HEX.white, align: "center", valign: "middle" });
  text(s, `z = ${fr(ea.z)}\nb = ${fr(LR.bias)}`, 5.0, 4.2, 1.6, 0.7, { fontSize: 12.5, color: HEX.navy, bold: true });
  text(s, `ŷ = ${fr(ea.score)} ≥ 0,187 → Phishing`, 6.0, 4.2, 1.9, 0.75, { fontSize: 12.5, color: HEX.phish, bold: true });
  card(pres, s, 8.15, 1.55, 4.58, 2.55, { fill: HEX.navy });
  text(s, [
    { text: "z = wᵀx + b", options: { breakLine: true, fontSize: 22, bold: true, color: HEX.white } },
    { text: "ŷ = σ(z) = 1 / (1 + e^(−z))", options: { breakLine: true, fontSize: 18, color: "67E8F9" } },
    { text: "x ∈ ℝ^36 811, w ∈ ℝ^36 811, b ∈ ℝ", options: { breakLine: true, fontSize: 14, color: "BFDBFE" } },
    { text: "36 811 + 1 = 36 812 paramètres", options: { fontSize: 15, bold: true, color: HEX.white } },
  ], 8.35, 1.7, 4.2, 2.3, { paraSpaceAfter: 6 });
  card(pres, s, 8.15, 4.25, 4.58, 2.4, { fill: HEX.soft });
  text(s, "Frontière de décision", 8.35, 4.35, 4.2, 0.35, { fontSize: 15, bold: true, color: HEX.navy });
  text(s, [
    { text: "Un hyperplan : wᵀx + b = ln(τ / (1 − τ))", options: { breakLine: true } },
    { text: "τ = 0,187 → seuil sur le logit z = −1,468", options: { breakLine: true } },
    { text: `« Colis bloqué » : z = ${fr(ec.z)} → ŷ = ${fr(ec.score)} : Phishing, à 0,02 du seuil`, options: { breakLine: true } },
    { text: "Contribution explicable : xⱼ · wⱼ (affichée dans l'app)" },
  ], 8.35, 4.75, 4.25, 1.85, { fontSize: 13, paraSpaceAfter: 5 });
  text(s, "Valeurs réelles du modèle déployé (C = 0,3, L2, liblinear) pour l'exemple « Arnaque au lot ».", 0.6, 6.6, 7.4, 0.3, { fontSize: 11.5, italic: true, color: HEX.muted });

  // ============================================================ 21. MLP
  s = deck.slide("arch_mlp", "CONTENT", { kicker: "7 · ARCHITECTURES ET MODÉLISATION MATHÉMATIQUE", title: "MLP : deux couches cachées, 18,9 millions de paramètres" });
  const cols = [["Entrée", "36 811", "TF-IDF creux", HEX.lr, 7], ["Dense 512", "ReLU · Dropout 0,2", "", HEX.mlp, 7], ["Dense 128", "ReLU · Dropout 0,2", "", HEX.mlp, 5], ["Dense 1", "σ", "", HEX.phish, 1]];
  const cx = [1.0, 3.1, 5.2, 7.0];
  cols.forEach(([t, a, b, col, n], i) => {
    const tot = n * 0.46, y0 = 3.55 - tot / 2;
    for (let k = 0; k < n; k++) {
      if (n > 1 && k === Math.floor(n / 2)) { text(s, "⋮", cx[i], y0 + k * 0.46, 0.4, 0.4, { fontSize: 16, color: col, align: "center" }); continue; }
      s.addShape(pres.shapes.OVAL, { x: cx[i], y: y0 + k * 0.46, w: 0.38, h: 0.38, fill: { color: col }, line: { type: "none" } });
    }
    text(s, t, cx[i] - 0.55, 5.3, 1.5, 0.35, { fontSize: 14, bold: true, color: HEX.navy, align: "center" });
    text(s, a, cx[i] - 0.65, 5.62, 1.7, 0.35, { fontSize: 11.5, color: HEX.muted, align: "center" });
    if (i < 3) arrow(pres, s, cx[i] + 0.55, 3.74, cx[i + 1] - 0.15, 3.74, HEX.muted, 1.5);
  });
  text(s, "B × 36 811", 0.6, 1.6, 1.4, 0.3, { fontSize: 11.5, color: HEX.muted, align: "center" });
  text(s, "B × 512", 2.7, 1.6, 1.2, 0.3, { fontSize: 11.5, color: HEX.muted, align: "center" });
  text(s, "B × 128", 4.8, 1.6, 1.2, 0.3, { fontSize: 11.5, color: HEX.muted, align: "center" });
  text(s, "B", 6.6, 1.6, 1.2, 0.3, { fontSize: 11.5, color: HEX.muted, align: "center" });
  text(s, "h₁ = ReLU(W₁x + b₁),  h₂ = ReLU(W₂h₁ + b₂),  z = w₃ᵀh₂ + b₃", 0.6, 6.05, 7.4, 0.35, { fontSize: 14, fontFace: MONO, bold: true, color: HEX.navy });
  const pm = [["36 811 × 512 + 512", "18 847 744"], ["512 × 128 + 128", "65 664"], ["128 × 1 + 1", "129"]];
  card(pres, s, 8.15, 1.55, 4.58, 2.45, { fill: HEX.soft });
  text(s, "Nombre exact de paramètres", 8.35, 1.62, 4.2, 0.35, { fontSize: 15, bold: true, color: HEX.navy });
  pm.forEach(([a, b], i) => { text(s, a, 8.35, 2.05 + i * 0.4, 2.6, 0.35, { fontSize: 13.5, fontFace: MONO }); text(s, b, 10.9, 2.05 + i * 0.4, 1.65, 0.35, { fontSize: 13.5, bold: true, align: "right" }); });
  line(pres, s, 8.35, 3.27, 12.55, 3.27, HEX.line, 1);
  text(s, "Total (vérifié en PyTorch)", 8.35, 3.35, 2.6, 0.35, { fontSize: 13.5, bold: true });
  text(s, int(MLPx.n_params_torch), 10.9, 3.35, 1.65, 0.35, { fontSize: 15, bold: true, color: HEX.mlp, align: "right" });
  card(pres, s, 8.15, 4.15, 4.58, 1.2, { fill: HEX.phishL });
  text(s, `${fr(MLPx.first_layer_share * 100, 1)} % des poids sont dans la première couche : 36 811 entrées × 512 neurones. Fichier : 72,8 Mo ; entraînement 26,6 s.`, 8.35, 4.22, 4.25, 1.1, { fontSize: 13, valign: "middle" });
  const ma = MLPx.examples.arnaque_lot;
  card(pres, s, 8.15, 5.5, 4.58, 1.15, { fill: HEX.ice });
  text(s, `Propagation avant (« Arnaque ») : ${ma.nnz_input} entrées ≠ 0 → ${ma.h1_active}/512 neurones actifs → ${ma.h2_active}/128 → z = ${fr(ma.z, 2)} → ŷ = ${fr(ma.score)}`, 8.35, 5.55, 4.25, 1.05, { fontSize: 13, valign: "middle" });

  // ============================================================ 22. SIMPLERNN (2 étapes)
  const ra = RNN.examples.arnaque_lot;
  for (let st = 1; st <= 2; st++) {
    s = deck.slide("arch_rnn", "CONTENT", { kicker: "7 · ARCHITECTURES ET MODÉLISATION MATHÉMATIQUE", title: st === 1 ? "SimpleRNN : une mémoire qui se transmet de mot en mot" : "SimpleRNN déroulé dans le temps : Many-to-One", step: `${st}/2` });
    if (st === 1) {
      // compact cell
      card(pres, s, 1.6, 2.6, 2.4, 1.6, { fill: HEX.rnn, r: 0.2 });
      text(s, "tanh", 1.6, 2.6, 2.4, 1.6, { fontSize: 26, bold: true, color: HEX.white, align: "center", valign: "middle" });
      arrow(pres, s, 2.8, 5.3, 2.8, 4.25, HEX.navy, 2.5); text(s, "xₜ (embedding du token t)", 1.6, 5.35, 2.6, 0.35, { fontSize: 13, bold: true, color: HEX.navy, align: "center" });
      arrow(pres, s, 2.8, 2.55, 2.8, 1.75, HEX.navy, 2.5); text(s, "hₜ", 2.95, 1.6, 1, 0.35, { fontSize: 15, bold: true, color: HEX.navy });
      line(pres, s, 4.05, 3.4, 4.6, 3.4, HEX.rnn, 2.5); line(pres, s, 4.6, 3.4, 4.6, 4.75, HEX.rnn, 2.5); line(pres, s, 4.6, 4.75, 0.9, 4.75, HEX.rnn, 2.5); line(pres, s, 0.9, 4.75, 0.9, 3.4, HEX.rnn, 2.5); arrow(pres, s, 0.9, 3.4, 1.55, 3.4, HEX.rnn, 2.5);
      text(s, "hₜ₋₁ (boucle)", 0.6, 4.8, 2.0, 0.35, { fontSize: 12, color: HEX.rnn, bold: true });
      card(pres, s, 5.3, 1.55, 7.43, 2.0, { fill: HEX.navy });
      text(s, [{ text: "hₜ = tanh(W_xh · xₜ + b_xh + W_hh · hₜ₋₁ + b_hh)", options: { breakLine: true, fontSize: 19, bold: true, color: HEX.white } },
        { text: "h₀ = 0 ;   z = w_oᵀ · Dropout(h_T) + b_o ;   ŷ = σ(z)", options: { breakLine: true, fontSize: 16, color: "67E8F9" } },
        { text: "Les mêmes W_xh, W_hh, b à chaque pas t : partage des paramètres dans le temps", options: { fontSize: 14, color: "BFDBFE" } }], 5.5, 1.68, 7.1, 1.8, { paraSpaceAfter: 8 });
      const rows = [["Embedding", "2 876 × 128", "368 128"], ["W_xh (64 × 128)", "8 192", ""], ["W_hh (64 × 64)", "4 096", ""], ["b_xh + b_hh", "64 + 64", "12 416"], ["Dense 64 → 1", "64 + 1", "65"], ["Total (PyTorch)", "", int(RNN.n_params_torch)]];
      card(pres, s, 5.3, 3.75, 7.43, 2.9, { fill: HEX.soft });
      rows.forEach(([a, b, c2], i) => {
        const bold = i === rows.length - 1;
        text(s, a, 5.5, 3.88 + i * 0.44, 3.0, 0.38, { fontSize: 14, bold });
        text(s, b, 8.6, 3.88 + i * 0.44, 2.0, 0.38, { fontSize: 14, fontFace: MONO });
        text(s, c2, 10.6, 3.88 + i * 0.44, 1.95, 0.38, { fontSize: 14, bold: true, align: "right", color: bold ? HEX.rnn : HEX.ink });
      });
      text(s, "Le nombre de paramètres ne dépend pas de la longueur T (test_dimensions.py).", 0.6, 6.6, 12, 0.3, { fontSize: 12, italic: true, color: HEX.muted });
    } else {
      const showIdx = [0, 1, 4, 10, 22];
      showIdx.forEach((ti, k) => {
        const x = 0.7 + k * 2.35, stp = ra.steps[ti];
        if (k === 3) text(s, "…", x - 0.55, 2.55, 0.4, 0.5, { fontSize: 22, color: HEX.muted, align: "center" });
        card(pres, s, x, 2.3, 1.45, 1.05, { fill: HEX.rnn, r: 0.15 });
        text(s, "tanh", x, 2.3, 1.45, 1.05, { fontSize: 17, bold: true, color: HEX.white, align: "center", valign: "middle" });
        pill(pres, s, stp.token, x + 0.1, 3.85, 1.25, 0.38, HEX.soft2, HEX.ink, 12, true);
        arrow(pres, s, x + 0.72, 3.83, x + 0.72, 3.38, HEX.navy, 1.5);
        text(s, `t = ${stp.t}`, x, 4.28, 1.45, 0.3, { fontSize: 11, color: HEX.muted, align: "center" });
        text(s, `‖h‖ = ${fr(stp.h_norm, 1)}`, x, 1.6, 1.45, 0.3, { fontSize: 11.5, color: HEX.rnn, align: "center", bold: true });
        text(s, `σ(w·h) = ${fr(stp.partial_score, 2)}`, x, 1.9, 1.45, 0.3, { fontSize: 11.5, color: HEX.muted, align: "center" });
        if (k < 4) arrow(pres, s, x + 1.5, 2.82, x + 2.3, 2.82, HEX.rnn, 2.5);
        if (k < 4) text(s, k === 0 ? "h₁" : "", x + 1.6, 2.45, 0.6, 0.3, { fontSize: 12, color: HEX.rnn, bold: true });
      });
      arrow(pres, s, 0.35, 2.82, 0.68, 2.82, HEX.rnn, 2.5); text(s, "h₀ = 0", 0.05, 2.45, 0.8, 0.3, { fontSize: 11, color: HEX.rnn });
      // Many to one head
      arrow(pres, s, 11.1, 2.82, 11.6, 2.82, HEX.navy, 2.5);
      card(pres, s, 11.65, 2.2, 1.08, 1.25, { fill: HEX.navy });
      text(s, "h_T → Dense → σ", 11.65, 2.2, 1.08, 1.25, { fontSize: 12, bold: true, color: HEX.white, align: "center", valign: "middle" });
      text(s, "ŷ = 0,985", 11.4, 3.55, 1.4, 0.3, { fontSize: 13, bold: true, color: HEX.phish, align: "center" });
      card(pres, s, 0.6, 4.75, 6.0, 1.9, { fill: HEX.soft });
      text(s, "Many-to-One et partage des poids", 0.8, 4.85, 5.6, 0.35, { fontSize: 15, bold: true, color: HEX.navy });
      text(s, "Une seule cellule réutilisée 23 fois ; seul h_T (dernier vrai token) est lu par le classifieur. « σ(w·h) » = score qu'on obtiendrait en s'arrêtant au token t (valeurs réelles, « Arnaque au lot »).", 0.8, 5.25, 5.65, 1.35, { fontSize: 13 });
      card(pres, s, 6.85, 4.75, 5.88, 1.9, { fill: HEX.redL });
      text(s, "Gradient évanescent (BPTT)", 7.05, 4.85, 5.5, 0.35, { fontSize: 15, bold: true, color: HEX.red });
      text(s, [{ text: "∂h_T/∂h_k = Π (t = k+1 → T) diag(1 − hₜ²) · W_hh", options: { breakLine: true, fontFace: MONO, bold: true } }, { text: "Produit de T − k jacobiennes : s'il est < 1, l'influence des premiers mots s'éteint. Clipping de norme 1,0 contre l'explosion." }],
        7.05, 5.25, 5.55, 1.35, { fontSize: 13, paraSpaceAfter: 4 });
    }
  }

  // ============================================================ 23. LSTM (4 étapes)
  const eqs = [
    [HEX.phish, "fₜ = σ(W_if xₜ + b_if + W_hf hₜ₋₁ + b_hf)", "Porte d'oubli : quelle part de cₜ₋₁ garder"],
    [HEX.elec, "iₜ = σ(W_ii xₜ + b_ii + W_hi hₜ₋₁ + b_hi)", "Porte d'entrée : quelle part du candidat écrire"],
    [HEX.rnn, "gₜ = tanh(W_ig xₜ + b_ig + W_hg hₜ₋₁ + b_hg)", "Candidat"],
    [HEX.navy, "cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ gₜ", "État de cellule : chemin additif"],
    [HEX.cyan, "oₜ = σ(W_io xₜ + b_io + W_ho hₜ₋₁ + b_ho)", "Porte de sortie"],
    [HEX.cyan, "hₜ = oₜ ⊙ tanh(cₜ)", "État caché transmis et lu"],
  ];
  const nEq = [0, 1, 4, 6];
  const titles = ["LSTM : une cellule à mémoire contrôlée", "Étape 1 : la porte d'oubli", "Étape 2 : écrire dans la mémoire", "Étape 3 : lire la mémoire"];
  for (let st = 1; st <= 4; st++) {
    s = deck.slide("arch_lstm", "CONTENT", { kicker: "7 · ARCHITECTURES ET MODÉLISATION MATHÉMATIQUE", title: titles[st - 1], step: `${st}/4` });
    const G = HEX.line;
    const on = (k) => st >= k;
    card(pres, s, 0.85, 1.85, 6.55, 4.1, { fill: HEX.soft, r: 0.25 });
    // cell state line
    line(pres, s, 0.45, 2.45, 7.75, 2.45, HEX.navy, 3.5);
    text(s, "cₜ₋₁", 0.1, 2.05, 0.8, 0.35, { fontSize: 14, bold: true, color: HEX.navy });
    text(s, "cₜ", 7.5, 2.05, 0.6, 0.35, { fontSize: 14, bold: true, color: HEX.navy });
    // hidden bus
    line(pres, s, 0.45, 5.35, 5.2, 5.35, HEX.muted, 2);
    text(s, "hₜ₋₁", 0.1, 5.42, 0.8, 0.35, { fontSize: 14, bold: true, color: HEX.muted });
    arrow(pres, s, 1.25, 6.35, 1.25, 5.37, HEX.muted, 2); text(s, "xₜ", 1.35, 6.05, 0.6, 0.35, { fontSize: 14, bold: true, color: HEX.muted });
    const gate = (cxx, lab, sym, col, active) => {
      arrow(pres, s, cxx, 5.33, cxx, 4.83, active ? col : G, 1.75);
      card(pres, s, cxx - 0.4, 4.3, 0.8, 0.5, { fill: active ? col : "E2E8F0", r: 0.08 });
      text(s, sym, cxx - 0.4, 4.3, 0.8, 0.5, { fontSize: 15, bold: true, color: active ? HEX.white : HEX.muted, align: "center", valign: "middle" });
      text(s, lab, cxx - 0.55, 4.82, 0.5, 0.3, { fontSize: 13, bold: true, color: active ? col : HEX.muted });
    };
    const op = (cxx, cyy, sym, col, active) => {
      s.addShape(pres.shapes.OVAL, { x: cxx - 0.22, y: cyy - 0.22, w: 0.44, h: 0.44, fill: { color: active ? col : HEX.white }, line: { color: active ? col : G, width: 1.5 } });
      text(s, sym, cxx - 0.22, cyy - 0.24, 0.44, 0.44, { fontSize: 17, bold: true, color: active ? HEX.white : HEX.muted, align: "center", valign: "middle" });
    };
    // forget
    gate(1.95, "fₜ", "σ", HEX.phish, on(2)); arrow(pres, s, 1.95, 4.28, 1.95, 2.69, on(2) ? HEX.phish : G, 1.75); op(1.95, 2.45, "×", HEX.phish, on(2));
    // input + candidate
    gate(3.25, "iₜ", "σ", HEX.elec, on(3)); gate(4.25, "gₜ", "tanh", HEX.rnn, on(3));
    op(3.75, 3.4, "×", HEX.elec, on(3));
    arrow(pres, s, 3.25, 4.28, 3.58, 3.58, on(3) ? HEX.elec : G, 1.75); arrow(pres, s, 4.25, 4.28, 3.92, 3.58, on(3) ? HEX.rnn : G, 1.75);
    arrow(pres, s, 3.75, 3.17, 3.75, 2.69, on(3) ? HEX.navy : G, 1.75); op(3.75, 2.45, "+", HEX.navy, on(3));
    // output
    gate(5.2, "oₜ", "σ", HEX.cyan, on(4));
    card(pres, s, 5.95, 3.15, 0.8, 0.42, { fill: on(4) ? HEX.cyan : "E2E8F0", r: 0.08 });
    text(s, "tanh", 5.95, 3.15, 0.8, 0.42, { fontSize: 13, bold: true, color: on(4) ? HEX.white : HEX.muted, align: "center", valign: "middle" });
    arrow(pres, s, 6.35, 2.47, 6.35, 3.13, on(4) ? HEX.cyan : G, 1.75);
    op(6.35, 4.55, "×", HEX.cyan, on(4));
    arrow(pres, s, 6.35, 3.59, 6.35, 4.31, on(4) ? HEX.cyan : G, 1.75); arrow(pres, s, 5.62, 4.55, 6.11, 4.55, on(4) ? HEX.cyan : G, 1.75);
    arrow(pres, s, 6.59, 4.55, 7.75, 4.55, on(4) ? HEX.cyan : G, 2.5);
    text(s, "hₜ", 7.5, 4.15, 0.6, 0.35, { fontSize: 14, bold: true, color: on(4) ? HEX.cyan : HEX.muted });
    // equations panel
    card(pres, s, 8.15, 1.55, 4.58, 5.1, { fill: HEX.white, line: HEX.line });
    text(s, "Équations (PyTorch nn.LSTM)", 8.35, 1.62, 4.2, 0.35, { fontSize: 15, bold: true, color: HEX.navy });
    if (st === 1) {
      text(s, [{ text: "Entrées : xₜ (embedding, d = 64), hₜ₋₁ et cₜ₋₁ (H = 128)", options: { breakLine: true } },
        { text: "Trois portes sigmoïdes (valeurs dans ]0, 1[) agissent comme des robinets.", options: { breakLine: true } },
        { text: "La ligne du haut (cₜ) ne subit que des × et des + : le gradient la traverse mieux qu'à travers des tanh successifs." }],
        8.35, 2.05, 4.2, 4.4, { fontSize: 14, paraSpaceAfter: 10 });
    } else {
      eqs.slice(0, nEq[st - 1]).forEach(([col, e, d], i) => {
        text(s, e, 8.35, 2.05 + i * 0.64, 4.3, 0.34, { fontSize: 14, bold: true, color: col });
        text(s, d, 8.35, 2.38 + i * 0.64, 4.3, 0.28, { fontSize: 11.5, color: HEX.muted });
      });
    }
    if (st === 4) {
      line(pres, s, 8.35, 5.95, 12.55, 5.95, HEX.line, 1);
      text(s, "4 × (128×64 + 128×128 + 2×128) = 99 328 ; + Emb. 184 064 + Dense 129 = 283 521 (PyTorch). Keras : 1 biais/porte → 512 de moins.", 8.35, 6.0, 4.25, 0.6, { fontSize: 11.5, color: HEX.navy, bold: true });
    }
  }

  // ============================================================ 24. MÉMOIRE EN ACTION
  s = deck.slide("memoire", "CONTENT", { kicker: "7 · ARCHITECTURES ET MODÉLISATION MATHÉMATIQUE", title: "La mémoire en action : le score évolue token par token" });
  const rc = RNN.examples.colis_bloque, lc = LSTM.examples.colis_bloque;
  const labs = rc.tokens.map((t, i) => (rc.ids[i] === 1 ? t + "*" : t));
  s.addChart(pres.charts.LINE, [
    { name: "SimpleRNN", labels: labs, values: rc.steps.map(x => x.partial_score) },
    { name: "LSTM", labels: labs, values: lc.steps.map(x => x.partial_score) },
  ], chartOpts({ x: 0.6, y: 1.55, w: 7.3, h: 4.4, chartColors: [HEX.rnn, HEX.lstm], lineSize: 3, lineDataSymbol: "circle", lineDataSymbolSize: 7, valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: "0.0",
    showLegend: true, legendPos: "t", showTitle: true, title: "« Colis bloqué » : σ(w·hₜ + b) après chaque token", catAxisLabelFontSize: 10, catAxisLabelRotate: -45 }));
  text(s, "* hors vocabulaire (id 1)", 0.6, 5.95, 3.5, 0.3, { fontSize: 11.5, color: HEX.phish, italic: true });
  const la = LSTM.examples.arnaque_lot.steps;
  card(pres, s, 8.15, 1.55, 4.58, 2.35, { fill: HEX.navy });
  text(s, "Ce que montre la courbe", 8.35, 1.65, 4.2, 0.35, { fontSize: 15, bold: true, color: "67E8F9" });
  text(s, `Le score reste proche de 0 pendant 17 tokens, puis saute au dernier : <url>. SimpleRNN : ${fr(rc.score_manual, 3)} (≥ 0,417 → alerte). LSTM : ${fr(lc.score_manual, 3)} (< 0,918 → manqué).`, 8.35, 2.05, 4.2, 1.8, { fontSize: 13, color: HEX.white });
  card(pres, s, 8.15, 4.05, 4.58, 1.95, { fill: HEX.soft });
  text(s, "« Arnaque au lot » (LSTM)", 8.35, 4.13, 4.2, 0.35, { fontSize: 15, bold: true, color: HEX.navy });
  text(s, `‖cₜ‖ croît de ${fr(la[0].c_norm, 1)} à ${fr(la[la.length - 1].c_norm, 1)} : la cellule accumule les indices (£, <num>, cash, prize, claim, <phone>). Score > 0,99 dès « cash » (t = 10).`, 8.35, 4.52, 4.2, 1.45, { fontSize: 13 });
  text(s, "L'ordre compte, mais le réseau a surtout appris des raccourcis : <url> en fin de message, <phone>, « £ ». Valeurs réelles, recalculées à la main et identiques au modèle à 10⁻⁷ près.", 0.6, 6.3, 12.1, 0.6, { fontSize: 12.5, italic: true, color: HEX.muted });

  // ============================================================ 25. 4 ARCHITECTURES CÔTE À CÔTE
  s = deck.slide("archi_compare", "CONTENT", { kicker: "7 · ARCHITECTURES ET MODÉLISATION MATHÉMATIQUE", title: "Les quatre architectures côte à côte" });
  const H2 = (t) => ({ text: t, options: { bold: true, color: HEX.white, fill: { color: HEX.navy }, fontSize: 13 } });
  const C2 = (t, o = {}) => ({ text: t, options: Object.assign({ fontSize: 12.5 }, o) });
  const mr = (m) => ({ text: MODEL[m].name, options: { bold: true, color: HEX.white, fill: { color: MODEL[m].color }, fontSize: 13 } });
  s.addTable([
    [H2("Modèle"), H2("Entrée"), H2("Couches"), H2("Sortie"), H2("Paramètres"), H2("Fichier")],
    [mr("logreg"), C2("x ∈ ℝ^36 811 (TF-IDF)"), C2("Linéaire : wᵀx + b"), C2("σ(z) ∈ [0, 1]"), C2("36 812", { bold: true }), C2("0,95 Mo")],
    [mr("mlp"), C2("x ∈ ℝ^36 811 (TF-IDF)"), C2("512 → 128 (ReLU, dropout 0,2)"), C2("σ(z)"), C2("18 913 537", { bold: true }), C2("72,8 Mo")],
    [mr("simplernn"), C2("ids (≤ 64) → emb. 128"), C2("RNN tanh, H = 64 → h_T, dropout 0,5"), C2("σ(z)"), C2("380 609", { bold: true }), C2("1,5 Mo")],
    [mr("lstm"), C2("ids (≤ 64) → emb. 64"), C2("LSTM, H = 128 → h_T, dropout 0,5"), C2("σ(z)"), C2("283 521", { bold: true }), C2("1,1 Mo")],
  ], { x: 0.6, y: 1.55, w: 12.13, colW: [2.0, 2.55, 3.3, 1.4, 1.6, 1.28], rowH: [0.42, 0.5, 0.5, 0.5, 0.5], border: { type: "solid", color: HEX.line, pt: 0.75 }, valign: "middle", fill: { color: HEX.white } });
  s.addChart(pres.charts.BAR, [{ name: "Paramètres", labels: MODELS.map(m => MODEL[m].name), values: [36812, 18913537, 380609, 283521] }],
    chartOpts({ x: 0.6, y: 4.1, w: 7.2, h: 2.6, barDir: "bar", chartColors: MODELS.map(m => MODEL[m].color), valAxisLogScaleBase: 10, valAxisMinVal: 10000, valAxisMaxVal: 100000000, showValue: true, dataLabelFormatCode: "#,##0", dataLabelPosition: "outEnd",
      showLegend: false, showTitle: true, title: "Nombre de paramètres (échelle logarithmique)", valAxisLabelFormatCode: "#,##0", catAxisOrientation: "maxMin" }));
  card(pres, s, 8.1, 4.15, 4.63, 2.5, { fill: HEX.soft });
  text(s, "À retenir", 8.3, 4.25, 4.2, 0.35, { fontSize: 15, bold: true, color: HEX.navy });
  text(s, [{ text: "Le MLP a 514 × plus de paramètres que la LR.", options: { bullet: true, breakLine: true } }, { text: "Les modèles récurrents sont 50 × plus petits que le MLP : l'embedding (2 876 mots) remplace les 36 811 features.", options: { bullet: true, breakLine: true } }, { text: "Sortie commune : un logit z et BCEWithLogitsLoss.", options: { bullet: true } }],
    8.3, 4.65, 4.3, 1.95, { fontSize: 13, paraSpaceAfter: 5 });
}

const notes = {
  pipeline: { time: "25 s (2 clics)", say: "Voici le parcours réel d'un message, avec un exemple synthétique. Le texte brut contient une tabulation d'OCR et une entité HTML : clean_text les répare. Puis mask_pii masque le numéro et le code PIN. Clic. normalize passe en minuscules et remplace l'URL et les nombres par des jetons spéciaux. Enfin, la tokenisation produit 26 tokens. On garde volontairement les points d'exclamation, le symbole livre et « acc0unt » : ce sont des indices. Pas de suppression des stop words, pour garder les négations.", numbers: "26 tokens ; masques <phone>, <secret>, <url>, <num> ; ces sorties sont celles du code réel du projet.", args: "Le prétraitement est sans état (rien n'est appris), donc l'appliquer à tout le corpus ne crée pas de fuite. Le choix de normalisation a été validé par une ablation en validation croisée groupée (annexe).", transition: "Ce texte normalisé est ensuite représenté de deux façons.", objections: "« Pourquoi masquer les nombres ? » — Les numéros et montants exacts changent d'une campagne à l'autre ; les masquer réduit la mémorisation de détails non généralisables. L'ablation montre des écarts ≤ 0,003 d'AP, de l'ordre du bruit." },
  tfidf: { time: "20 s", say: "Première branche, pour la LR et le MLP : TF-IDF. On concatène des n-grammes de mots, 1 et 2, et des n-grammes de caractères de 2 à 5. On obtient un vecteur de 36 811 dimensions, très creux : environ 310 valeurs non nulles par SMS. Le poids d'un terme combine sa fréquence dans le message, atténuée par un logarithme, et sa rareté dans le corpus. Les n-grammes de caractères permettent de reconnaître « acc0unt » ou « paypa1 ».", numbers: "10 657 features mots + 26 154 caractères = 36 811 ; min_df = 2 ; 310 non nuls pour l'exemple (0,84 %).", args: "Le vectoriseur est ajusté sur le train seul (vocabulaire et idf), puis appliqué tel quel à la validation, au test et à l'externe.", transition: "Deuxième branche, pour les modèles séquentiels : des indices et des embeddings.", objections: "« Pourquoi pas Word2Vec ou GloVe ? » — La question porte sur l'architecture ; des embeddings appris de bout en bout gardent les deux réseaux récurrents comparables entre eux. Des embeddings pré-entraînés sont une piste, surtout pour l'OOV." },
  embedding: { time: "20 s (2 clics)", say: "Pour le SimpleRNN et le LSTM, chaque token devient un indice du vocabulaire. Regardez le smishing moderne « Colis bloqué » : « usps », « package » et « incomplete » sont inconnus, ils deviennent tous l'indice 1, <oov>. Le modèle ne voit pas le mot « package ». Clic. La séquence est complétée à 64 par des zéros, ignorés grâce à pack_padded_sequence. Chaque indice sélectionne une ligne de la matrice d'embedding, apprise pendant l'entraînement : on obtient une matrice 64 × d.", numbers: "Vocabulaire 2 876 ; <pad> = 0 ; <oov> = 1 ; d = 128 (SimpleRNN), 64 (LSTM) ; 3 OOV sur 18 tokens.", args: "TF-IDF voit des n-grammes sans ordre global ; la branche séquentielle voit l'ordre complet mais avec un vocabulaire fermé. C'est une autre source de différence que l'architecture.", transition: "Pourquoi précisément ces quatre modèles ?", objections: "« Le padding ne fausse-t-il pas h_T ? » — Non : pack_padded_sequence arrête la récurrence au dernier vrai token ; un test vérifie qu'ajouter du padding ne change pas la sortie." },
  progression: { time: "20 s", say: "Les quatre modèles forment une progression : chaque marche ajoute un seul ingrédient. La LR est la référence linéaire. Le MLP ajoute la non-linéarité sur exactement les mêmes features. Le SimpleRNN ajoute l'ordre des mots. Le LSTM ajoute la mémoire à portes, sur exactement les mêmes tokens. Mais attention : passer de TF-IDF aux embeddings change aussi la représentation. Une différence entre la LR et le LSTM n'est donc pas due seulement à l'architecture.", numbers: "Paires contrôlées : LR→MLP, SimpleRNN→LSTM.", args: "Design expérimental par paires : on isole un facteur à la fois, ce qui rend les conclusions attribuables.", transition: "Chaque modèle a ses forces, ses limites et ses besoins en données.", objections: "« Votre comparaison LR vs LSTM est-elle juste ? » — Elle compare deux pipelines complets (représentation + modèle). Je ne l'interprète pas comme un effet pur de l'architecture ; seules les paires contrôlées le permettent." },
  exclusions: { time: "20 s", say: "Ce tableau résume avantages, limites, coût et besoin en données. Et voici pourquoi d'autres modèles ne sont pas dans la comparaison principale. Le GRU pose la même question que le LSTM. Un CNN 1D détecte des n-grammes locaux, déjà couverts par TF-IDF. Un SVM linéaire est de la même famille que la LR. Et un Transformer sort du cahier des charges ; surtout, nos résultats montrent que la limite est la donnée, qu'un modèle plus gros ne corrige pas sans données récentes.", numbers: "Coûts : 36 812 / 18,9 M / 381 k / 284 k paramètres.", args: "Chaque exclusion est justifiée par la question de recherche (isoler un facteur), pas par la difficulté.", transition: "Entrons maintenant dans les architectures, à commencer par la régression logistique.", objections: "« BERT ferait sûrement mieux ? » — Probablement en vocabulaire (sous-mots, pré-entraînement), mais il apprendrait sur les mêmes 412 smishing anciens. Le décalage de domaine resterait ; c'est une piste à tester avec des données récentes." },
  arch_lr: { time: "20 s", say: "La régression logistique fait une somme pondérée des features, ajoute un biais, et passe le résultat dans une sigmoïde. Voici les vraies valeurs pour l'exemple « Arnaque au lot » : le jeton <phone> a un poids de 2,03, « claim » 0,75… La somme donne z = 2,15, soit un score de 0,895 : phishing. Il y a 36 812 paramètres. La frontière de décision est un hyperplan ; avec le seuil 0,187, cela correspond à z = −1,47. Le « Colis bloqué » passe de justesse : 0,207 pour un seuil de 0,187.", numbers: "36 812 paramètres ; b = −3,18 ; z = 2,148 → 0,895 ; seuil 0,187 ↔ z = −1,468.", args: "Explicabilité native : la contribution de chaque feature au logit vaut xⱼ·wⱼ ; l'application l'affiche.", transition: "Le MLP garde les mêmes entrées mais ajoute des couches cachées.", objections: "« Pourquoi C = 0,3 ? » — Choisi par la grille de 42 configurations sur l'AP de validation, départagée par la log-loss. « Pourquoi pas de class_weight ? » — Testé dans la grille ; non retenu car le seuil de validation compense." },
  arch_mlp: { time: "20 s", say: "Le MLP prend le même vecteur de 36 811 dimensions, passe par une couche de 512 neurones ReLU, puis 128, avec du dropout, et une sortie sigmoïde. Pourquoi 18,9 millions de paramètres ? Parce que chaque neurone de la première couche est relié aux 36 811 entrées : 36 811 × 512, plus les biais. C'est 99,7 % des poids. Sur l'exemple, seuls 69 neurones sur 512 s'activent, et le score est quasiment 1.", numbers: "18 847 744 + 65 664 + 129 = 18 913 537 (vérifié en PyTorch) ; 72,8 Mo ; 26,6 s ; 99,65 % dans la 1ʳᵉ couche.", args: "Coût élevé pour 288 positifs d'entraînement : risque de sur-apprentissage maîtrisé par dropout et early stopping (époque retenue moyenne 4,2). La baseline [256, 64], deux fois plus petite, donne un F1 interne équivalent (0,925).", transition: "Passons aux modèles qui lisent l'ordre des mots.", objections: "« 18,9 M paramètres, n'est-ce pas absurde ? » — C'est le prix d'une entrée TF-IDF de 36 811 dimensions. On pourrait réduire (moins de features, hashing, couche plus étroite) ; la recherche a montré qu'une architecture plus petite fait aussi bien en interne. Le gain du MLP est hors distribution." },
  arch_rnn: { time: "25 s (2 clics)", say: "Le SimpleRNN lit les tokens un par un. À chaque pas, il combine l'embedding du mot avec l'état caché précédent, puis applique tanh : c'est ça, sa mémoire. Point clé : les mêmes matrices de poids sont réutilisées à chaque pas. Clic. Déroulé dans le temps, la même cellule est appliquée 23 fois. Seul le dernier état caché, h_T, est lu par le classifieur : c'est une architecture Many-to-One. Le problème, c'est le gradient évanescent : le gradient vers les premiers mots est un produit de jacobiennes qui peut tendre vers zéro.", numbers: "368 128 + 12 416 + 65 = 380 609 ; h = 64 ; emb = 128 ; scores partiels réels 0,889 → 0,985.", args: "Le partage des poids rend le nombre de paramètres indépendant de la longueur ; le clipping de norme 1,0 protège de l'explosion du gradient.", transition: "Le LSTM a été conçu pour corriger ce problème de mémoire.", objections: "« Pourquoi le RNN a-t-il une mémoire ? » — Parce que hₜ dépend de hₜ₋₁ : l'information des tokens précédents est transportée dans cet état. Mais elle est réécrite à chaque pas par tanh, d'où une mémoire courte." },
  arch_lstm: { time: "35 s (4 clics)", say: "Voici la cellule LSTM. En haut, une ligne : l'état de cellule c, la mémoire longue. En bas, l'entrée xₜ et l'état caché précédent alimentent trois portes et un candidat. Clic : la porte d'oubli fₜ décide quelle part de la mémoire garder. Clic : la porte d'entrée iₜ et le candidat gₜ décident ce qu'on écrit ; la mise à jour est cₜ = fₜ·cₜ₋₁ + iₜ·gₜ. C'est une addition : le gradient circule mieux. Clic : la porte de sortie oₜ décide ce qu'on lit, et hₜ = oₜ·tanh(cₜ).", numbers: "4 × (128×64 + 128×128 + 256) = 99 328 ; + 184 064 + 129 = 283 521 ; Keras : 512 de moins.", args: "PyTorch garde deux biais par porte (b_i· et b_h·) : formule 4 × (H·d + H·H + 2H). Appliquer la formule Keras (un biais) donnerait 283 009 : faux pour notre implémentation. Le compte est vérifié par count_parameters et par test.", transition: "Voyons cette mémoire fonctionner sur de vrais messages.", objections: "« Pourquoi pas un GRU ? » — Le GRU fusionne oubli et entrée et n'a pas d'état de cellule séparé ; il pose la même question que le LSTM avec moins de paramètres. Il est exclu pour garder une seule comparaison « mémoire à portes »." },
  memoire: { time: "20 s", say: "Ici, on lit le score que le classifieur donnerait si on s'arrêtait après chaque token. Pour le « Colis bloqué », les deux réseaux restent proches de 0 pendant 17 tokens… puis tout bascule au dernier jeton, <url>. Le SimpleRNN déclenche l'alerte ; le LSTM monte à 0,57, sous son seuil de 0,918 : il manque ce smishing. Pour l'arnaque au lot, la norme de la mémoire du LSTM grossit à chaque indice. L'ordre compte, mais le réseau a surtout appris des raccourcis.", numbers: "SimpleRNN 0,739 (seuil 0,417) ; LSTM 0,566 (seuil 0,918) ; ‖c‖ LSTM 2,7 → 31,0.", args: "Valeurs recalculées à la main avec les poids réels (déroulement explicite des équations) et identiques à la sortie du modèle à 10⁻⁷ près : c'est aussi une vérification des équations.", transition: "Pour résumer les quatre architectures…", objections: "« Le score partiel a-t-il un sens ? » — C'est une sonde : le classifieur final appliqué à hₜ. Il n'est pas entraîné pour les positions intermédiaires ; on l'utilise pour visualiser la dynamique, pas comme une prédiction." },
  archi_compare: { time: "10 s", say: "En résumé : la LR et le MLP partagent la même entrée TF-IDF ; le SimpleRNN et le LSTM partagent le même vocabulaire. Le MLP a 514 fois plus de paramètres que la LR. Les réseaux récurrents sont cinquante fois plus petits que le MLP, car l'embedding de 2 876 mots remplace les 36 811 features. Tous produisent un logit et sont entraînés avec la même perte.", numbers: "36 812 / 18 913 537 / 380 609 / 283 521 paramètres ; 0,95 / 72,8 / 1,5 / 1,1 Mo.", args: "La taille du modèle n'est pas liée à la profondeur ici, mais à la dimension d'entrée.", transition: "Pour comparer ces modèles équitablement, il faut un protocole strict.", objections: "« Pourquoi l'embedding du SimpleRNN (128) est-il plus grand que celui du LSTM (64) ? » — Les deux viennent de la même recherche de 16 configurations ; chaque réseau a gardé sa meilleure config sur l'AP de validation." },
};

module.exports = { build, notes };
