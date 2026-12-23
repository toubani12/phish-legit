// Sections 0-3 : titre, problématique, données, EDA
const L = require("./lib");
const { HEX, MODEL, MODELS, fr, pct, int, card, text, titledCard, pill, circleNum, arrow, line, stat, chartOpts, modelChip } = L;

function build(deck, D, FX) {
  const pres = deck.pres;
  const S = D.summary, E = D.eda, B = D.data_build;

  // ============================================================ 1. TITRE
  deck.addSection("Introduction");
  let s = deck.slide("titre", "TITLE_DARK", { title: "Phish or Legit — Détection du smishing par NLP", body: "Étude comparative de Logistic Regression, MLP, SimpleRNN et LSTM : performance et généralisation" });
  text(s, "Master SDIA · Module NLP · ENSET Mohammedia", 0.8, 1.2, 8, 0.4, { fontSize: 16, color: "93C5FD", bold: true, charSpacing: 1 });
  text(s, "Badr Eddine Toubani · Décembre 2026", 0.8, 6.55, 8, 0.4, { fontSize: 15, color: "BFDBFE" });
  MODELS.forEach((m, i) => pill(pres, s, MODEL[m].name, 0.8 + i * 2.45, 5.45, 2.25, 0.5, MODEL[m].color, HEX.white, 15));
  text(s, "4 modèles · 1 protocole commun · 1 test externe jamais vu", 0.8, 6.05, 10, 0.35, { fontSize: 14, color: "93A9C9" });

  // ============================================================ 2. FEUILLE DE ROUTE
  s = deck.slide("roadmap", "CONTENT", { kicker: "FEUILLE DE ROUTE", title: "Une seule histoire scientifique en 10 démarches" });
  card(pres, s, 0.6, 1.55, 12.13, 0.95, { fill: HEX.navy });
  text(s, [{ text: "Question : ", options: { bold: true, color: "67E8F9" } },
    { text: "dans quelle mesure les modèles neuronaux non linéaires et séquentiels améliorent-ils la détection du smishing par rapport à une régression logistique, notamment sur des données externes jamais observées ?", options: { color: HEX.white } }],
    0.85, 1.62, 11.7, 0.82, { fontSize: 16, valign: "middle" });
  const steps = ["Problématique et contexte", "Collecte et structure des données", "Analyse exploratoire", "Prétraitement NLP", "Représentation textuelle",
    "Choix des modèles", "Architectures et maths", "Protocole expérimental", "Évaluation et comparaison", "Application réelle et généralisation"];
  steps.forEach((t, i) => {
    const col = i % 5, row = Math.floor(i / 5);
    const x = 0.6 + col * 2.47, y = 2.85 + row * 2.0;
    const hot = i === 9;
    card(pres, s, x, y, 2.27, 1.7, { fill: hot ? HEX.phishL : HEX.soft, line: hot ? HEX.phish : undefined });
    circleNum(pres, s, i + 1, x + 0.18, y + 0.18, 0.52, hot ? HEX.phish : (i < 3 ? HEX.navy : i < 8 ? HEX.elec : HEX.cyan), HEX.white, 16);
    text(s, t, x + 0.18, y + 0.82, 1.95, 0.8, { fontSize: 15, bold: true, color: HEX.navy });
  });
  text(s, "Fil rouge : problème → données → représentations → architectures → protocole → résultats internes → chute externe → causes → recommandations", 0.6, 6.58, 12.1, 0.3, { fontSize: 12, color: HEX.muted, italic: true });

  // ============================================================ 3. DÉFINITIONS + SCÉNARIO
  deck.addSection("1 · Problématique");
  s = deck.slide("definitions", "CONTENT", { kicker: "1 · PROBLÉMATIQUE ET CONTEXTE", title: "Smishing, spam ou légitime : de quoi parle-t-on ?" });
  const defs = [
    ["Phishing", "Fraude par tromperie : obtenir argent, identifiants ou une action risquée (cliquer, appeler, répondre).", HEX.navy, HEX.soft, "Concept général"],
    ["Smishing", "Phishing par SMS. Usurpation d'une entité de confiance ou promesse de gain.", HEX.phish, HEX.phishL, "Classe positive · y = 1"],
    ["Spam", "Sollicitation commerciale non désirée. Agaçant, mais ne vole rien.", HEX.amber, HEX.amberL, "Exclu · sert de sonde"],
    ["Legit (ham)", "SMS légitime : personnel, notification bancaire, code de vérification…", HEX.legit, HEX.legitL, "Classe négative · y = 0"],
  ];
  defs.forEach(([t, b, c, f, tag], i) => {
    const x = 0.6 + i * 3.07;
    card(pres, s, x, 1.6, 2.87, 2.35, { fill: f });
    text(s, t, x + 0.2, 1.72, 2.5, 0.45, { fontSize: 20, bold: true, color: c });
    text(s, b, x + 0.2, 2.2, 2.5, 1.15, { fontSize: 14 });
    pill(pres, s, tag, x + 0.2, 3.42, 2.47, 0.36, c, HEX.white, 12);
  });
  text(s, "Scénario d'utilisation : un SMS arrive, le système donne un score de risque, l'humain décide", 0.6, 4.2, 12, 0.4, { fontSize: 16, bold: true, color: HEX.navy });
  const flow = [["SMS reçu", "« USPS: your package could not be delivered… usps-redelivery.top/track »", HEX.soft, HEX.ink],
    ["Prétraitement", "nettoyage, masques, tokens", HEX.soft2, HEX.ink], ["Modèle f", "LR · MLP · RNN · LSTM", HEX.ice, HEX.ink],
    ["Score ŷ = σ(z)", "ŷ ∈ [0, 1]", HEX.ice, HEX.ink], ["Seuil τ", "ŷ ≥ τ → alerte", HEX.phishL, HEX.ink], ["Humain", "aide à la décision, ne bloque rien", HEX.legitL, HEX.ink]];
  flow.forEach(([t, b, f], i) => {
    const w = i === 0 ? 2.6 : 1.75, x = i === 0 ? 0.6 : 3.45 + (i - 1) * 1.88;
    card(pres, s, x, 4.75, w, 1.55, { fill: f });
    text(s, t, x + 0.12, 4.85, w - 0.24, 0.4, { fontSize: 15, bold: true, color: HEX.navy });
    text(s, b, x + 0.12, 5.25, w - 0.24, 1.0, { fontSize: i === 0 ? 12 : 13, color: HEX.ink, italic: i === 0 });
    if (i > 0) arrow(pres, s, (i === 1 ? 3.2 : x - 0.13 - 0.0), 5.52, x - 0.02, 5.52, HEX.elec, 2);
  });
  text(s, "Exemple synthétique écrit pour la démo (aucun message réel).", 0.6, 6.45, 8, 0.3, { fontSize: 11, color: HEX.muted, italic: true });

  // ============================================================ 4. FORMALISATION + HYPOTHÈSES
  s = deck.slide("hypotheses", "CONTENT", { kicker: "1 · PROBLÉMATIQUE ET CONTEXTE", title: "Une classification binaire déséquilibrée, trois hypothèses" });
  card(pres, s, 0.6, 1.6, 5.6, 4.95, { fill: HEX.soft });
  text(s, "Formalisation", 0.85, 1.75, 5, 0.4, { fontSize: 19, bold: true, color: HEX.navy });
  text(s, [
    { text: "Données : ", options: { bold: true } }, { text: "D = {(xᵢ, yᵢ)}, xᵢ un SMS, yᵢ ∈ {0 = Legit, 1 = Phishing}", options: { breakLine: true } },
    { text: "Modèle : ", options: { bold: true } }, { text: "f_θ(x) = z (logit),  ŷ = σ(z) = 1 / (1 + e^(−z))", options: { breakLine: true } },
    { text: "Décision : ", options: { bold: true } }, { text: "Phishing si ŷ ≥ τ, τ choisi sur la validation", options: { breakLine: true } },
    { text: "Perte : ", options: { bold: true } }, { text: "entropie croisée binaire (BCE)", options: { breakLine: true } },
    { text: "Difficulté : ", options: { bold: true } }, { text: "P(y = 1) = 7,9 % → 11,7 Legit pour 1 smishing" },
  ], 0.85, 2.25, 5.15, 2.7, { fontSize: 15, paraSpaceAfter: 9 });
  card(pres, s, 0.85, 5.1, 5.1, 1.25, { fill: HEX.white, line: HEX.elec });
  text(s, "Comparaisons par paires pour isoler un facteur à la fois : LR → MLP (même TF-IDF) et SimpleRNN → LSTM (mêmes tokens).", 1.05, 5.18, 4.75, 1.1, { fontSize: 14, color: HEX.navy, valign: "middle" });
  const hyp = [["H1 · Non-linéarité", "Le MLP fait-il mieux que la LR sur les mêmes features TF-IDF ?", HEX.mlp],
    ["H2 · Séquence et mémoire", "L'ordre des mots (RNN) et les portes (LSTM) apportent-ils un gain ?", HEX.lstm],
    ["H3 · Généralisation", "Un bon score interne se transfère-t-il à du smishing récent, venu d'ailleurs ?", HEX.phish]];
  hyp.forEach(([t, b, c], i) => {
    const y = 1.6 + i * 1.42;
    card(pres, s, 6.5, y, 6.23, 1.25, { fill: HEX.white, line: HEX.line, shadow: true });
    circleNum(pres, s, "H" + (i + 1), 6.7, y + 0.32, 0.6, c, HEX.white, 15);
    text(s, t, 7.5, y + 0.12, 5.1, 0.4, { fontSize: 17, bold: true, color: HEX.navy });
    text(s, b, 7.5, y + 0.55, 5.1, 0.65, { fontSize: 14 });
  });
  card(pres, s, 6.5, 5.9, 6.23, 0.65, { fill: HEX.amberL });
  text(s, "Posture : aucune hypothèse ne suppose que le Deep Learning gagne. Chacune peut être réfutée.", 6.7, 5.93, 5.9, 0.6, { fontSize: 14, bold: true, color: "92400E", valign: "middle" });

  // ============================================================ 5. SOURCES & LICENCES
  deck.addSection("2 · Données");
  s = deck.slide("sources", "CONTENT", { kicker: "2 · COLLECTE ET STRUCTURE DES DONNÉES", title: "Quatre sources, quatre rôles distincts" });
  const th = (t) => ({ text: t, options: { bold: true, color: HEX.white, fill: { color: HEX.navy }, fontSize: 13, valign: "middle" } });
  const td = (t, o = {}) => ({ text: t, options: Object.assign({ fontSize: 13, color: HEX.ink, valign: "middle" }, o) });
  const rows = [
    [th("Rôle"), th("Source"), th("Origine · période"), th("Volume"), th("Licence"), th("Type")],
    [td("Train / val / test", { bold: true }), td("SMS Phishing Dataset — Mishra & Soni, Mendeley 2022 (DOI 10.17632/f45bkkt8pr.1)"), td("UK, Singapour, Inde · surtout UCI 2011"), td("5 971 → 5 668"), td("CC BY 4.0", { color: HEX.legit, bold: true }), td("Réel")],
    [td("Externe : positifs", { bold: true }), td("SmishTank — Timko & Rahman, CODASPY 2024"), td("États-Unis · 2022-2023"), td("1 062 → 950"), td("Non précisée", { color: HEX.phish, bold: true }), td("Réel")],
    [td("Externe : négatifs + sonde spam", { bold: true }), td("ExAIS_SMS — Abayomi-Alli et al."), td("Nigeria · 2013-2016 (surtout 2014)"), td("1 561 ham + 1 251 spam"), td("Non précisée", { color: HEX.phish, bold: true }), td("Réel")],
    [td("Robustesse (jamais pour décider)", { bold: true }), td("Cas difficiles écrits à la main + messages générés du lab v1"), td("—"), td("40 + 1 548"), td("Code du lab"), td("Synthétique", { color: HEX.rnn, bold: true })],
  ];
  s.addTable(rows, { x: 0.6, y: 1.6, w: 12.13, colW: [2.2, 3.55, 2.35, 1.6, 1.35, 1.08], rowH: [0.45, 0.78, 0.62, 0.62, 0.62], border: { type: "solid", color: HEX.line, pt: 0.75 }, fill: { color: HEX.white }, fontFace: "Calibri" });
  const facts = [["SHA-256 vérifiés", "Chaque fichier brut est identifié par son empreinte (fetch.py)."],
    ["Miroir documenté", "Mendeley protégé par Cloudflare : copie SMISH_DT identique aux effectifs officiels."],
    ["Pas de redistribution", "SmishTank et ExAIS exclus de git ; rapports sans texte externe (test automatique)."],
    ["Éthique", "Aucun lien des messages n'a été visité ; numéros et e-mails masqués."]];
  facts.forEach(([t, b], i) => titledCard(pres, s, 0.6 + i * 3.07, 4.95, 2.87, 1.75, t, b, { fill: HEX.soft, titleSize: 15, bodySize: 13 }));

  // ============================================================ 6. SPAM ≠ PHISHING
  s = deck.slide("spam", "CONTENT", { kicker: "2 · COLLECTE ET STRUCTURE DES DONNÉES", title: "Pourquoi le spam n'est pas du phishing" });
  titledCard(pres, s, 0.6, 1.6, 3.0, 2.0, "Spam", "Veut vendre : promo, sonnerie, abonnement. Coût : du temps.", { fill: HEX.amberL, titleColor: "92400E", titleSize: 20, bodySize: 15 });
  titledCard(pres, s, 3.8, 1.6, 3.0, 2.0, "Smishing", "Veut voler : identifiants, argent, appel surtaxé. Coût : une fraude.", { fill: HEX.phishL, titleColor: HEX.phish, titleSize: 20, bodySize: 15 });
  card(pres, s, 0.6, 3.85, 6.2, 1.25, { fill: HEX.redL });
  text(s, [{ text: "Erreur de la v1 (audit, gravité critique) : ", options: { bold: true, color: HEX.red } }, { text: "300 spams UCI étaient renommés « phish ». La classe positive mélangeait deux phénomènes." }], 0.8, 3.92, 5.85, 1.1, { fontSize: 14, valign: "middle" });
  card(pres, s, 0.6, 5.3, 6.2, 1.35, { fill: HEX.soft });
  text(s, [{ text: "Décision v2 : ", options: { bold: true, color: HEX.navy } }, { text: "tâche binaire ham (0) contre smishing (1). Les 430 spams restent dans les fichiers (label vide) et servent de sonde. 37 textes étiquetés à la fois spam et smishing ont été retirés." }], 0.8, 5.37, 5.85, 1.2, { fontSize: 14, valign: "middle" });
  const sp = D.spam_probe;
  const get = (m, set) => sp.find(r => r.model === m && r.set === set).flag_rate_at_val_thr_mean;
  s.addChart(pres.charts.BAR, [
    { name: "Spam du corpus (test, n = 63)", labels: MODELS.map(m => MODEL[m].short), values: MODELS.map(m => get(m, "spam_probe")) },
    { name: "Spam ExAIS (n = 1 251)", labels: MODELS.map(m => MODEL[m].short), values: MODELS.map(m => get(m, "external_spam_probe")) },
  ], chartOpts({ x: 7.1, y: 1.55, w: 5.63, h: 4.6, barDir: "col", barGrouping: "clustered", chartColors: [HEX.amber, "F6C177"], showValue: true, dataLabelFormatCode: "0%", dataLabelPosition: "outEnd",
    valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: "0%", showLegend: true, legendPos: "b", showTitle: true, title: "Part des spams signalés comme phishing (seuil de validation)" }));
  text(s, "Les modèles confondent déjà en partie spam et smishing : les fusionner aurait masqué le problème.", 7.1, 6.2, 5.6, 0.55, { fontSize: 13, italic: true, color: HEX.muted });

  // ============================================================ 7. CONSTRUCTION DU DATASET (3 étapes)
  const boxes = [
    { t: "Sources", n: "5 971 lignes brutes", d: "Mendeley : 4 844 ham · 638 smishing · 489 spam", c: HEX.navy },
    { t: "Nettoyage", n: "5 971", d: "639 labels de casse fusionnés · 1 374 textes réparés · PII : 727 tél., 23 e-mails, 4 secrets", c: HEX.navy3 },
    { t: "Contrôle des labels", n: "− 74 lignes", d: "37 textes à la fois spam et smishing : groupe retiré", c: HEX.elec },
    { t: "Déduplication", n: "− 229 doublons", d: "189 smishing, 22 spam, 18 ham · quasi-doublons (cos ≥ 0,9) : 141 groupes, 334 SMS", c: HEX.elec },
    { t: "Corpus canonique", n: "5 668 SMS", d: "4 826 ham · 412 smishing · 430 spam", c: HEX.cyan },
    { t: "Dataset binaire", n: "5 238 SMS", d: "4 826 Legit + 412 Phishing (7,87 %) · spam → sonde", c: HEX.phish },
    { t: "Partitions groupées", n: "70 / 15 / 15", d: "Train 3 667 (288) · Val 785 (62) · Test 786 (62)", c: HEX.legit },
  ];
  const pos = [[0.6, 1.65], [3.7, 1.65], [6.8, 1.65], [9.9, 1.65], [9.9, 4.2], [6.8, 4.2], [3.7, 4.2]];
  const reveal = [2, 5, 7];
  reveal.forEach((k, st) => {
    s = deck.slide("construction", "CONTENT", { kicker: "2 · COLLECTE ET STRUCTURE DES DONNÉES", title: "Construction du dataset, étape par étape", step: `${st + 1}/3` });
    for (let i = 0; i < 7; i++) {
      const [x, y] = pos[i];
      if (i >= k) { card(pres, s, x, y, 2.83, 2.15, { fill: HEX.white, line: "E2E8F0" }); continue; }
      card(pres, s, x, y, 2.83, 2.15, { fill: HEX.soft });
      circleNum(pres, s, i + 1, x + 0.15, y + 0.15, 0.45, boxes[i].c, HEX.white, 14);
      text(s, boxes[i].t, x + 0.7, y + 0.15, 2.05, 0.45, { fontSize: 16, bold: true, color: HEX.navy, valign: "middle" });
      text(s, boxes[i].n, x + 0.15, y + 0.68, 2.55, 0.45, { fontSize: 19, bold: true, color: boxes[i].c });
      text(s, boxes[i].d, x + 0.15, y + 1.13, 2.6, 0.95, { fontSize: 12.5 });
      if (i > 0 && i < 4) arrow(pres, s, pos[i - 1][0] + 2.85, y + 1.07, x - 0.02, y + 1.07, HEX.elec, 2);
      if (i === 4) arrow(pres, s, 11.31, 3.82, 11.31, 4.18, HEX.elec, 2);
      if (i > 4) arrow(pres, s, pos[i - 1][0] - 0.02, y + 1.07, x + 2.85, y + 1.07, HEX.elec, 2);
    }
    if (st === 2) {
      card(pres, s, 0.6, 4.2, 2.83, 2.15, { fill: HEX.navy });
      text(s, "5 971 − 74 − 229 = 5 668", 0.75, 4.35, 2.55, 0.5, { fontSize: 15, bold: true, color: "67E8F9" });
      text(s, "5 668 − 430 spam = 5 238", 0.75, 4.85, 2.55, 0.5, { fontSize: 15, bold: true, color: "67E8F9" });
      text(s, "3 667 + 785 + 786 = 5 238", 0.75, 5.35, 2.55, 0.5, { fontSize: 15, bold: true, color: "67E8F9" });
      text(s, "Vérifié dans data_build_log.json", 0.75, 5.85, 2.55, 0.4, { fontSize: 11, color: "BFDBFE", italic: true });
    }
    text(s, "Ordre réel du code : les conflits de labels sont retirés avant la déduplication. Chaque groupe de quasi-doublons reste entier dans un seul split.", 0.6, 6.5, 12.1, 0.35, { fontSize: 12, color: HEX.muted, italic: true });
  });

  // ============================================================ 8. STRUCTURE CANONIQUE
  s = deck.slide("schema", "CONTENT", { kicker: "2 · COLLECTE ET STRUCTURE DES DONNÉES", title: "La structure canonique d'une observation" });
  card(pres, s, 0.6, 1.55, 12.13, 0.85, { fill: HEX.navy });
  text(s, [{ text: "text  ", options: { bold: true, color: "67E8F9" } }, { text: "« WINNER!! Your bank acc0unt is on hold & a £900 refund awaits. Call <phone> or visit www.secure-refund.top/verify , reply PIN: <secret> »", options: { color: HEX.white, fontFace: "Courier New" } }],
    0.8, 1.6, 11.8, 0.75, { fontSize: 13, valign: "middle" });
  const groups = [
    ["Identité et traçabilité", HEX.navy, [["id", "mdl_<ligne>, ext_<source>_<n>, rob_<n>"], ["source", "mendeley_smishing_2022, smishtank_2024…"], ["origin", "uci_sms_spam_2011 ou mendeley_other"], ["group_id", "groupe de quasi-doublons"], ["split", "train · val · test · external · robustness"]]],
    ["Cible", HEX.phish, [["label", "0 Legit · 1 Phishing · vide = spam"], ["label_original", "ham · smishing · spam (source)"], ["category", "catégorie SmishTank (Delivery…)"]]],
    ["Contexte", HEX.elec, [["channel", "sms"], ["language", "en"], ["is_synthetic", "0 réel · 1 synthétique"]]],
    ["Descripteurs (EDA)", HEX.legit, [["has_url · has_phone", "booléens calculés"], ["n_chars · n_tokens", "longueurs"]]],
  ];
  let gx = 0.6;
  const gw = [3.65, 3.0, 2.5, 2.58];
  groups.forEach(([t, c, f], gi) => {
    card(pres, s, gx, 2.6, gw[gi], 3.85, { fill: HEX.soft });
    text(s, t, gx + 0.18, 2.7, gw[gi] - 0.3, 0.42, { fontSize: 16, bold: true, color: c });
    f.forEach(([k, v], j) => {
      text(s, k, gx + 0.18, 3.18 + j * 0.64, gw[gi] - 0.3, 0.28, { fontSize: 14, bold: true, color: HEX.ink, fontFace: "Courier New" });
      text(s, v, gx + 0.18, 3.45 + j * 0.64, gw[gi] - 0.3, 0.32, { fontSize: 12, color: HEX.muted });
    });
    gx += gw[gi] + 0.17;
  });
  text(s, "Exemple fictif (écrit pour l'illustration). 16 colonnes, même schéma pour toutes les sources · Fichiers : corpus.csv, external_test.csv, robustness.csv, splits.csv.", 0.6, 6.55, 12.1, 0.35, { fontSize: 12, color: HEX.muted, italic: true });

  // ============================================================ 9. TEST EXTERNE
  s = deck.slide("externe_data", "CONTENT", { kicker: "2 · COLLECTE ET STRUCTURE DES DONNÉES", title: "Un test externe construit indépendamment du corpus" });
  const XB = D.external_build;
  titledCard(pres, s, 0.6, 1.6, 3.9, 1.75, "SmishTank (positifs)", `${int(XB.smishtank_raw_rows)} signalements → 950 smishing\nÉtats-Unis, 2022-2023 · 10 catégories (Account Alert, Delivery…)`, { fill: HEX.phishL, titleColor: HEX.phish });
  titledCard(pres, s, 0.6, 3.5, 3.9, 1.75, "ExAIS_SMS (négatifs)", `Seuls les SMS reçus : ${int(XB.after_empty_removed.exais_sms_2015)}\n304 lignes en conflit et 1 089 doublons retirés → 1 561 ham`, { fill: HEX.legitL, titleColor: HEX.legit });
  titledCard(pres, s, 0.6, 5.4, 3.9, 1.25, "ExAIS spam (sonde)", "1 251 spams : jamais dans les métriques binaires", { fill: HEX.amberL, titleColor: "92400E" });
  arrow(pres, s, 4.6, 2.45, 5.35, 3.6, HEX.elec, 2); arrow(pres, s, 4.6, 4.35, 5.35, 3.95, HEX.elec, 2);
  card(pres, s, 5.45, 2.65, 3.0, 2.3, { fill: HEX.navy });
  text(s, "2 511 SMS", 5.6, 2.8, 2.7, 0.6, { fontSize: 30, bold: true, color: HEX.white });
  text(s, "950 smishing + 1 561 legit\nprévalence 37,8 % (interne : 7,9 %)", 5.6, 3.45, 2.7, 0.9, { fontSize: 14, color: "BFDBFE" });
  text(s, "1 doublon exact avec le corpus (« Ok ») retiré · 0 quasi-doublon", 5.6, 4.3, 2.75, 0.6, { fontSize: 12, color: "67E8F9" });
  card(pres, s, 8.75, 1.6, 3.98, 2.35, { fill: HEX.soft });
  text(s, "Utilisé pour", 8.95, 1.72, 3.6, 0.4, { fontSize: 16, bold: true, color: HEX.legit });
  text(s, [{ text: "Mesurer la généralisation (une fois, à la fin)", options: { bullet: true, breakLine: true } }, { text: "Rappel SmishTank et fausses alertes ExAIS rapportés séparément", options: { bullet: true } }], 8.95, 2.15, 3.6, 1.7, { fontSize: 14, paraSpaceAfter: 6 });
  card(pres, s, 8.75, 4.1, 3.98, 2.55, { fill: HEX.redL });
  text(s, "Jamais utilisé pour", 8.95, 4.22, 3.6, 0.4, { fontSize: 16, bold: true, color: HEX.red });
  text(s, [{ text: "Entraîner", options: { bullet: true, breakLine: true } }, { text: "Régler les hyperparamètres", options: { bullet: true, breakLine: true } }, { text: "Choisir un seuil", options: { bullet: true, breakLine: true } }, { text: "Sélectionner un modèle", options: { bullet: true } }], 8.95, 4.65, 3.6, 1.9, { fontSize: 14, paraSpaceAfter: 4 });
  text(s, "Mêmes fonctions de nettoyage que le corpus.", 5.45, 5.15, 3.1, 0.5, { fontSize: 12, color: HEX.muted, italic: true });

  // ============================================================ 10. COMBIEN DE DONNÉES ?
  s = deck.slide("quantite", "CONTENT", { kicker: "2 · COLLECTE ET STRUCTURE DES DONNÉES", title: "5 238 messages, 412 positifs : est-ce suffisant ?" });
  const LC = D.learning_curves, fracs = [0.1, 0.25, 0.5, 0.75, 1.0];
  const lcv = (m, k) => fracs.map(f => LC.find(r => r.model === m && Math.abs(r.fraction - f) < 1e-9)[k]);
  s.addChart(pres.charts.LINE, MODELS.map(m => ({ name: MODEL[m].name, labels: ["10 %", "25 %", "50 %", "75 %", "100 %"], values: lcv(m, "val_ap") })),
    chartOpts({ x: 0.6, y: 1.55, w: 7.2, h: 4.75, chartColors: MODELS.map(m => MODEL[m].color), lineSize: 3, lineDataSymbol: "circle", lineDataSymbolSize: 8,
      valAxisMinVal: 0.85, valAxisMaxVal: 1.0, valAxisLabelFormatCode: "0.00", showLegend: true, legendPos: "b", showTitle: true, title: "AP de validation selon la part du train utilisée (3 tirages groupés)",
      showCatAxisTitle: true, catAxisTitle: "Part du train (100 % = 3 667 SMS, 288 smishing)", catAxisTitleFontSize: 12, catAxisTitleColor: HEX.muted }));
  const qa = [["LR sature dès 25 %", "≈ 71 smishing suffisent : AP 0,990 à 25 % comme à 100 %.", HEX.lr],
    ["Les réseaux ont besoin de tout", "SimpleRNN 0,880 → 0,982 ; LSTM 0,878 → 0,984 ; MLP dépasse la LR à partir de 50 %.", HEX.elec],
    ["70 / 15 / 15", "62 positifs en validation et en test. En 80/10/10, il n'en resterait qu'environ 41 par partition.", HEX.navy],
    ["Pas de rééquilibrage artificiel", "On garde la prévalence réelle (7,9 %) ; le déséquilibre est traité par la métrique, le seuil et pos_weight.", HEX.phish]];
  qa.forEach(([t, b, c], i) => {
    card(pres, s, 8.1, 1.55 + i * 1.22, 4.63, 1.1, { fill: HEX.soft });
    s.addShape(pres.shapes.OVAL, { x: 8.25, y: 1.72 + i * 1.22, w: 0.22, h: 0.22, fill: { color: c }, line: { type: "none" } });
    text(s, t, 8.6, 1.62 + i * 1.22, 4.0, 0.36, { fontSize: 15, bold: true, color: HEX.navy });
    text(s, b, 8.6, 1.97 + i * 1.22, 4.0, 0.65, { fontSize: 12.5 });
  });
  text(s, "En distribution, la quantité n'est pas le facteur limitant de la LR ; la diversité des données l'est (voir section 10).", 0.6, 6.45, 12.1, 0.35, { fontSize: 13, italic: true, color: HEX.muted });

  // ============================================================ 11. DÉSÉQUILIBRE & PROVENANCE
  deck.addSection("3 · Analyse exploratoire");
  s = deck.slide("desequilibre", "CONTENT", { kicker: "3 · ANALYSE EXPLORATOIRE DES DONNÉES", title: "Un corpus déséquilibré et dominé par une source de 2011" });
  stat(s, "11,7 : 1", "SMS légitimes pour 1 smishing (7,87 % de positifs)", 0.6, 1.55, 3.6, HEX.phish, 44, 14);
  stat(s, "53 %", "des smishing (219 / 412) viennent de la collection UCI de 2011", 0.6, 3.1, 3.6, HEX.elec, 44, 14);
  stat(s, "91 %", "du ham (4 375 / 4 826) aussi : SMS d'étudiants de Singapour (« lor », « ü »)", 0.6, 4.65, 3.6, HEX.navy, 44, 14);
  const oc = E.origin_counts;
  s.addChart(pres.charts.BAR, [
    { name: "UCI SMS Spam Collection (2011)", labels: ["Ham", "Smishing", "Spam"], values: [oc["uci_sms_spam_2011/ham"], oc["uci_sms_spam_2011/smishing"], oc["uci_sms_spam_2011/spam"]] },
    { name: "Autres sources Mendeley", labels: ["Ham", "Smishing", "Spam"], values: [oc["mendeley_other/ham"], oc["mendeley_other/smishing"], oc["mendeley_other/spam"]] },
  ], chartOpts({ x: 4.5, y: 1.55, w: 8.23, h: 4.85, barDir: "bar", barGrouping: "percentStacked", chartColors: [HEX.navy3, HEX.cyan], showValue: true, dataLabelPosition: "ctr", dataLabelColor: HEX.white, dataLabelFontSize: 13,
    showLegend: true, legendPos: "b", showTitle: true, title: "Provenance par classe (ham 4 826 · smishing 412 · spam 430)", valAxisLabelFormatCode: "0%", catAxisLabelFontSize: 14 }));
  text(s, "Conséquence : le smishing appris est surtout britannique, ancien et orienté numéro surtaxé.", 0.6, 6.45, 12, 0.35, { fontSize: 13, italic: true, color: HEX.muted });

  // ============================================================ 12. LONGUEURS & VOCABULAIRE
  s = deck.slide("longueurs", "CONTENT", { kicker: "3 · ANALYSE EXPLORATOIRE DES DONNÉES", title: "Longueur et vocabulaire : le choix de max_len et min_freq" });
  const tr = E.truncation_rate_train, trp = E.truncation_rate_train_phishing, ks = ["16", "24", "32", "48", "64", "80", "96", "128"];
  s.addChart(pres.charts.LINE, [
    { name: "Tous les SMS du train", labels: ks, values: ks.map(k => tr[k]) },
    { name: "Smishing du train", labels: ks, values: ks.map(k => trp[k]) },
  ], chartOpts({ x: 0.6, y: 1.55, w: 6.0, h: 3.9, chartColors: [HEX.navy, HEX.phish], lineSize: 3, lineDataSymbol: "circle", lineDataSymbolSize: 7,
    valAxisLabelFormatCode: "0%", valAxisMinVal: 0, valAxisMaxVal: 1, showLegend: true, legendPos: "b", showTitle: true, title: "Part des messages tronqués selon max_len",
    showCatAxisTitle: true, catAxisTitle: "max_len (tokens)", catAxisTitleFontSize: 12, catAxisTitleColor: HEX.muted }));
  const oov = E.oov_by_min_freq, mfs = ["1", "2", "3", "5"];
  s.addChart(pres.charts.BAR, [
    { name: "Validation", labels: mfs.map(k => `min_freq ${k}\n(${int(oov[k].vocab_size)} mots)`), values: mfs.map(k => oov[k].oov_val) },
    { name: "SmishTank", labels: mfs.map(k => `min_freq ${k}\n(${int(oov[k].vocab_size)} mots)`), values: mfs.map(k => oov[k].oov_external_smishtank) },
    { name: "Ham ExAIS", labels: mfs.map(k => `min_freq ${k}\n(${int(oov[k].vocab_size)} mots)`), values: mfs.map(k => oov[k].oov_external_exais_ham) },
  ], chartOpts({ x: 6.85, y: 1.55, w: 5.88, h: 3.9, barDir: "col", barGrouping: "clustered", chartColors: [HEX.navy3, HEX.phish, HEX.legit], showValue: true, dataLabelFormatCode: "0%", dataLabelPosition: "outEnd", dataLabelFontSize: 9,
    valAxisLabelFormatCode: "0%", valAxisMinVal: 0, valAxisMaxVal: 0.3, showLegend: true, legendPos: "b", showTitle: true, title: "Taux de tokens hors vocabulaire (OOV)", catAxisLabelFontSize: 10 }));
  const lk = [["Médiane", "13 tokens (ham) · 29 (smishing)"], ["max_len = 64", "0,98 % des SMS tronqués, 0 smishing"], ["min_freq = 2", "2 874 mots + <pad> + <oov> = 2 876"], ["OOV ×2 à ×2,6", "8,5 % en validation, 17,2 % SmishTank, 22,1 % ExAIS"]];
  lk.forEach(([t, b], i) => { card(pres, s, 0.6 + i * 3.07, 5.62, 2.87, 1.05, { fill: HEX.soft }); text(s, t, 0.75 + i * 3.07, 5.68, 2.6, 0.38, { fontSize: 15, bold: true, color: HEX.elec }); text(s, b, 0.75 + i * 3.07, 6.05, 2.6, 0.55, { fontSize: 12.5 }); });

  // ============================================================ 13. DOMAIN SHIFT URL / TÉLÉPHONE
  s = deck.slide("shift_url", "CONTENT", { kicker: "3 · ANALYSE EXPLORATOIRE DES DONNÉES", title: "Le smishing a changé de forme : du numéro surtaxé au lien" });
  const u = E.url_rate_by_class, ph = E.phone_rate_by_class, ue = E.url_rate_external, pe = E.phone_rate_external;
  s.addChart(pres.charts.BAR, [
    { name: "Smishing corpus (2011-2021)", labels: ["Contient une URL", "Contient un téléphone"], values: [u.smishing, ph.smishing] },
    { name: "Smishing SmishTank (2022-23)", labels: ["Contient une URL", "Contient un téléphone"], values: [ue["smishtank_2024/smishing"], pe["smishtank_2024/smishing"]] },
    { name: "Ham corpus", labels: ["Contient une URL", "Contient un téléphone"], values: [u.ham, ph.ham] },
    { name: "Ham ExAIS (2014-15)", labels: ["Contient une URL", "Contient un téléphone"], values: [ue["exais_sms_2015/ham"], pe["exais_sms_2015/ham"]] },
  ], chartOpts({ x: 0.6, y: 1.55, w: 7.6, h: 5.0, barDir: "col", barGrouping: "clustered", chartColors: [HEX.phish, HEX.red, HEX.legit, "86EFAC"], showValue: true, dataLabelFormatCode: "0.0%", dataLabelPosition: "outEnd",
    valAxisLabelFormatCode: "0%", valAxisMinVal: 0, valAxisMaxVal: 1, showLegend: true, legendPos: "b", catAxisLabelFontSize: 14 }));
  const sh = [["73,8 % → 9,2 %", "smishing avec numéro de téléphone : corpus → SmishTank", HEX.red],
    ["21,4 % → 84,5 %", "smishing avec lien : corpus → SmishTank", HEX.phish],
    ["0,1 % → 15,5 %", "ham avec numéro : corpus → ExAIS. Le raccourci « numéro = arnaque » crée des fausses alertes.", HEX.legit],
    [".uk → .info, .ly, .top", "domaines les plus fréquents des liens", HEX.navy]];
  sh.forEach(([v, b, c], i) => {
    text(s, v, 8.5, 1.6 + i * 1.25, 4.2, 0.5, { fontSize: 22, bold: true, color: c });
    text(s, b, 8.5, 2.1 + i * 1.25, 4.2, 0.65, { fontSize: 13 });
  });
  text(s, "Mesuré avant tout modèle (eda_summary.json).", 8.5, 6.45, 4.2, 0.3, { fontSize: 11, italic: true, color: HEX.muted });

  // ============================================================ 14. ARTEFACTS & BIAIS
  s = deck.slide("artefacts", "CONTENT", { kicker: "3 · ANALYSE EXPLORATOIRE DES DONNÉES", title: "Artefacts et raccourcis à ne pas apprendre" });
  const art = [["Tabulation initiale (OCR)", "19,6 % des smishing bruts, 0,1 % des ham", "Supprimée : indice de source, pas de contenu", HEX.red],
    ["« &lt;#&gt; » (corpus NUS)", "présent uniquement dans le ham", "Décodé en <num> : sinon « lt » et « gt » signalent Legit", HEX.red],
    ["Doublons", "189 smishing en double sur 638 (30 %)", "Retirés + quasi-doublons groupés : pas de fuite train → test", HEX.amber],
    ["« £ » et numéros", "£ : 28,8 % des smishing contre 0,1 % des ham", "Conservés : corrélation réelle, mais raccourci mesuré", HEX.amber]];
  art.forEach(([t, a, b, c], i) => {
    const x = 0.6 + (i % 2) * 3.55, y = 1.55 + Math.floor(i / 2) * 2.05;
    card(pres, s, x, y, 3.4, 1.9, { fill: HEX.soft });
    text(s, t, x + 0.18, y + 0.12, 3.1, 0.4, { fontSize: 15, bold: true, color: c });
    text(s, a, x + 0.18, y + 0.55, 3.1, 0.6, { fontSize: 13 });
    text(s, b, x + 0.18, y + 1.15, 3.1, 0.65, { fontSize: 12.5, color: HEX.navy, italic: true });
  });
  card(pres, s, 7.9, 1.55, 4.83, 4.0, { fill: HEX.white, line: HEX.line });
  text(s, "Tokens les plus distinctifs (log-ratio)", 8.1, 1.65, 4.5, 0.4, { fontSize: 15, bold: true, color: HEX.navy });
  const tp = ["claim", "prize", "won", "<phone>", "guaranteed", "ppm", "£", "awarded"], tl = ["how", "my", "then", "come", "got", "but", "ü", "lor"];
  text(s, "Phishing", 8.1, 2.1, 2, 0.3, { fontSize: 13, bold: true, color: HEX.phish });
  tp.forEach((t, i) => pill(pres, s, t, 8.1 + (i % 4) * 1.13, 2.45 + Math.floor(i / 4) * 0.48, 1.05, 0.38, HEX.phishL, HEX.phish, 12, true));
  text(s, "Legit", 8.1, 3.5, 2, 0.3, { fontSize: 13, bold: true, color: HEX.legit });
  tl.forEach((t, i) => pill(pres, s, t, 8.1 + (i % 4) * 1.13, 3.85 + Math.floor(i / 4) * 0.48, 1.05, 0.38, HEX.legitL, HEX.legit, 12, true));
  text(s, "Le corpus est presque séparable par des mots-clés : une LR peut suffire… en distribution.", 8.1, 4.85, 4.5, 0.6, { fontSize: 12.5, italic: true, color: HEX.muted });
  card(pres, s, 0.6, 5.75, 12.13, 0.9, { fill: HEX.navy });
  text(s, "Ancienneté : 219 des 412 smishing datent de 2011 ; les autres sont des captures d'écran OCR d'environ 2019-2021. Le corpus n'est pas daté : pas de split temporel possible, d'où le test externe.", 0.8, 5.8, 11.8, 0.8, { fontSize: 14, color: HEX.white, valign: "middle" });
}

const notes = {
  titre: { time: "25 s", say: "Bonjour. Je présente Phish or Legit, une étude sur la détection du smishing, c'est-à-dire le phishing par SMS. J'ai comparé quatre modèles de complexité croissante : une régression logistique, un MLP, un SimpleRNN et un LSTM. La question n'est pas seulement « lequel est le meilleur », mais « est-ce que la complexité aide vraiment, en particulier sur des messages qu'aucun modèle n'a jamais vus ».", numbers: "4 modèles, 1 protocole commun, 1 test externe.", args: "Le titre annonce les deux axes : performance (interne) et généralisation (externe).", transition: "Voici comment la présentation est organisée.", objections: "—" },
  roadmap: { time: "25 s", say: "La présentation suit dix démarches, du problème jusqu'à l'application réelle. Je ne vais pas faire quatre exposés séparés sur quatre modèles : c'est une seule histoire. Les données d'abord, puis les représentations, les architectures, un protocole équitable, des résultats internes très bons… et enfin le moment clé, la section 10, où l'on teste les modèles sur des données venues d'ailleurs.", numbers: "10 démarches ; la 10ᵉ (orange) est le point culminant.", args: "Annoncer la question de recherche dès le départ permet au jury de juger chaque choix à l'aune de cette question.", transition: "Commençons par définir précisément ce qu'on cherche à détecter.", objections: "« Pourquoi dix démarches ? » — C'est la structure demandée ; elle suit les phases réellement exécutées (audit, données, EDA, protocole, modèles, évaluation, conclusion)." },
  definitions: { time: "30 s", say: "Le phishing est une fraude par tromperie. Quand il passe par SMS, on parle de smishing : c'est notre classe positive. Il ne faut pas le confondre avec le spam, qui veut vendre quelque chose mais ne vole rien, ni avec les SMS légitimes, qu'on appelle ham. En usage réel, le système lit un SMS, produit un score entre 0 et 1, le compare à un seuil, et affiche une alerte. Il ne bloque rien : c'est l'humain qui décide.", numbers: "y = 1 smishing ; y = 0 legit ; spam exclu.", args: "Une définition opérationnelle est nécessaire : elle fixe ce que les labels mesurent. Le scénario d'aide à la décision justifie qu'on s'intéresse aux fausses alertes autant qu'au rappel.", transition: "Formalisons maintenant le problème et nos hypothèses.", objections: "« Le spam n'est-il pas aussi dangereux ? » — Il peut être agaçant ou trompeur, mais il ne cherche pas à voler des identifiants ou de l'argent par usurpation. Mélanger les deux brouille la mesure (c'était l'erreur de la v1)." },
  hypotheses: { time: "30 s", say: "Formellement, c'est une classification binaire : un modèle produit un logit z, la sigmoïde le transforme en score, et un seuil τ choisi sur la validation donne la décision. La difficulté, c'est le déséquilibre : 7,9 % de positifs. J'ai trois hypothèses : la non-linéarité aide-t-elle ? la séquence et la mémoire aident-elles ? et surtout, un bon score interne se transfère-t-il à des données externes ? Je ne suppose pas que le Deep Learning gagne : chaque hypothèse peut être réfutée.", numbers: "P(y = 1) = 7,9 % ; ratio 11,7 : 1.", args: "Les comparaisons par paires isolent un facteur : LR → MLP change seulement la non-linéarité (mêmes features TF-IDF) ; SimpleRNN → LSTM change seulement la mémoire (mêmes tokens, même vocabulaire).", transition: "Pour tester ces hypothèses, il faut d'abord des données propres. Voyons d'où elles viennent.", objections: "« Pourquoi la sigmoïde et pas un softmax ? » — Avec une seule classe positive, la sigmoïde sur un logit est équivalente à un softmax à deux classes et a moins de paramètres." },
  sources: { time: "25 s", say: "J'utilise quatre sources, chacune avec un rôle précis. Le corpus Mendeley, sous licence CC BY 4.0, sert à l'entraînement, à la validation et au test interne. SmishTank fournit des smishing récents signalés aux États-Unis, et ExAIS des SMS légitimes reçus au Nigeria : ensemble, ils forment le test externe. Enfin, des cas synthétiques servent uniquement de tests de robustesse qualitatifs. Les données réelles et synthétiques ne sont jamais mélangées pour décider.", numbers: "Mendeley 5 971 → 5 668 ; SmishTank 1 062 → 950 ; ExAIS 1 561 ham + 1 251 spam ; synthétique 40 + 1 548.", args: "Provenance traçable par SHA-256. Les jeux sans licence explicite ne sont pas redistribués : ils se reconstruisent par script, et les rapports ne contiennent aucun texte externe (vérifié par un test automatique).", transition: "Pourquoi avoir séparé le spam du phishing ? C'est un choix important.", objections: "« Pourquoi un miroir et pas le site officiel ? » — Le téléchargement Mendeley passe par un challenge Cloudflare qu'on ne doit pas contourner ; le miroir SMISH_DT a exactement les effectifs officiels (4 844 / 489 / 638) et l'empreinte est documentée." },
  spam: { time: "25 s", say: "Le spam veut vendre ; le smishing veut voler. La première version du lab avait renommé 300 spams en « phish » : la classe positive mélangeait deux phénomènes. Dans la v2, la tâche est strictement ham contre smishing. Les spams restent dans les fichiers et servent de sonde. Et la sonde est parlante : selon le modèle, 57 à 73 % des spams du corpus sont signalés comme phishing. Les modèles confondent déjà en partie les deux ; les fusionner aurait caché ce problème.", numbers: "430 spams exclus ; 37 textes en conflit spam/smishing ; 57-73 % des spams du corpus signalés ; 24-39 % des spams ExAIS.", args: "Exclure plutôt que fusionner garde une définition de construit propre, et la sonde permet quand même de mesurer la confusion.", transition: "Voyons maintenant comment le dataset a été construit, étape par étape.", objections: "« Pourquoi ne pas faire une tâche à 3 classes ? » — La question porte sur le phishing ; une tâche à 3 classes est une extension possible, mais la frontière spam/smishing est floue dans les labels (37 conflits, 13 groupes mixtes)." },
  construction: { time: "35 s (3 clics)", say: "Étape 1 : on part de 5 971 lignes brutes. Le nettoyage fusionne les labels écrits avec une casse différente, répare 1 374 textes et masque les données personnelles. Étape 2 : 37 textes étaient étiquetés à la fois spam et smishing ; on retire tout le groupe. Puis on retire 229 doublons exacts, dont 189 smishing, et on regroupe les quasi-doublons. On obtient le corpus canonique de 5 668 SMS. Étape 3 : on exclut le spam pour la tâche binaire : 5 238 messages, dont 412 smishing. Enfin, un split 70/15/15 stratifié et groupé donne 3 667, 785 et 786 messages.", numbers: "5 971 − 74 − 229 = 5 668 ; − 430 spam = 5 238 ; 3 667 + 785 + 786 = 5 238 ; 141 groupes de quasi-doublons (334 SMS).", args: "Le regroupement des quasi-doublons (cosinus ≥ 0,9 sur des n-grammes de caractères) empêche qu'un même gabarit soit à la fois en train et en test : c'est une source de fuite classique dans les corpus de spam.", transition: "Chaque message suit ensuite une structure commune.", objections: "« Pourquoi retirer autant de smishing en doublon ? » — 189 des 638 smishing bruts étaient des copies exactes ; les garder aurait gonflé artificiellement les scores et créé des fuites entre partitions." },
  schema: { time: "10 s", say: "Toutes les sources sont converties dans un même schéma de 16 colonnes : identité et traçabilité, cible, contexte et descripteurs. Le label vaut 0 ou 1, et il est vide pour le spam. Le label d'origine est conservé, et chaque message a un identifiant de groupe et de partition.", numbers: "16 colonnes ; label vide = spam.", args: "Un schéma canonique rend l'évaluation externe possible avec exactement les mêmes fonctions, et garde la provenance de chaque ligne.", transition: "Ce schéma a permis de construire un test externe totalement indépendant.", objections: "« Les noms propres sont-ils anonymisés ? » — Non, pas de NER fiable sur ce type de texte ; c'est noté dans les limites. Les numéros, e-mails et secrets le sont." },
  externe_data: { time: "20 s", say: "Le test externe combine 950 smishing récents de SmishTank et 1 561 SMS légitimes reçus au Nigeria. On a vérifié le recouvrement avec le corpus : un seul doublon, un simple « Ok », retiré. La prévalence y est de 37,8 %, contre 7,9 % en interne. Point essentiel : ce test n'a servi qu'une fois, à la fin. Jamais pour entraîner, régler, seuiller ou sélectionner. Et le spam ExAIS n'entre pas dans les métriques binaires : c'est uniquement une sonde.", numbers: "2 511 SMS ; 950 / 1 561 ; prévalence 37,8 % ; 1 doublon retiré, 0 quasi-doublon.", args: "Comme positifs et négatifs viennent de sources différentes, on rapporte séparément le rappel sur SmishTank et le taux de fausses alertes sur ExAIS.", transition: "Avant d'explorer les données, une question naturelle : 5 238 messages, est-ce assez ?", objections: "« Votre test externe est-il représentatif de la production ? » — Non, et je ne le prétends pas : il est composite (deux pays, deux époques). C'est un test de généralisation, pas une estimation de performance en production." },
  quantite: { time: "20 s", say: "Pour savoir si la quantité suffit, on regarde les courbes d'apprentissage. La régression logistique sature dès 25 % du train, soit environ 70 smishing. Les réseaux, eux, progressent jusqu'à 100 %. Donc pour la LR, plus de données identiques n'aideraient pas ; pour les réseaux, si. Le split 70/15/15 garde 62 positifs en validation et en test, assez pour l'early stopping et le choix du seuil. Et on ne rééquilibre pas artificiellement : on garde la prévalence réelle.", numbers: "LR AP val 0,973 (10 %) → 0,990 (25 %) ; SimpleRNN 0,880 → 0,982 ; LSTM 0,878 → 0,984 ; MLP 0,954 → 0,997.", args: "5 238 n'est pas un nombre choisi : c'est tout ce qui reste après nettoyage. Les courbes montrent que la diversité, plus que le volume, sera le facteur limitant.", transition: "Explorons maintenant ces données plus en détail.", objections: "« Pourquoi pas SMOTE ou un sous-échantillonnage ? » — Cela changerait la prévalence et la calibration ; SMOTE sur du texte crée des points peu réalistes. On traite le déséquilibre avec l'AP, le seuil de validation et pos_weight (testé comme hyperparamètre)." },
  desequilibre: { time: "20 s", say: "Le premier constat de l'EDA, c'est le déséquilibre : 11,7 messages légitimes pour un smishing. Le second, c'est la provenance : plus de la moitié des smishing et 91 % des messages légitimes viennent de la collection UCI de 2011, avec un style très marqué d'étudiants de Singapour. Le modèle apprend donc surtout un smishing britannique, ancien, à numéro surtaxé.", numbers: "11,7 : 1 ; 219 / 412 smishing UCI ; 4 375 / 4 826 ham UCI.", args: "Un biais de source peut être appris à la place du concept : c'est ce qu'il faudra vérifier sur des données externes.", transition: "Regardons la forme des messages : leur longueur et leur vocabulaire.", objections: "« Le déséquilibre explique-t-il les résultats ? » — Il explique le choix des métriques et des seuils ; il n'explique pas la chute externe, qui vient du décalage de domaine." },
  longueurs: { time: "20 s", say: "Les smishing sont plus longs : médiane de 29 tokens contre 13. À gauche, la part de messages tronqués selon max_len : à 64, moins de 1 % des messages sont coupés, et aucun smishing. À droite, le taux de mots inconnus. Avec min_freq = 2, le vocabulaire fait 2 876 entrées. Le taux d'OOV double sur SmishTank et dépasse 22 % sur ExAIS : le décalage de domaine est visible avant même d'entraîner un modèle.", numbers: "max_len 64 → 0,98 % tronqués ; min_freq 2 → 2 876 entrées ; OOV 8,5 % / 17,2 % / 22,1 %.", args: "Les deux hyperparamètres de la branche séquentielle sont justifiés par des percentiles mesurés sur le train seul.", transition: "Un autre décalage, encore plus net, concerne les URL et les numéros.", objections: "« Pourquoi pas min_freq = 1 ? » — Le vocabulaire passerait à 6 195 types, majoritairement des hapax impossibles à apprendre ; le gain d'OOV externe (17,2 % → 12,7 %) ne compense pas le bruit." },
  shift_url: { time: "30 s", say: "C'est le graphique le plus important de l'EDA. Dans le corpus, les smishing contiennent un numéro de téléphone dans 74 % des cas, et une URL dans 21 %. Dans SmishTank, c'est l'inverse : 85 % d'URL et 9 % de numéros. Le smishing est passé du numéro surtaxé au lien court. Et côté légitime, les SMS nigérians contiennent 15 % de numéros, contre 0,1 % dans le ham du corpus : un modèle qui a appris « numéro = arnaque » va produire des fausses alertes.", numbers: "Téléphone : 73,8 % → 9,2 % ; URL : 21,4 % → 84,5 % ; ham avec numéro 0,1 % → 15,5 %.", args: "Ce décalage est mesuré avant tout modèle ; il prédit déjà la chute externe et ses deux formes : smishing manqués et fausses alertes.", transition: "Ces corrélations sont des raccourcis possibles ; d'autres sont de purs artefacts.", objections: "« Pourquoi ne pas retirer les numéros alors ? » — Ils sont masqués en <phone> ; leur présence reste une information réelle. Les retirer aurait été une modification arbitraire du signal ; on préfère mesurer l'effet (rappel sans numéro : 0,59-0,79)." },
  artefacts: { time: "20 s", say: "Certains indices sont de purs artefacts : une tabulation laissée par l'OCR dans 20 % des smishing, ou une entité HTML présente seulement dans le ham. Je les ai supprimés, sinon le modèle aurait appris la source et non le contenu. D'autres corrélations sont réelles, comme le symbole livre sterling : je les garde, mais je mesure leur effet. Les tokens les plus distinctifs montrent que le corpus est presque séparable par quelques mots-clés.", numbers: "Tabulation 19,6 % vs 0,1 % ; £ 28,8 % vs 0,1 % ; 189 doublons smishing sur 638.", args: "Distinction entre artefact (non textuel, supprimé) et corrélation réelle (conservée, mesurée).", transition: "Passons au prétraitement : le parcours d'un message dans le pipeline.", objections: "« Pourquoi ne pas retirer le symbole £ ? » — C'est un vrai indice dans la source ; le retirer serait une décision non justifiée. Son effet est discuté comme raccourci." },
};

module.exports = { build, notes };
