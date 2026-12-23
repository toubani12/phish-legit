// Shared palette, layouts and drawing helpers for the Phish or Legit deck.
const pptxgen = require("pptxgenjs");

const HEX = {
  navy: "0B1F3A", navy2: "132B50", navy3: "1C3A66", elec: "2563EB", cyan: "06B6D4", cyanL: "67E8F9",
  white: "FFFFFF", ink: "0F172A", muted: "64748B", line: "CBD5E1", soft: "F1F5F9", soft2: "E8EEF7",
  ice: "DBEAFE", legit: "16A34A", legitL: "DCFCE7", phish: "E8590C", phishL: "FFEDD5", red: "DC2626", redL: "FEE2E2",
  amber: "D97706", amberL: "FEF3C7",
  lr: "7C8DA6", mlp: "2563EB", rnn: "8B5CF6", lstm: "06B6D4",
};
const MODEL = {
  logreg: { name: "Logistic Regression", short: "LR", color: HEX.lr },
  mlp: { name: "MLP", short: "MLP", color: HEX.mlp },
  simplernn: { name: "SimpleRNN", short: "SimpleRNN", color: HEX.rnn },
  lstm: { name: "LSTM", short: "LSTM", color: HEX.lstm },
};
const MODELS = ["logreg", "mlp", "simplernn", "lstm"];

const THEME = {
  name: "Phish or Legit",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: HEX.ink, lt1: HEX.white, dk2: HEX.navy, lt2: HEX.soft,
    accent1: HEX.elec, accent2: HEX.cyan, accent3: HEX.legit, accent4: HEX.phish, accent5: HEX.rnn, accent6: HEX.lr,
    hlink: HEX.elec, folHlink: HEX.rnn,
  },
};

const W = 13.333, H = 7.5;
const FOOT = "Phish or Legit — Détection du smishing par NLP";

function makePres() {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE";
  pres.author = "Badr Eddine Toubani";
  pres.title = "Phish or Legit — Détection du smishing par NLP";
  pres.subject = "Étude comparative LR, MLP, SimpleRNN, LSTM : performance et généralisation";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  const C = pres.SchemeColor;

  pres.defineSlideMaster({
    title: "TITLE_DARK",
    background: { color: HEX.navy },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.25, w: 11.7, h: 1.5, fontSize: 46, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.95, w: 11.0, h: 1.1, fontSize: 22, color: "BFDBFE", valign: "top", align: "left", margin: 0 }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "SECTION",
    background: { color: HEX.navy },
    objects: [
      { placeholder: { options: { name: "kicker", type: "body", x: 0.8, y: 2.2, w: 11.5, h: 0.5, fontSize: 18, bold: true, color: "67E8F9", charSpacing: 3, align: "left", margin: 0 }, text: "" } },
      { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.8, w: 11.5, h: 1.2, fontSize: 40, bold: true, color: C.background1, valign: "top", align: "left", margin: 0 }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.1, w: 11.0, h: 1.2, fontSize: 20, color: "BFDBFE", valign: "top", align: "left", margin: 0 }, text: "" } },
    ],
    slideNumber: { x: 12.3, y: 7.0, w: 0.6, h: 0.3, fontSize: 11, color: "93A9C9", align: "right" },
  });
  pres.defineSlideMaster({
    title: "CONTENT",
    background: { color: HEX.white },
    objects: [
      { placeholder: { options: { name: "kicker", type: "body", x: 0.6, y: 0.28, w: 9, h: 0.32, fontSize: 12, bold: true, color: C.accent1, charSpacing: 2, align: "left", margin: 0 }, text: "" } },
      { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.6, w: 12.1, h: 0.75, fontSize: 32, bold: true, color: C.text2, valign: "middle", align: "left", margin: 0 }, text: "" } },
      { text: { text: FOOT, options: { x: 0.6, y: 7.02, w: 7, h: 0.3, fontSize: 10, color: HEX.muted, margin: 0 } } },
    ],
    slideNumber: { x: 12.3, y: 7.02, w: 0.6, h: 0.3, fontSize: 10, color: HEX.muted, align: "right" },
  });
  pres.defineSlideMaster({
    title: "CONTENT_DARK",
    background: { color: HEX.navy },
    objects: [
      { placeholder: { options: { name: "kicker", type: "body", x: 0.6, y: 0.28, w: 9, h: 0.32, fontSize: 12, bold: true, color: "67E8F9", charSpacing: 2, align: "left", margin: 0 }, text: "" } },
      { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.6, w: 12.1, h: 0.75, fontSize: 32, bold: true, color: C.background1, valign: "middle", align: "left", margin: 0 }, text: "" } },
      { text: { text: FOOT, options: { x: 0.6, y: 7.02, w: 7, h: 0.3, fontSize: 10, color: "93A9C9", margin: 0 } } },
    ],
    slideNumber: { x: 12.3, y: 7.02, w: 0.6, h: 0.3, fontSize: 10, color: "93A9C9", align: "right" },
  });
  return pres;
}

// ------------------------------------------------------------------ deck builder with notes bookkeeping
class Deck {
  constructor(pres, notes) { this.pres = pres; this.notes = notes; this.order = []; this.section = null; }
  addSection(title) { this.pres.addSection({ title }); this.section = title; }
  slide(id, master, { kicker, title, body, step } = {}) {
    const s = this.pres.addSlide({ masterName: master, sectionTitle: this.section });
    if (kicker) s.addText(kicker, { placeholder: "kicker" });
    if (title) s.addText(title, { placeholder: "title" });
    if (body) s.addText(body, { placeholder: "body" });
    const n = this.notes[id];
    if (!n) throw new Error("missing notes for " + id);
    s.addNotes(formatNotes(n, step));
    this.order.push({ id, title: title || "", step: step || null, section: this.section });
    return s;
  }
}

function formatNotes(n, step) {
  const L = [];
  if (step) L.push(`[Étape ${step}]`);
  if (n.time) L.push(`Temps : ${n.time}`);
  if (n.say) L.push(`\nCE QUE JE DIS :\n${n.say}`);
  if (n.numbers) L.push(`\nCHIFFRES À RETENIR :\n${n.numbers}`);
  if (n.args) L.push(`\nARGUMENTS SCIENTIFIQUES :\n${n.args}`);
  if (n.transition) L.push(`\nTRANSITION :\n${n.transition}`);
  if (n.objections) L.push(`\nOBJECTIONS POSSIBLES :\n${n.objections}`);
  return L.join("\n");
}

// ------------------------------------------------------------------ helpers (fresh option objects every call)
const fr = (x, d = 3) => (x === null || x === undefined) ? "–" : Number(x).toFixed(d).replace(".", ",");
const pct = (x, d = 1) => (Number(x) * 100).toFixed(d).replace(".", ",") + " %";
const int = (x) => Math.round(x).toLocaleString("fr-FR").replace(/\u202f|\u00a0/g, " ");

function shadow() { return { type: "outer", color: "000000", blur: 6, offset: 1.5, angle: 90, opacity: 0.12 }; }

function card(pres, s, x, y, w, h, opt = {}) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x, y, w, h, rectRadius: opt.r ?? 0.12,
    fill: { color: opt.fill ?? HEX.soft }, line: opt.line ? { color: opt.line, width: opt.lineW ?? 1 } : { type: "none" },
    shadow: opt.shadow ? shadow() : undefined, objectName: opt.name,
  });
}

function text(s, t, x, y, w, h, opt = {}) {
  s.addText(t, Object.assign({ x, y, w, h, margin: 0, fontSize: 16, color: HEX.ink, valign: "top", isTextBox: true, fit: undefined }, opt));
}

function titledCard(pres, s, x, y, w, h, title, body, opt = {}) {
  card(pres, s, x, y, w, h, opt);
  const pad = opt.pad ?? 0.2;
  text(s, title, x + pad, y + pad * 0.8, w - 2 * pad, 0.42, { fontSize: opt.titleSize ?? 17, bold: true, color: opt.titleColor ?? HEX.navy });
  if (body) text(s, body, x + pad, y + pad * 0.8 + 0.45, w - 2 * pad, h - pad * 1.6 - 0.45, { fontSize: opt.bodySize ?? 14, color: opt.bodyColor ?? HEX.ink, valign: "top", paraSpaceAfter: 4 });
}

function pill(pres, s, t, x, y, w, h, fill, color = HEX.white, fs = 13, bold = true) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: h / 2, fill: { color: fill }, line: { type: "none" } });
  text(s, t, x, y, w, h, { fontSize: fs, bold, color, align: "center", valign: "middle" });
}

function circleNum(pres, s, n, x, y, d, fill, color = HEX.white, fs = 14) {
  s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { type: "none" } });
  text(s, String(n), x, y, d, d, { fontSize: fs, bold: true, color, align: "center", valign: "middle" });
}

function arrow(pres, s, x1, y1, x2, y2, color = HEX.muted, width = 1.75, dash) {
  const x = Math.min(x1, x2), y = Math.min(y1, y2), w = Math.abs(x2 - x1), h = Math.abs(y2 - y1);
  s.addShape(pres.shapes.LINE, {
    x, y, w: Math.max(w, 0.0001), h: Math.max(h, 0.0001), flipH: x2 < x1, flipV: y2 < y1,
    line: { color, width, endArrowType: "triangle", dashType: dash },
  });
}

function line(pres, s, x1, y1, x2, y2, color = HEX.line, width = 1, dash) {
  const x = Math.min(x1, x2), y = Math.min(y1, y2), w = Math.abs(x2 - x1), h = Math.abs(y2 - y1);
  s.addShape(pres.shapes.LINE, { x, y, w: Math.max(w, 0.0001), h: Math.max(h, 0.0001), flipH: x2 < x1, flipV: y2 < y1, line: { color, width, dashType: dash } });
}

function stat(s, value, label, x, y, w, color = HEX.elec, vs = 40, ls = 13, labelColor = HEX.muted) {
  text(s, value, x, y, w, 0.75, { fontSize: vs, bold: true, color, valign: "bottom" });
  text(s, label, x, y + 0.8, w, 0.6, { fontSize: ls, color: labelColor });
}

function chartOpts(extra = {}) {
  return Object.assign({
    catAxisLabelColor: HEX.muted, valAxisLabelColor: HEX.muted, catAxisLabelFontSize: 12, valAxisLabelFontSize: 11,
    catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
    valGridLine: { color: "E2E8F0", size: 0.75 }, catGridLine: { style: "none" },
    catAxisLineShow: true, valAxisLineShow: false, catAxisLineColor: HEX.line,
    dataLabelFontSize: 11, dataLabelFontFace: "+mn-lt", dataLabelColor: HEX.ink,
    legendFontSize: 12, legendFontFace: "+mn-lt", legendColor: HEX.ink,
    titleFontFace: "+mn-lt", titleFontSize: 14, titleColor: HEX.navy,
  }, extra);
}

function modelChip(pres, s, m, x, y, w = 1.6, h = 0.36, fs = 13) {
  pill(pres, s, MODEL[m].name === "Logistic Regression" && w < 2 ? "Log. Regression" : MODEL[m].name, x, y, w, h, MODEL[m].color, HEX.white, fs);
}

// confusion matrix 2x2 drawn as shapes. cells: {tn,fp,fn,tp}
function confusion(pres, s, x, y, cell, c, opt = {}) {
  const lab = opt.labels ?? true, fs = opt.fs ?? 16;
  const off = lab ? 0.95 : 0;
  const top = lab ? 0.32 : 0;
  if (lab) {
    text(s, "Prédit Legit", x + off, y, cell, top, { fontSize: 11, color: HEX.muted, align: "center" });
    text(s, "Prédit Phish", x + off + cell, y, cell, top, { fontSize: 11, color: HEX.muted, align: "center" });
    text(s, "Vrai Legit", x, y + top, off - 0.05, cell, { fontSize: 11, color: HEX.muted, align: "right", valign: "middle" });
    text(s, "Vrai Phish", x, y + top + cell, off - 0.05, cell, { fontSize: 11, color: HEX.muted, align: "right", valign: "middle" });
  }
  const cells = [
    [c.tn, HEX.legitL, HEX.legit, "VN"], [c.fp, HEX.phishL, HEX.phish, "FP"],
    [c.fn, HEX.redL, HEX.red, "FN"], [c.tp, HEX.ice, HEX.elec, "VP"],
  ];
  cells.forEach(([v, f, tc, tag], i) => {
    const cx = x + off + (i % 2) * cell, cy = y + top + Math.floor(i / 2) * cell;
    s.addShape(pres.shapes.RECTANGLE, { x: cx, y: cy, w: cell, h: cell, fill: { color: f }, line: { color: HEX.white, width: 2 } });
    text(s, int(v), cx, cy + cell * 0.12, cell, cell * 0.55, { fontSize: fs, bold: true, color: tc, align: "center", valign: "middle" });
    text(s, tag, cx, cy + cell * 0.62, cell, cell * 0.3, { fontSize: 10, color: tc, align: "center", valign: "top" });
  });
}

module.exports = { HEX, MODEL, MODELS, THEME, W, H, makePres, Deck, fr, pct, int, card, text, titledCard, pill, circleNum, arrow, line, stat, chartOpts, modelChip, confusion, shadow };
