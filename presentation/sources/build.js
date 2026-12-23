const fs = require("fs");
const path = require("path");
const L = require("./lib");
const { applyTheme } = require("/mnt/skills/public/pptx/scripts/apply_theme.js");

const D = JSON.parse(fs.readFileSync(path.join(__dirname, "deck_data.json")));
const FX = JSON.parse(fs.readFileSync("/mnt/user-data/uploads/Lab04_Phish_or_Legit_Guide/presentation/sources/forward_examples.json"));
const parts = (process.env.PARTS || "part1,part2,part3,appendix").split(",").map(p => require("./" + p));

(async () => {
  const pres = L.makePres();
  const notes = Object.assign({}, ...parts.map(p => p.notes));
  const deck = new L.Deck(pres, notes);
  for (const p of parts) p.build(deck, D, FX);
  const out = process.env.OUT || "Phish_or_Legit_Final.pptx";
  await pres.writeFile({ fileName: out });
  await applyTheme(out, L.THEME);
  fs.writeFileSync(out.replace(".pptx", "_order.json"), JSON.stringify(deck.order.map((o, i) => Object.assign({ n: i + 1 }, o)), null, 1));
  fs.writeFileSync(out.replace(".pptx", "_notes.json"), JSON.stringify(notes, null, 1));
  console.log("slides:", deck.order.length, "->", out);
})();
