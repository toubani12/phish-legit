"""Génère Pitch_Oral_FR.md à partir des notes du présentateur (même source que le PPTX)."""
import json, re, sys
order = json.load(open(sys.argv[1])); notes = json.load(open(sys.argv[2])); out = sys.argv[3]
groups = []
for o in order:
    if groups and groups[-1]["id"] == o["id"]: groups[-1]["slides"].append(o["n"]); continue
    groups.append({"id": o["id"], "title": o["title"], "section": o["section"], "slides": [o["n"]]})
main = [g for g in groups if not g["id"].startswith("a_") and g["id"] != "annexes"]
L = ["# Pitch oral — Phish or Legit (15 minutes)", "",
     "Document généré à partir des notes du présentateur du fichier `Phish_or_Legit_Final.pptx` (mêmes textes).",
     "Durée cible : **15:00** pour les diapositives principales. Les annexes ne sont pas présentées : elles servent aux questions.", "",
     "**Message central** : des performances internes élevées ne garantissent pas une bonne généralisation sur des données externes. Le modèle le plus complexe n'est pas nécessairement le plus adapté.", "",
     "## Minutage", "", "| # | Diapositive(s) | Titre | Temps | Cumul |", "|---|---|---|---|---|"]
cum = 0
for k, g in enumerate(main, 1):
    t = notes[g["id"]]["time"]; s = int(re.match(r"(\d+)", t).group(1)); cum += s
    sl = f"{g['slides'][0]}" if len(g["slides"]) == 1 else f"{g['slides'][0]}–{g['slides'][-1]}"
    L.append(f"| {k} | {sl} | {g['title'] or g['id']} | {t} | {cum // 60}:{cum % 60:02d} |")
L += ["", "Conseils : les diapositives à étapes (construction du dataset, pipeline, embeddings, SimpleRNN, LSTM, seuil) s'enchaînent par simples clics ; ne pas commenter chaque étape plus longtemps qu'indiqué. Si le temps manque, raccourcir les sections 6 et 8, jamais la séquence 10 (A → B → C → D).", ""]
sec = None
for k, g in enumerate(main, 1):
    if g["section"] != sec:
        sec = g["section"]; L += [f"## {sec}", ""]
    n = notes[g["id"]]
    sl = f"diapositive {g['slides'][0]}" if len(g["slides"]) == 1 else f"diapositives {g['slides'][0]} à {g['slides'][-1]}"
    L += [f"### {k}. {g['title'] or g['id']} ({sl})", "", f"**Temps recommandé :** {n['time']}", "",
          f"**Ce que je dis :**", "", f"> {n['say']}", "",
          f"**Chiffres à retenir :** {n['numbers']}", "", f"**Arguments scientifiques :** {n['args']}", "",
          f"**Transition :** {n['transition']}", "", f"**Objections possibles du professeur :** {n['objections']}", ""]
open(out, "w").write("\n".join(L))
print("ok", len(main), "sections; total", cum, "s")
