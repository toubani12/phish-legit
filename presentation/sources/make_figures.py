"""Courbes précision-rappel (modèles déployés, graine 0) aux couleurs de la présentation.
Usage : python make_figures.py <predictions.csv.gz> <dossier sortie>"""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

COL = {"logreg": "#7C8DA6", "mlp": "#2563EB", "simplernn": "#8B5CF6", "lstm": "#06B6D4"}
LAB = {"logreg": "Logistic Regression", "mlp": "MLP", "simplernn": "SimpleRNN", "lstm": "LSTM"}
p = pd.read_csv(sys.argv[1]); out = Path(sys.argv[2])
p = p[(p.variant == "optimized") & (p.seed == 0)]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15})
for st, title in (("test", "Test interne · 786 SMS · 62 smishing"), ("external", "Test externe · 2 511 SMS · 950 smishing")):
    fig, ax = plt.subplots(figsize=(7.2, 5.4), dpi=200)
    prev = None
    for m in COL:
        d = p[(p.set == st) & (p.model == m)]
        pr, rc, _ = precision_recall_curve(d.label, d.p)
        ap = average_precision_score(d.label, d.p); prev = d.label.mean()
        ax.step(rc, pr, where="post", color=COL[m], lw=2.6, label=f"{LAB[m]}  (AP {ap:.3f})".replace(".", ","))
    ax.axhline(prev, ls=":", color="#334155", lw=1.6, label=f"Hasard = prévalence ({prev:.3f})".replace(".", ","))
    ax.set_xlabel("Rappel (recall)"); ax.set_ylabel("Précision")
    ax.set_xlim(0, 1.01); ax.set_ylim(0, 1.03); ax.set_title(title, fontsize=15, color="#0F172A")
    ax.grid(alpha=.25); [ax.spines[s].set_visible(False) for s in ("top", "right")]
    ax.legend(loc="lower left", fontsize=11.5, frameon=True, framealpha=.92)
    fig.tight_layout(); fig.savefig(out / f"pr_{st}_fr.png"); plt.close(fig)
print("ok")
