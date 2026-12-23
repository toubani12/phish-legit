"""Extrait TOUS les chiffres de la présentation depuis les fichiers bruts du projet (lecture seule).
Usage : python extract_data.py <dossier 04_phish_or_legit> <sortie deck_data.json>"""
import json, sys
from pathlib import Path
import pandas as pd

P = Path(sys.argv[1]); M = P / "reports/metrics"; A = P / "artifacts"
MODELS = ["logreg", "mlp", "simplernn", "lstm"]
D = {}
D["data_build"] = json.loads((M / "data_build_log.json").read_text())
D["external_build"] = json.loads((M / "external_build_log.json").read_text())
eda = json.loads((M / "eda_summary.json").read_text()); D["eda"] = eda
D["thresholds"] = {m: json.loads((A / "thresholds.json").read_text())[m]["val_f1_optimal"] for m in MODELS}
D["configs"] = {m: json.loads((A / f"models/{m}.json").read_text())["cfg"] for m in MODELS}
D["experiment"] = json.loads((P / "configs/experiment.json").read_text())

s = pd.read_csv(M / "summary_metrics.csv")
def summ(set_, rule, variant="optimized"):
    out = {}
    for m in MODELS:
        r = s[(s.set == set_) & (s.model == m) & (s.variant == variant) & (s.threshold_rule == rule)].iloc[0]
        out[m] = {k.replace("_mean", ""): (None if pd.isna(r[k]) else float(r[k])) for k in s.columns if k.endswith("_mean") or k.endswith("_std")}
    return out
D["summary"] = {f"{st}/{ru}/{va}": summ(st, ru, va) for st in ("val", "test", "external") for ru in ("val_opt", "0.5") for va in ("optimized", "baseline")}

b = pd.read_csv(M / "metrics_by_run.csv")
dep = b[(b.variant == "optimized") & (b.seed == 0)]
D["deployed"] = {f"{r.set}/{r.threshold_rule}/{r.model}": {k: (float(r[k]) if k not in ("tp", "fp", "tn", "fn", "n", "n_pos") else int(r[k]))
                 for k in ["threshold", "accuracy", "precision", "recall", "f1", "specificity", "fpr", "balanced_accuracy", "roc_auc",
                           "average_precision", "brier", "ece", "tp", "fp", "tn", "fn", "n", "n_pos"]} for _, r in dep.iterrows()}
D["ci"] = json.loads((M / "confidence_intervals_deployed.json").read_text())
D["mcnemar"] = pd.read_csv(M / "mcnemar_pairwise.csv").to_dict("records")
D["complexity"] = pd.read_csv(M / "complexity.csv").set_index("model").to_dict("index")
lc = pd.read_csv(M / "learning_curves.csv")
D["learning_curves"] = lc.groupby(["model", "fraction"])[["n_train", "n_train_pos", "train_ap", "val_ap", "val_f1_at_0.5", "val_best_f1", "external_ap"]].mean().reset_index().to_dict("records")
D["learning_curves_std"] = lc.groupby(["model", "fraction"])[["val_ap", "external_ap"]].std().reset_index().to_dict("records")
D["split_robustness"] = pd.read_csv(M / "split_robustness.csv").to_dict("records")
e = pd.read_csv(M / "external_breakdown.csv")
D["external_breakdown"] = e.to_dict("records")
D["conditions"] = pd.read_csv(M / "conditions_test.csv").to_dict("records")
D["spam_probe"] = pd.read_csv(M / "spam_probe.csv").to_dict("records")
D["robustness"] = pd.read_csv(M / "robustness_summary.csv").to_dict("records")
D["calibration"] = json.loads((M / "calibration_test.json").read_text())
D["selected_preprocessing"] = json.loads((M / "selected_preprocessing.json").read_text())
D["selected_configs"] = json.loads((M / "selected_configs.json").read_text())
search = {}
for m in MODELS:
    f = M / f"search_{m}.csv"
    if f.exists():
        d = pd.read_csv(f); col = [c for c in d.columns if "val_ap" in c or c == "ap"]
        search[m] = {"n": len(d), "columns": d.columns.tolist(), "ap_min": float(d[col[0]].min()) if col else None, "ap_max": float(d[col[0]].max()) if col else None}
D["search"] = search
h = json.loads((M / "training_histories.json").read_text())
D["training_histories_seed0"] = {k: v for k, v in h.items() if k.endswith("/optimized/0")}
D["manifest"] = json.loads((A / "manifest.json").read_text())
import math
def clean(o):
    if isinstance(o, float) and math.isnan(o): return None
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list): return [clean(v) for v in o]
    return o
Path(sys.argv[2]).write_text(json.dumps(clean(D), indent=1, ensure_ascii=False, default=float))
print("ok", len(json.dumps(D)))
