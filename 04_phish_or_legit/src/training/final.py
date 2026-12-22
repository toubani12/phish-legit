"""Final training: baseline and optimised version of the 4 models, several seeds, predictions on every set.

Run:  python -m src.training.final            (after src.training.search)

* Neural networks: 5 seeds (configs/experiment.json). Logistic regression (liblinear) is deterministic given
  the data, so a single fit is reported (std = 0 by construction).
* Decision threshold per run = the threshold maximising phishing F1 on VALIDATION; 0.5 is also reported.
* The seed-0 optimised model of each family is the deployed artifact (choice fixed in advance, not the best
  seed), saved with its own preprocessor in artifacts/.
"""
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.data.loaders import load_sets
from src.evaluation.metrics import best_f1_threshold
from src.models.registry import MODEL_NAMES, fit_model
from src.paths import ARTIFACTS, CORPUS_CSV, EXTERNAL_CSV, METRICS, ROOT, load_config
from src.preprocessing.features import make_tfidf
from src.preprocessing.sequences import Vocab

EVAL_SETS = ("val", "test", "spam_probe", "external", "external_spam_probe", "robustness")


def file_sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def environment():
    import sklearn, torch, numpy, pandas, scipy
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
    except Exception:
        commit, dirty = None, None
    try:
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        mem = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout.strip()) / 2**30
    except Exception:
        cpu, mem = platform.processor(), None
    return {"date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "python": sys.version.split()[0], "platform": platform.platform(), "cpu": cpu, "ram_gb": mem,
            "torch": torch.__version__, "torch_threads": torch.get_num_threads(), "device": "cpu",
            "scikit-learn": sklearn.__version__, "numpy": numpy.__version__, "pandas": pandas.__version__,
            "scipy": scipy.__version__, "git_commit": commit, "git_dirty": dirty}


def run(selected, S, cfg, variants=("baseline", "optimized"), names=MODEL_NAMES):
    norm = selected["_norm"]
    preds, runs, histories = [], [], {}
    for name in names:
        for variant in variants:
            mcfg = selected["_baselines"][name] if variant == "baseline" else selected[name]
            seeds = [0] if name == "logreg" else cfg["nn_seeds"]
            # preprocessors are deterministic functions of TRAIN: fitted once and shared by the seeds
            extra = {}
            if name == "mlp":
                extra["vec"] = make_tfidf(mcfg["features"], norm, mcfg.get("min_df", 2)).fit(list(S["train"].text))
            if name in ("simplernn", "lstm"):
                extra["vocab"] = Vocab.build(list(S["train"].text), mcfg.get("min_freq", 2), norm=norm)
            for seed in seeds:
                t0 = time.perf_counter()
                m = fit_model(name, S["train"].text, S["train"].label.values, mcfg, val_texts=S["val"].text,
                              val_y=S["val"].label.values, norm=norm, seed=seed, **extra)
                fit_s = time.perf_counter() - t0
                probs = {}
                for s in EVAL_SETS:
                    t1 = time.perf_counter()
                    probs[s] = m.predict_proba(S[s].text)
                    if s == "test":
                        infer_ms = (time.perf_counter() - t1) / len(S[s]) * 1000
                thr, vf1 = best_f1_threshold(S["val"].label, probs["val"])
                runs.append({"model": name, "variant": variant, "seed": seed, "config": json.dumps(mcfg),
                             "n_params": m.n_params(), "train_seconds": round(fit_s, 3),
                             "best_epoch": m.history.get("best_epoch"), "val_best_ap": m.history.get("best_val_ap"),
                             "val_threshold": thr, "val_f1_at_threshold": vf1,
                             "infer_ms_per_msg_batch": round(infer_ms, 4)})
                if "epoch" in m.history:
                    histories[f"{name}/{variant}/{seed}"] = {k: m.history[k] for k in
                                                             ("epoch", "train_loss", "val_loss", "val_ap", "best_epoch")}
                for s in EVAL_SETS:
                    d = S[s]
                    preds.append(pd.DataFrame({"model": name, "variant": variant, "seed": seed, "set": s,
                                               "id": d["id"].values, "label": d["label"].values, "p": probs[s]}))
                print(f"{name:<9} {variant:<9} seed {seed} params {m.n_params():>10,} fit {fit_s:6.1f}s "
                      f"thr {thr:.3f} valF1 {vf1:.3f}", flush=True)
                if variant == "optimized" and seed == 0:
                    files = m.save(ARTIFACTS)
                    runs[-1]["artifact_files"] = json.dumps([str(f.relative_to(ARTIFACTS)) for f in files])
                    runs[-1]["artifact_bytes"] = int(sum(f.stat().st_size for f in files))
    return pd.concat(preds, ignore_index=True), pd.DataFrame(runs), histories


def main():
    cfg = load_config()
    selected = json.loads((METRICS / "selected_configs.json").read_text())
    S = load_sets()
    preds, runs, hist = run(selected, S, cfg)
    preds.to_csv(METRICS / "predictions.csv.gz", index=False)
    runs.to_csv(METRICS / "runs.csv", index=False)
    (METRICS / "training_histories.json").write_text(json.dumps(hist))
    dep = runs[(runs.variant == "optimized") & (runs.seed == 0)].set_index("model")
    thresholds = {n: {"reference": 0.5, "val_f1_optimal": float(dep.loc[n, "val_threshold"])} for n in dep.index}
    (ARTIFACTS / "thresholds.json").write_text(json.dumps(thresholds, indent=2))
    manifest = {"environment": environment(), "seeds": {"split": cfg["seed"], "nn": cfg["nn_seeds"],
                                                         "deployed_seed": 0},
                "data": {"corpus_sha256": file_sha(CORPUS_CSV), "external_sha256": file_sha(EXTERNAL_CSV),
                         "n_train": len(S["train"]), "n_val": len(S["val"]), "n_test": len(S["test"])},
                "normalisation": selected["_norm"],
                "configs": {n: selected[n] for n in MODEL_NAMES},
                "baselines": selected["_baselines"], "search_budget": selected["_budget"],
                "thresholds": thresholds,
                "n_params": {n: int(dep.loc[n, "n_params"]) for n in dep.index}}
    (ARTIFACTS / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(json.dumps(thresholds, indent=2))


if __name__ == "__main__":
    main()
