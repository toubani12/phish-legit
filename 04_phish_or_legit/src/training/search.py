"""Preprocessing ablation + hyper-parameter search. Uses TRAIN to fit and VALIDATION to score; never test.

Run:  python -m src.training.search [ablation|logreg|mlp|recurrent|all]

Selection rule (identical for the four models, declared before running):
  1. primary metric = validation Average Precision of the phishing class (threshold-free; suited to an 8 %
     positive class; F1 at 0.5 would mostly reward whichever config happens to be calibrated around 0.5);
  2. among configs within TOL = 0.002 AP of the best (smaller gaps are noise with ~62 validation positives),
     keep the one with the lowest validation LOG-LOSS (proper scoring rule: the scores are shown as risk
     scores and a reference threshold of 0.5 is reported);
  3. then the FEWEST parameters.
  History: rule v1 (AP + parsimony only) picked an LR with C=0.1 whose scores were all < 0.5 (F1@0.5 = 0),
  showing that AP ignores calibration; the log-loss tie-break was added before any test-set evaluation
  (search_logreg_rule_v1.csv keeps the v1 table).
"""
import itertools
import json
import sys
import time

import numpy as np
import pandas as pd

from src.data.loaders import load_sets
from src.evaluation.metrics import best_f1_threshold, compute_metrics
from src.models.registry import fit_model
from src.paths import METRICS, load_config
from src.preprocessing.text import DEFAULT_NORM

TOL = 0.002

NORM_VARIANTS = {
    "raw_case": {"lower": False, "mask_url": False, "mask_email": True, "mask_phone": True, "mask_num": False},
    "lower": {"lower": True, "mask_url": False, "mask_email": True, "mask_phone": True, "mask_num": False},
    "lower+url": {"lower": True, "mask_url": True, "mask_email": True, "mask_phone": True, "mask_num": False},
    "lower+url+num (default)": dict(DEFAULT_NORM),
}
LR_BASELINE = {"features": "word12", "C": 1.0, "class_weight": None}
LR_GRID = {"features": ["word12", "char25", "word12+char25"], "C": [0.1, 0.3, 1, 3, 10, 30, 100],
           "class_weight": [None, "balanced"]}
MLP_BASELINE = {"hidden": [256, 64], "dropout": 0.3, "lr": 1e-3, "weight_decay": 0.0, "batch_size": 64,
                "pos_weight": None}
MLP_SPACE = {"hidden": [[64], [256], [256, 64], [512, 128]], "dropout": [0.2, 0.5], "lr": [1e-3, 3e-4],
             "weight_decay": [0.0, 1e-5, 1e-4], "batch_size": [32, 64], "pos_weight": [None, "balanced"]}
RNN_BASELINE = {"emb_dim": 64, "hidden": 64, "dropout": 0.3, "lr": 1e-3, "weight_decay": 0.0, "batch_size": 64,
                "max_len": 64, "pos_weight": None, "min_freq": 2}
RNN_SPACE = {"emb_dim": [64, 128], "hidden": [32, 64, 128], "dropout": [0.2, 0.5], "lr": [1e-3, 3e-3],
             "weight_decay": [0.0, 1e-5], "batch_size": [32, 64], "max_len": [48, 64], "pos_weight": [None, "balanced"]}
N_RANDOM = 16


def sample_configs(space, n, seed):
    keys = list(space)
    grid = list(itertools.product(*[range(len(space[k])) for k in keys]))
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(grid), size=min(n, len(grid)), replace=False)
    return [{k: space[k][grid[i][j]] for j, k in enumerate(keys)} for i in pick]


def score(model, val):
    p = model.predict_proba(val.text)
    m = compute_metrics(val.label, p, 0.5)
    thr, f1b = best_f1_threshold(val.label, p)
    pc = np.clip(p, 1e-7, 1 - 1e-7)
    yv = val.label.values
    logloss = float(-np.mean(yv * np.log(pc) + (1 - yv) * np.log(1 - pc)))
    return {"val_ap": m["average_precision"], "val_logloss": logloss, "val_brier": m["brier"], "val_roc_auc": m["roc_auc"], "val_f1_at_0.5": m["f1"],
            "val_best_f1": f1b, "val_best_thr": thr, "n_params": model.n_params(),
            "train_seconds": round(model.history.get("train_seconds", float("nan")), 2),
            "best_epoch": model.history.get("best_epoch")}


def select(df: pd.DataFrame) -> pd.Series:
    best = df["val_ap"].max()
    cand = df[df["val_ap"] >= best - TOL]
    return cand.sort_values(["val_logloss", "n_params"], kind="stable").iloc[0]


def run_ablation(S, seed=42, folds=5):
    """Normalisation ablation with the BASELINE LR. A first version scored the variants on the single
    validation split (62 positives): AP gaps were 0.002-0.01, i.e. within noise (kept in
    search_preprocessing_ablation_single_val.csv). The decision therefore uses 5-fold StratifiedGroupKFold
    on TRAIN (288 positives), reported as mean +/- std over folds; validation/test are not used here."""
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.metrics import average_precision_score
    tr = S["train"]
    sgkf = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    splits = list(sgkf.split(tr, tr.label, groups=tr.group_id))
    rows = []
    for name, norm in NORM_VARIANTS.items():
        for feats in ("word12", "char25"):
            aps = []
            for k, (a, b) in enumerate(splits):
                m = fit_model("logreg", tr.text.iloc[a], tr.label.iloc[a], dict(LR_BASELINE, features=feats), norm=norm)
                aps.append(average_precision_score(tr.label.iloc[b], m.predict_proba(tr.text.iloc[b])))
            rows.append({"variant": name, "features": feats, "cv_ap_mean": float(np.mean(aps)),
                         "cv_ap_std": float(np.std(aps, ddof=1)), "fold_aps": json.dumps([round(x, 4) for x in aps]),
                         "norm": json.dumps(norm)})
            print(name, feats, round(np.mean(aps), 4), "+/-", round(np.std(aps, ddof=1), 4), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(METRICS / "search_preprocessing_ablation.csv", index=False)
    # pre-declared rule: keep the most normalised (default) variant unless another one has a higher mean CV AP
    # by more than one standard error of the difference on BOTH feature sets
    default = "lower+url+num (default)"
    better = []
    for v in NORM_VARIANTS:
        if v == default:
            continue
        ok = True
        for feats in ("word12", "char25"):
            a = df[(df.variant == v) & (df.features == feats)].iloc[0]
            d = df[(df.variant == default) & (df.features == feats)].iloc[0]
            se = np.sqrt((a.cv_ap_std ** 2 + d.cv_ap_std ** 2) / folds)
            ok &= bool(a.cv_ap_mean - d.cv_ap_mean > se)
        if ok:
            better.append(v)
    chosen = max(better, key=lambda v: df[df.variant == v].cv_ap_mean.mean()) if better else default
    out = {"chosen_variant": chosen, "norm": NORM_VARIANTS[chosen],
           "rule": "default unless another variant beats it by > 1 SE (5-fold group CV on train) on both feature sets",
           "cv_table": df[["variant", "features", "cv_ap_mean", "cv_ap_std"]].round(4).to_dict(orient="records")}
    (METRICS / "selected_preprocessing.json").write_text(json.dumps(out, indent=2))
    return out["norm"]


def chosen_norm():
    f = METRICS / "selected_preprocessing.json"
    return json.loads(f.read_text())["norm"] if f.exists() else dict(DEFAULT_NORM)


def run_logreg(S, norm):
    rows = []
    for feats, C, cw in itertools.product(*LR_GRID.values()):
        cfg = {"features": feats, "C": C, "class_weight": cw}
        m = fit_model("logreg", S["train"].text, S["train"].label, cfg, norm=norm)
        rows.append({**cfg, **score(m, S["val"])})
    df = pd.DataFrame(rows)
    df.to_csv(METRICS / "search_logreg.csv", index=False)
    best = select(df)
    cfg = {"features": best["features"], "C": float(best["C"]),
           "class_weight": None if pd.isna(best["class_weight"]) else best["class_weight"]}
    print("LR selected", cfg, round(best["val_ap"], 4))
    return cfg


def run_nn(S, name, space, base_extra, norm, seed):
    rows = []
    configs = sample_configs(space, N_RANDOM, seed)
    for i, c in enumerate(configs):
        cfg = {**base_extra, **c}
        t = time.perf_counter()
        m = fit_model(name, S["train"].text, S["train"].label.values, cfg, val_texts=S["val"].text,
                      val_y=S["val"].label.values, norm=norm, seed=0)
        r = {"config_id": i, **{k: json.dumps(v) if isinstance(v, list) else v for k, v in cfg.items()}, **score(m, S["val"])}
        rows.append(r)
        print(f"{name} cfg {i:>2} AP {r['val_ap']:.4f} bestF1 {r['val_best_f1']:.3f} params {r['n_params']:>9,} "
              f"epoch {r['best_epoch']} {time.perf_counter() - t:.1f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(METRICS / f"search_{name}.csv", index=False)
    best = select(df)
    cfg = {k: (json.loads(best[k]) if isinstance(best[k], str) and best[k].startswith("[") else best[k])
           for k in list(base_extra) + list(space)}
    cfg = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in cfg.items()}
    cfg = {k: (v.item() if hasattr(v, "item") else v) for k, v in cfg.items()}
    print(name, "selected", cfg, round(best["val_ap"], 4))
    return cfg


def main(stage="all"):
    cfg = load_config()
    S = load_sets()
    sel_file = METRICS / "selected_configs.json"
    selected = json.loads(sel_file.read_text()) if sel_file.exists() else {}
    if stage in ("ablation", "all"):
        run_ablation(S)
    norm = chosen_norm()
    if stage in ("logreg", "all"):
        selected["logreg"] = run_logreg(S, norm)
    if stage in ("mlp", "all"):
        selected["mlp"] = run_nn(S, "mlp", MLP_SPACE, {"features": selected["logreg"]["features"]}, norm, cfg["seed"])
    if stage in ("recurrent", "all"):
        for name in ("simplernn", "lstm"):          # SAME sampled configs for both cells (same seed)
            selected[name] = run_nn(S, name, RNN_SPACE, {"min_freq": 2}, norm, cfg["seed"])
    if stage == "ablation":
        return
    selected["_baselines"] = {"logreg": LR_BASELINE, "mlp": dict(MLP_BASELINE, features="word12"),
                              "simplernn": RNN_BASELINE, "lstm": RNN_BASELINE}
    selected["_budget"] = {"logreg": f"grid {len(list(itertools.product(*LR_GRID.values())))} configs",
                           "mlp": f"random {N_RANDOM} of {int(np.prod([len(v) for v in MLP_SPACE.values()]))}",
                           "simplernn": f"random {N_RANDOM} of {int(np.prod([len(v) for v in RNN_SPACE.values()]))}",
                           "lstm": f"random {N_RANDOM} of {int(np.prod([len(v) for v in RNN_SPACE.values()]))} (same configs as SimpleRNN)",
                           "selection_seed": 0, "tolerance_ap": TOL}
    selected["_norm"] = norm
    sel_file.write_text(json.dumps(selected, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
