"""Learning curves (training-set size) and split-robustness, with the SELECTED configurations.

Run:  python -m src.training.learning_curves [curves|splits|all]

curves : 10/25/50/75/100 % of the TRAIN groups (sampled per class, so prevalence and group integrity are kept),
         3 repeats (different subsample and seed); every point is scored on the SAME full validation set.
         External-set scores are also recorded as an analysis of generalisation (never used for any choice).
splits : the whole protocol re-run on 5 alternative group-stratified 70/15/15 splits (split seeds 1-5),
         to measure how much the test estimate depends on one particular split. Preprocessors are refitted
         on each new train partition; thresholds come from each new validation partition.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.data.build_dataset import assign_splits
from src.data.loaders import load_sets
from src.evaluation.metrics import best_f1_threshold, compute_metrics
from src.models.registry import MODEL_NAMES, fit_model
from src.paths import CORPUS_CSV, METRICS, load_config


def subsample_groups(train: pd.DataFrame, frac: float, rng) -> pd.DataFrame:
    keep = []
    for _, d in train.groupby("label"):
        groups = d["group_id"].unique()
        n = max(1, int(round(frac * len(groups))))
        keep.append(rng.choice(groups, n, replace=False))
    return train[train["group_id"].isin(np.concatenate(keep))]


def curves(selected, S, cfg):
    rows = []
    for name in MODEL_NAMES:
        for frac in cfg["learning_curve_fractions"]:
            for r in range(cfg["learning_curve_repeats"]):
                sub = subsample_groups(S["train"], frac, np.random.default_rng(100 + r))
                m = fit_model(name, sub.text, sub.label.values, selected[name], val_texts=S["val"].text,
                              val_y=S["val"].label.values, norm=selected["_norm"], seed=r)
                p_tr = m.predict_proba(sub.text)
                p_va = m.predict_proba(S["val"].text)
                p_ex = m.predict_proba(S["external"].text)
                thr, f1v = best_f1_threshold(S["val"].label, p_va)
                ex = compute_metrics(S["external"].label, p_ex, thr)
                rows.append({"model": name, "fraction": frac, "repeat": r, "n_train": len(sub),
                             "n_train_pos": int(sub.label.sum()),
                             "train_ap": average_precision_score(sub.label, p_tr),
                             "val_ap": average_precision_score(S["val"].label, p_va), "val_best_f1": f1v,
                             "val_f1_at_0.5": compute_metrics(S["val"].label, p_va)["f1"],
                             "external_ap": ex["average_precision"], "external_recall_at_val_thr": ex["recall"],
                             "external_fpr_at_val_thr": ex["fpr"]})
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(METRICS / "learning_curves.csv", index=False)
    return df


def splits(selected, cfg, split_seeds=(1, 2, 3, 4, 5)):
    corpus = pd.read_csv(CORPUS_CSV)
    S0 = load_sets()
    rows = []
    for ss in split_seeds:
        c = corpus.copy()
        c["split"] = assign_splits(c, dict(cfg, seed=ss))
        b = c[c.label.notna()].assign(label=lambda d: d.label.astype(int))
        tr, va, te = (b[b.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
        for name in MODEL_NAMES:
            m = fit_model(name, tr.text, tr.label.values, selected[name], val_texts=va.text, val_y=va.label.values,
                          norm=selected["_norm"], seed=0)
            p_va, p_te, p_ex = m.predict_proba(va.text), m.predict_proba(te.text), m.predict_proba(S0["external"].text)
            thr, _ = best_f1_threshold(va.label, p_va)
            t05, tt = compute_metrics(te.label, p_te, 0.5), compute_metrics(te.label, p_te, thr)
            ex = compute_metrics(S0["external"].label, p_ex, thr)
            rows.append({"split_seed": ss, "model": name, "n_test": len(te), "n_test_pos": int(te.label.sum()),
                         "test_ap": tt["average_precision"], "test_roc_auc": tt["roc_auc"],
                         "test_f1_at_0.5": t05["f1"], "test_f1_at_val_thr": tt["f1"],
                         "test_recall_at_val_thr": tt["recall"], "test_precision_at_val_thr": tt["precision"],
                         "external_ap": ex["average_precision"], "external_recall_at_val_thr": ex["recall"],
                         "external_fpr_at_val_thr": ex["fpr"]})
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(METRICS / "split_robustness.csv", index=False)
    return df


def main(stage="all"):
    cfg = load_config()
    selected = json.loads((METRICS / "selected_configs.json").read_text())
    S = load_sets()
    if stage in ("curves", "all"):
        curves(selected, S, cfg)
    if stage in ("splits", "all"):
        splits(selected, cfg)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
