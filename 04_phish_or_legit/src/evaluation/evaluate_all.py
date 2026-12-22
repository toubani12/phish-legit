"""Scientific evaluation of the four models from the saved predictions and artifacts.

Run:  python -m src.evaluation.evaluate_all      (after src.training.final; learning curves are optional)

Outputs: reports/metrics/*.csv|json and reports/figures/*.png. Nothing here trains or tunes anything:
thresholds come from validation (runs.csv), the test / external sets are only scored.
"""
import itertools
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from src.data.loaders import load_sets
from src.evaluation.metrics import bootstrap_ci, compute_metrics, mcnemar
from src.models.registry import DISPLAY, MODEL_NAMES, load_model
from src.paths import ARTIFACTS, FIGURES, METRICS, load_config

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
COL = {"logreg": "#4C72B0", "mlp": "#55A868", "simplernn": "#DD8452", "lstm": "#C44E52"}
KEY_METRICS = ["accuracy", "precision", "recall", "f1", "specificity", "balanced_accuracy", "roc_auc",
               "average_precision", "brier", "ece", "fpr"]


def load():
    preds = pd.read_csv(METRICS / "predictions.csv.gz")
    runs = pd.read_csv(METRICS / "runs.csv")
    return preds, runs


def run_threshold(runs, model, variant, seed):
    r = runs[(runs.model == model) & (runs.variant == variant) & (runs.seed == seed)].iloc[0]
    return float(r.val_threshold)


# --------------------------------------------------------------------------------------------- metric tables
def metrics_by_run(preds, runs):
    rows = []
    for (model, variant, seed, s), d in preds[preds.set.isin(["val", "test", "external"])].groupby(
            ["model", "variant", "seed", "set"]):
        thr = run_threshold(runs, model, variant, seed)
        for tname, t in (("0.5", 0.5), ("val_opt", thr)):
            rows.append({"model": model, "variant": variant, "seed": seed, "set": s, "threshold_rule": tname,
                         **compute_metrics(d.label, d.p, t)})
    df = pd.DataFrame(rows)
    df.to_csv(METRICS / "metrics_by_run.csv", index=False)
    agg = df.groupby(["set", "model", "variant", "threshold_rule"])[KEY_METRICS + ["threshold"]].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()
    agg["n_seeds"] = df.groupby(["set", "model", "variant", "threshold_rule"]).size().values
    agg.to_csv(METRICS / "summary_metrics.csv", index=False)
    return df, agg


def deployed(preds, model, s):
    return preds[(preds.model == model) & (preds.variant == "optimized") & (preds.seed == 0) & (preds.set == s)]


def confidence_intervals(preds, runs, cfg):
    out = {}
    fns = {"f1": lambda y, p, t: compute_metrics(y, p, t)["f1"],
           "recall": lambda y, p, t: compute_metrics(y, p, t)["recall"],
           "precision": lambda y, p, t: compute_metrics(y, p, t)["precision"],
           "specificity": lambda y, p, t: compute_metrics(y, p, t)["specificity"],
           "average_precision": lambda y, p, t: compute_metrics(y, p, t)["average_precision"],
           "roc_auc": lambda y, p, t: compute_metrics(y, p, t)["roc_auc"]}
    for m in MODEL_NAMES:
        thr = run_threshold(runs, m, "optimized", 0)
        for s in ("test", "external"):
            d = deployed(preds, m, s)
            point = compute_metrics(d.label, d.p, thr)
            out[f"{m}/{s}"] = {"threshold": thr, **{k: {"point": point[k], "ci95": bootstrap_ci(
                d.label.values, d.p.values, lambda y, p, f=f: f(y, p, thr), n_boot=cfg["bootstrap_resamples"])}
                for k, f in fns.items()}}
    (METRICS / "confidence_intervals_deployed.json").write_text(json.dumps(out, indent=2))
    return out


def pairwise_tests(preds, runs):
    rows = []
    for s in ("test", "external"):
        for a, b in itertools.combinations(MODEL_NAMES, 2):
            da, db = deployed(preds, a, s), deployed(preds, b, s)
            assert (da.id.values == db.id.values).all(), "models must be scored on identical observations"
            pa = (da.p.values >= run_threshold(runs, a, "optimized", 0)).astype(int)
            pb = (db.p.values >= run_threshold(runs, b, "optimized", 0)).astype(int)
            rows.append({"set": s, "model_a": a, "model_b": b, **mcnemar(da.label.values, pa, pb)})
    df = pd.DataFrame(rows)
    m = len(df[df.set == "test"])
    df["p_value_bonferroni"] = np.minimum(df.p_value * m, 1.0)
    df.to_csv(METRICS / "mcnemar_pairwise.csv", index=False)
    return df


# --------------------------------------------------------------------------------------------- external & probes
def external_breakdown(preds, runs, S):
    ext = S["external"].set_index("id")
    rows = []
    for m in MODEL_NAMES:
        for seed in sorted(preds[(preds.model == m) & (preds.variant == "optimized")].seed.unique()):
            thr = run_threshold(runs, m, "optimized", seed)
            d = preds[(preds.model == m) & (preds.variant == "optimized") & (preds.seed == seed) & (preds.set == "external")]
            d = d.join(ext[["source", "category", "has_url", "has_phone", "n_tokens"]], on="id")
            for (src, cat), g in itertools.chain(
                    d.groupby(["source", "category"]),
                    [((src, "ALL"), g) for src, g in d.groupby("source")]):
                for tname, t in (("0.5", 0.5), ("val_opt", thr)):
                    rows.append({"model": m, "seed": seed, "source": src, "category": cat, "threshold_rule": tname,
                                 "n": len(g), "flag_rate": float((g.p >= t).mean()), "mean_score": float(g.p.mean())})
            sm = d[d.source == "smishtank_2024"]
            for col in ("has_url", "has_phone"):
                for v, g in sm.groupby(col):
                    rows.append({"model": m, "seed": seed, "source": "smishtank_2024", "category": f"{col}={v}",
                                 "threshold_rule": "val_opt", "n": len(g), "flag_rate": float((g.p >= thr).mean()),
                                 "mean_score": float(g.p.mean())})
    df = pd.DataFrame(rows)
    df.to_csv(METRICS / "external_breakdown_by_seed.csv", index=False)
    agg = df.groupby(["model", "source", "category", "threshold_rule"]).agg(
        n=("n", "first"), flag_rate_mean=("flag_rate", "mean"), flag_rate_std=("flag_rate", "std")).reset_index()
    agg.to_csv(METRICS / "external_breakdown.csv", index=False)
    return agg


def probes(preds, runs):
    rows = []
    for m in MODEL_NAMES:
        for seed in sorted(preds[(preds.model == m) & (preds.variant == "optimized")].seed.unique()):
            thr = run_threshold(runs, m, "optimized", seed)
            for s in ("spam_probe", "external_spam_probe"):
                d = preds[(preds.model == m) & (preds.variant == "optimized") & (preds.seed == seed) & (preds.set == s)]
                rows.append({"model": m, "seed": seed, "set": s, "n": len(d), "flag_rate_at_0.5": float((d.p >= 0.5).mean()),
                             "flag_rate_at_val_thr": float((d.p >= thr).mean()), "mean_score": float(d.p.mean())})
    df = pd.DataFrame(rows)
    agg = df.groupby(["model", "set"]).agg(n=("n", "first"), flag_rate_at_val_thr_mean=("flag_rate_at_val_thr", "mean"),
                                           flag_rate_at_val_thr_std=("flag_rate_at_val_thr", "std"),
                                           flag_rate_at_05_mean=("flag_rate_at_0.5", "mean")).reset_index()
    agg.to_csv(METRICS / "spam_probe.csv", index=False)
    return agg


def robustness(preds, runs, S):
    rob = S["robustness"].set_index("id")
    rows, detail = [], []
    for m in MODEL_NAMES:
        for seed in sorted(preds[(preds.model == m) & (preds.variant == "optimized")].seed.unique()):
            thr = run_threshold(runs, m, "optimized", seed)
            d = preds[(preds.model == m) & (preds.variant == "optimized") & (preds.seed == seed) & (preds.set == "robustness")]
            d = d.join(rob[["source", "category", "text"]], on="id")
            for (src, cat), g in d.groupby(["source", "category"]):
                pred = (g.p >= thr).astype(int)
                rows.append({"model": m, "seed": seed, "source": src, "category": cat, "n": len(g),
                             "accuracy": float((pred == g.label).mean()), "flag_rate": float(pred.mean())})
            if seed == 0:
                h = d[d.source == "hard_cases_handwritten"]
                detail.append(h.assign(model=m, pred=(h.p >= thr).astype(int))[["model", "category", "label", "pred", "p", "text"]])
            ls = d[d.source == "legacy_synthetic_lab04"]
            r = compute_metrics(ls.label, ls.p, thr)
            rows.append({"model": m, "seed": seed, "source": "legacy_synthetic_lab04", "category": "ALL", "n": len(ls),
                         "accuracy": r["accuracy"], "flag_rate": float((ls.p >= thr).mean()), "recall": r["recall"],
                         "fpr": r["fpr"], "average_precision": r["average_precision"]})
    df = pd.DataFrame(rows)
    agg = df.groupby(["model", "source", "category"]).agg(n=("n", "first"), accuracy_mean=("accuracy", "mean"),
                                                          accuracy_std=("accuracy", "std")).reset_index()
    agg.to_csv(METRICS / "robustness_summary.csv", index=False)
    df.to_csv(METRICS / "robustness_by_seed.csv", index=False)
    pd.concat(detail).to_csv(METRICS / "hard_cases_predictions_deployed.csv", index=False)
    return agg


def conditions(preds, runs, S):
    """Where do models differ? Test (and external) metrics by message length, URL, phone, provenance."""
    te = S["test"].set_index("id")
    te["length_bin"] = pd.cut(te.n_tokens, [0, 10, 25, 1000], labels=["<=10 tokens", "11-25 tokens", ">25 tokens"])
    rows = []
    for m in MODEL_NAMES:
        for seed in sorted(preds[(preds.model == m) & (preds.variant == "optimized")].seed.unique()):
            thr = run_threshold(runs, m, "optimized", seed)
            d = preds[(preds.model == m) & (preds.variant == "optimized") & (preds.seed == seed) & (preds.set == "test")]
            d = d.join(te[["length_bin", "has_url", "has_phone", "origin"]], on="id")
            for col in ("length_bin", "has_url", "has_phone", "origin"):
                for v, g in d.groupby(col, observed=True):
                    r = compute_metrics(g.label, g.p, thr)
                    rows.append({"model": m, "seed": seed, "condition": col, "value": str(v), "n": len(g),
                                 "n_pos": int(g.label.sum()), "recall": r["recall"], "fpr": r["fpr"],
                                 "f1": r["f1"], "errors": r["fp"] + r["fn"]})
    df = pd.DataFrame(rows)
    agg = df.groupby(["condition", "value", "model"]).agg(n=("n", "first"), n_pos=("n_pos", "first"),
                                                         recall=("recall", "mean"), fpr=("fpr", "mean"),
                                                         f1=("f1", "mean"), errors=("errors", "mean")).reset_index()
    agg.to_csv(METRICS / "conditions_test.csv", index=False)
    return agg


def error_analysis(preds, runs, S):
    out = []
    for s in ("test", "external"):
        base = S[s].set_index("id")
        wide = None
        for m in MODEL_NAMES:
            d = deployed(preds, m, s).set_index("id")
            thr = run_threshold(runs, m, "optimized", 0)
            col = pd.DataFrame({f"p_{m}": d.p, f"pred_{m}": (d.p >= thr).astype(int)})
            wide = col if wide is None else wide.join(col)
        wide = wide.join(base[["label", "text", "source"] + (["category"] if "category" in base else [])])
        wide["n_models_wrong"] = sum((wide[f"pred_{m}"] != wide.label).astype(int) for m in MODEL_NAMES)
        err = wide[wide.n_models_wrong > 0].copy()
        err["error_type"] = np.where(err.label == 1, "FN (missed phishing)", "FP (false alarm)")
        err["set"] = s
        out.append(err.reset_index())
    df = pd.concat(out, ignore_index=True)
    # SmishTank / ExAIS have no explicit licence: their text is never written to versioned reports.
    # External rows keep only their id (resolvable locally through data/processed/external_test.csv).
    df.loc[df.set == "external", "text"] = ""
    df.to_csv(METRICS / "errors_deployed_models.csv", index=False)
    return df


def complexity(runs, S):
    rows = []
    texts = list(S["test"].text)
    for m in MODEL_NAMES:
        model = load_model(m, ARTIFACTS)
        model.predict_proba(texts[:10])                                   # warm-up
        t = time.perf_counter(); model.predict_proba(texts); batch_ms = (time.perf_counter() - t) / len(texts) * 1000
        lat = []
        for x in texts[:50]:
            t = time.perf_counter(); model.predict_proba([x]); lat.append((time.perf_counter() - t) * 1000)
        r = runs[(runs.model == m) & (runs.variant == "optimized")]
        r0 = r[r.seed == 0].iloc[0]
        rows.append({"model": m, "n_params": int(model.n_params()), "artifact_mb": r0.artifact_bytes / 2**20,
                     "train_seconds_mean": float(r.train_seconds.mean()), "train_seconds_std": float(r.train_seconds.std()),
                     "best_epoch_mean": float(r.best_epoch.mean()) if r.best_epoch.notna().any() else None,
                     "infer_ms_per_msg_batch": batch_ms, "latency_ms_single_msg_median": float(np.median(lat))})
    df = pd.DataFrame(rows)
    df.to_csv(METRICS / "complexity.csv", index=False)
    return df


def calibration(preds, runs):
    out = {}
    for m in MODEL_NAMES:
        d = deployed(preds, m, "test")
        frac, mean = calibration_curve(d.label, d.p, n_bins=10, strategy="quantile")
        r = compute_metrics(d.label, d.p, 0.5)
        out[m] = {"brier": r["brier"], "ece_10bins": r["ece"], "curve_mean_pred": mean.tolist(), "curve_frac_pos": frac.tolist()}
    (METRICS / "calibration_test.json").write_text(json.dumps(out, indent=2))
    return out


# --------------------------------------------------------------------------------------------- figures
def fig_curves(preds, kind, s, fname, title):
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    for m in MODEL_NAMES:
        d = deployed(preds, m, s)
        r = compute_metrics(d.label, d.p)
        if kind == "roc":
            x, y, _ = roc_curve(d.label, d.p); lab = f"{DISPLAY[m]} (AUC {r['roc_auc']:.3f})"
        else:
            y, x, _ = precision_recall_curve(d.label, d.p); lab = f"{DISPLAY[m]} (AP {r['average_precision']:.3f})"
        ax.plot(x, y, color=COL[m], label=lab, lw=1.6)
    if kind == "roc":
        ax.plot([0, 1], [0, 1], "k:", lw=1); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    else:
        base = deployed(preds, "logreg", s).label.mean()
        ax.axhline(base, color="k", ls=":", lw=1, label=f"chance (prevalence {base:.2f})")
        ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title(title); ax.legend(fontsize=8, loc="lower left" if kind != "roc" else "lower right"); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(FIGURES / fname); plt.close(fig)


def fig_confusions(preds, runs, s, fname):
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4))
    for ax, m in zip(axes, MODEL_NAMES):
        d = deployed(preds, m, s)
        thr = run_threshold(runs, m, "optimized", 0)
        r = compute_metrics(d.label, d.p, thr)
        cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=13,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["pred legit", "pred phish"]); ax.set_yticks([0, 1], ["true legit", "true phish"])
        ax.set_title(f"{DISPLAY[m]} (thr {thr:.2f})", fontsize=10)
    fig.suptitle(f"Confusion matrices - {s} set, deployed models, validation-optimised threshold")
    fig.tight_layout(); fig.savefig(FIGURES / fname); plt.close(fig)


def fig_training_curves():
    hist = json.loads((METRICS / "training_histories.json").read_text())
    fig, axes = plt.subplots(2, 3, figsize=(14, 6.4))
    for j, m in enumerate(("mlp", "simplernn", "lstm")):
        h = hist[f"{m}/optimized/0"]
        axes[0, j].plot(h["epoch"], h["train_loss"], label="train loss (weighted if pos_weight)", color=COL[m])
        axes[0, j].plot(h["epoch"], h["val_loss"], label="validation loss", color="k", ls="--")
        axes[0, j].axvline(h["best_epoch"], color="grey", ls=":", label=f"best epoch {h['best_epoch']}")
        axes[0, j].set_title(f"{DISPLAY[m]}: loss (seed 0)"); axes[0, j].legend(fontsize=7)
        for seed in range(5):
            k = f"{m}/optimized/{seed}"
            if k in hist:
                axes[1, j].plot(hist[k]["epoch"], hist[k]["val_ap"], color=COL[m], alpha=0.35 + 0.13 * (seed == 0))
        axes[1, j].set_title(f"{DISPLAY[m]}: validation AP per epoch (5 seeds)"); axes[1, j].set_xlabel("epoch")
    fig.tight_layout(); fig.savefig(FIGURES / "training_curves.png"); plt.close(fig)


def fig_comparison(summary, ci):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, s, title in ((axes[0], "test", "Internal test"), (axes[1], "external", "External test")):
        sub = summary[(summary.set == s) & (summary.threshold_rule == "val_opt")]
        x = np.arange(len(MODEL_NAMES)); w = 0.2
        for k, (met, c) in enumerate((("f1", "#4C72B0"), ("recall", "#55A868"), ("precision", "#DD8452"), ("average_precision", "#8172B3"))):
            vals = [sub[(sub.model == m) & (sub.variant == "optimized")][f"{met}_mean"].iloc[0] for m in MODEL_NAMES]
            errs = [sub[(sub.model == m) & (sub.variant == "optimized")][f"{met}_std"].fillna(0).iloc[0] for m in MODEL_NAMES]
            ax.bar(x + (k - 1.5) * w, vals, w, yerr=errs, label=met, color=c, capsize=2)
        ax.set_xticks(x, [DISPLAY[m] for m in MODEL_NAMES]); ax.set_ylim(0, 1.05); ax.set_title(f"{title} (mean ± std over seeds)")
        ax.legend(fontsize=7, loc="lower left")
    # F1 with bootstrap CI, test vs external
    for k, s in enumerate(("test", "external")):
        pts = [ci[f"{m}/{s}"]["f1"]["point"] for m in MODEL_NAMES]
        lo = [ci[f"{m}/{s}"]["f1"]["ci95"][0] for m in MODEL_NAMES]; hi = [ci[f"{m}/{s}"]["f1"]["ci95"][1] for m in MODEL_NAMES]
        xs = np.arange(4) + (k - 0.5) * 0.25
        axes[2].errorbar(xs, pts, yerr=[np.array(pts) - lo, np.array(hi) - pts], fmt="o", capsize=4,
                         label=s, color=["#4C72B0", "#C44E52"][k])
    axes[2].set_xticks(np.arange(4), [DISPLAY[m] for m in MODEL_NAMES]); axes[2].set_ylim(0, 1.05)
    axes[2].set_title("F1 phishing, deployed model, 95 % bootstrap CI"); axes[2].legend()
    fig.tight_layout(); fig.savefig(FIGURES / "performance_comparison.png"); plt.close(fig)


def fig_complexity(cx, summary):
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    sub = summary[(summary.threshold_rule == "val_opt") & (summary.variant == "optimized")]
    for m in MODEL_NAMES:
        r = cx[cx.model == m].iloc[0]
        for s, mk in (("test", "o"), ("external", "s")):
            ap = sub[(sub.model == m) & (sub.set == s)]["average_precision_mean"].iloc[0]
            axes[0].scatter(r.n_params, ap, color=COL[m], marker=mk, s=60, label=f"{DISPLAY[m]} ({s})")
    axes[0].set_xscale("log"); axes[0].set_xlabel("trainable parameters (log)"); axes[0].set_ylabel("average precision")
    axes[0].set_title("Performance vs size (o test, ■ external)"); axes[0].legend(fontsize=6)
    axes[1].bar([DISPLAY[m] for m in MODEL_NAMES], cx.train_seconds_mean, yerr=cx.train_seconds_std.fillna(0),
                color=[COL[m] for m in MODEL_NAMES]); axes[1].set_ylabel("seconds"); axes[1].set_title("Training time (CPU)")
    axes[2].bar([DISPLAY[m] for m in MODEL_NAMES], cx.latency_ms_single_msg_median, color=[COL[m] for m in MODEL_NAMES])
    axes[2].set_ylabel("ms"); axes[2].set_title("Inference latency, 1 message (median)")
    fig.tight_layout(); fig.savefig(FIGURES / "complexity_comparison.png"); plt.close(fig)


def fig_calibration(cal):
    fig, ax = plt.subplots(figsize=(5, 4.4))
    ax.plot([0, 1], [0, 1], "k:", lw=1, label="perfect calibration")
    for m in MODEL_NAMES:
        ax.plot(cal[m]["curve_mean_pred"], cal[m]["curve_frac_pos"], "o-", color=COL[m],
                label=f"{DISPLAY[m]} (Brier {cal[m]['brier']:.3f}, ECE {cal[m]['ece_10bins']:.3f})", ms=4)
    ax.set_xlabel("mean predicted score (quantile bins)"); ax.set_ylabel("observed share of phishing")
    ax.set_title("Reliability diagram - internal test"); ax.legend(fontsize=7); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(FIGURES / "calibration_test.png"); plt.close(fig)


def fig_learning_curves():
    f = METRICS / "learning_curves.csv"
    if not f.exists():
        return
    lc = pd.read_csv(f)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for m in MODEL_NAMES:
        g = lc[lc.model == m].groupby("fraction")
        for ax, col, ls in ((axes[0], "val_ap", "-"), (axes[0], "train_ap", ":"), (axes[1], "val_best_f1", "-"),
                            (axes[2], "external_ap", "-")):
            mu, sd = g[col].mean(), g[col].std().fillna(0)
            ax.plot(mu.index * 100, mu.values, ls, marker="o", color=COL[m], ms=4,
                    label=DISPLAY[m] + (" (train)" if col == "train_ap" else ""))
            if col != "train_ap":
                ax.fill_between(mu.index * 100, mu - sd, mu + sd, color=COL[m], alpha=0.12)
    axes[0].set_title("Average precision: validation (—) and train (···)"); axes[1].set_title("Validation F1 (best threshold)")
    axes[2].set_title("External AP (analysis only, never used for choices)")
    for a in axes:
        a.set_xlabel("% of training groups used"); a.grid(alpha=0.25)
    axes[0].legend(fontsize=7); axes[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIGURES / "learning_curves.png"); plt.close(fig)


def fig_external(ext_agg):
    sub = ext_agg[(ext_agg.threshold_rule == "val_opt") & (ext_agg.source == "smishtank_2024") &
                  (~ext_agg.category.str.contains("="))]
    cats = sub[sub.model == "logreg"].sort_values("n", ascending=False).category.tolist()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(16, 4.4), gridspec_kw={"width_ratios": [5, 1]})
    x = np.arange(len(cats)); w = 0.2
    for k, m in enumerate(MODEL_NAMES):
        v = [sub[(sub.model == m) & (sub.category == c)].flag_rate_mean.iloc[0] for c in cats]
        ax.bar(x + (k - 1.5) * w, v, w, color=COL[m], label=DISPLAY[m])
    ns = [int(sub[(sub.model == 'logreg') & (sub.category == c)].n.iloc[0]) for c in cats]
    ax.set_xticks(x, [f"{c.replace('/', '/' + chr(10)).replace(' Advertisement', chr(10) + 'Advertisement')}\n(n={n})"
                      for c, n in zip(cats, ns)], fontsize=7)
    ax.set_ylabel("recall (share flagged)"); ax.set_ylim(0, 1)
    ax.set_title("External test - SmishTank recall per category (validation threshold, mean over seeds)"); ax.legend(fontsize=8)
    ham = ext_agg[(ext_agg.threshold_rule == "val_opt") & (ext_agg.source == "exais_sms_2015") & (ext_agg.category == "ALL")]
    ax2.bar([DISPLAY[m] for m in MODEL_NAMES], [ham[ham.model == m].flag_rate_mean.iloc[0] for m in MODEL_NAMES],
            color=[COL[m] for m in MODEL_NAMES])
    ax2.set_ylim(0, 1); ax2.set_title(f"False-alarm rate\nExAIS ham (n={int(ham.n.iloc[0])})", fontsize=9)
    ax2.tick_params(axis="x", rotation=60, labelsize=7)
    fig.tight_layout(); fig.savefig(FIGURES / "external_recall_by_category.png"); plt.close(fig)


def fig_threshold(preds):
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.4), sharey=True)
    for ax, m in zip(axes, MODEL_NAMES):
        d = deployed(preds, m, "val")
        ts = np.linspace(0.01, 0.99, 99)
        for met, c in (("precision", "#DD8452"), ("recall", "#55A868"), ("f1", "#4C72B0")):
            ax.plot(ts, [compute_metrics(d.label, d.p, t)[met] for t in ts], color=c, label=met)
        ax.axvline(0.5, color="k", ls=":", lw=1); ax.set_title(DISPLAY[m]); ax.set_xlabel("threshold")
    axes[0].legend(fontsize=8); axes[0].set_ylabel("validation")
    fig.suptitle("Precision / recall / F1 vs decision threshold (validation set)")
    fig.tight_layout(); fig.savefig(FIGURES / "threshold_tradeoff_val.png"); plt.close(fig)


def main():
    cfg = load_config()
    S = load_sets()
    preds, runs = load()
    _, summary = metrics_by_run(preds, runs)
    ci = confidence_intervals(preds, runs, cfg)
    mc = pairwise_tests(preds, runs)
    ext = external_breakdown(preds, runs, S)
    pr = probes(preds, runs)
    rob = robustness(preds, runs, S)
    cond = conditions(preds, runs, S)
    error_analysis(preds, runs, S)
    cx = complexity(runs, S)
    cal = calibration(preds, runs)
    for s in ("test", "external"):
        fig_curves(preds, "roc", s, f"roc_{s}.png", f"ROC - {s} set (deployed models)")
        fig_curves(preds, "pr", s, f"pr_{s}.png", f"Precision-Recall - {s} set (deployed models)")
        fig_confusions(preds, runs, s, f"confusion_{s}.png")
    fig_training_curves(); fig_comparison(summary, ci); fig_complexity(cx, summary); fig_calibration(cal)
    fig_learning_curves(); fig_external(ext); fig_threshold(preds)

    key = summary[summary.variant.isin(["baseline", "optimized"])]
    cols = ["set", "model", "variant", "threshold_rule", "n_seeds", "f1_mean", "f1_std", "precision_mean", "recall_mean",
            "specificity_mean", "average_precision_mean", "roc_auc_mean", "threshold_mean"]
    pd.set_option("display.width", 250)
    print(key[key.set.isin(["test", "external"])][cols].round(3).to_string(index=False))
    print(mc.round(4).to_string(index=False)); print(pr.round(3).to_string(index=False)); print(cx.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
