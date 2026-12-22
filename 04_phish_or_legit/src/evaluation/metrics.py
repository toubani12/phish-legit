"""Metrics for the binary task (positive class = 1 = Phishing). Formulas are written out explicitly and
cross-checked against scikit-learn in tests/test_metrics.py."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def confusion(y, pred):
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum()); fn = int(((y == 1) & (pred == 0)).sum())
    return tp, fp, tn, fn


def _div(a, b):
    return float(a / b) if b else float("nan")


def ece(y, p, bins=10):
    """Expected Calibration Error, equal-width bins: sum_b (n_b/N) |mean(y_b) - mean(p_b)|."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    idx = np.clip((p * bins).astype(int), 0, bins - 1)
    return float(sum((idx == b).mean() * abs(y[idx == b].mean() - p[idx == b].mean())
                     for b in range(bins) if (idx == b).any()))


def compute_metrics(y, p, threshold=0.5) -> dict:
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    pred = (p >= threshold).astype(int)
    tp, fp, tn, fn = confusion(y, pred)
    precision, recall = _div(tp, tp + fp), _div(tp, tp + fn)
    specificity = _div(tn, tn + fp)
    both = len(np.unique(y)) == 2
    return {
        "n": int(len(y)), "n_pos": int(y.sum()), "threshold": float(threshold),
        "accuracy": _div(tp + tn, len(y)),
        "precision": precision,
        "recall": recall,
        "f1": _div(2 * tp, 2 * tp + fp + fn),
        "specificity": specificity,
        "fpr": _div(fp, fp + tn),
        "balanced_accuracy": (recall + specificity) / 2 if both else float("nan"),
        "roc_auc": float(roc_auc_score(y, p)) if both else float("nan"),
        "average_precision": float(average_precision_score(y, p)) if both else float("nan"),
        "brier": float(np.mean((p - y) ** 2)),
        "ece": ece(y, p) if both else float("nan"),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def best_f1_threshold(y, p):
    """Threshold maximising F1 on the given (VALIDATION) scores; candidates = observed scores.
    Ties -> the largest threshold (fewer alerts)."""
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    order = np.argsort(-p)
    ys, ps = y[order], p[order]
    tp = np.cumsum(ys); fp = np.cumsum(1 - ys); fn = ys.sum() - tp
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    # a threshold equal to ps[k] flags items 0..k (and ties); only keep the last index of each tie block
    last = np.r_[ps[1:] != ps[:-1], True]
    f1 = np.where(last, f1, -1)
    k = int(np.argmax(f1))
    return float(ps[k]), float(f1[k])


def bootstrap_ci(y, p, fn, n_boot=2000, seed=42, alpha=0.05):
    """Percentile bootstrap CI of fn(y, p) (resampling messages with replacement, stratified by class)."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    vals = []
    for _ in range(n_boot):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        vals.append(fn(y[idx], p[idx]))
    vals = np.asarray(vals, float)
    return float(np.nanpercentile(vals, 100 * alpha / 2)), float(np.nanpercentile(vals, 100 * (1 - alpha / 2)))


def mcnemar(y, pred_a, pred_b):
    """Exact McNemar test on paired predictions: b = A right & B wrong, c = A wrong & B right."""
    from scipy.stats import binomtest
    y = np.asarray(y); a_ok = np.asarray(pred_a) == y; b_ok = np.asarray(pred_b) == y
    b, c = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    pval = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return {"a_right_b_wrong": b, "a_wrong_b_right": c, "p_value": float(pval)}
