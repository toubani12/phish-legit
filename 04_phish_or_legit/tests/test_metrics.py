import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
                             f1_score, precision_score, recall_score, roc_auc_score)

from src.evaluation.metrics import best_f1_threshold, bootstrap_ci, compute_metrics, mcnemar


def _data(seed=0, n=400):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.15).astype(int)
    p = np.clip(0.6 * y + rng.normal(0.2, 0.2, n), 0, 1)
    return y, p


def test_metrics_match_sklearn():
    y, p = _data()
    for t in (0.3, 0.5, 0.7):
        m = compute_metrics(y, p, t)
        pred = (p >= t).astype(int)
        assert np.isclose(m["accuracy"], accuracy_score(y, pred))
        assert np.isclose(m["precision"], precision_score(y, pred))
        assert np.isclose(m["recall"], recall_score(y, pred))
        assert np.isclose(m["f1"], f1_score(y, pred))
        assert np.isclose(m["specificity"], recall_score(1 - y, 1 - pred))
        assert np.isclose(m["balanced_accuracy"], balanced_accuracy_score(y, pred))
        assert np.isclose(m["roc_auc"], roc_auc_score(y, p))
        assert np.isclose(m["average_precision"], average_precision_score(y, p))
        assert np.isclose(m["brier"], brier_score_loss(y, p))
        assert m["tp"] + m["fp"] + m["tn"] + m["fn"] == len(y)


def test_best_threshold_is_optimal_by_brute_force():
    y, p = _data(1)
    thr, f1 = best_f1_threshold(y, p)
    brute = max(f1_score(y, (p >= t).astype(int)) for t in np.unique(p))
    assert np.isclose(f1, brute) and np.isclose(f1_score(y, (p >= thr).astype(int)), f1)


def test_bootstrap_ci_contains_point_estimate():
    y, p = _data(2)
    lo, hi = bootstrap_ci(y, p, lambda a, b: compute_metrics(a, b)["f1"], n_boot=300)
    assert lo <= compute_metrics(y, p)["f1"] <= hi


def test_mcnemar_counts():
    y = np.array([1, 1, 0, 0, 1]); a = np.array([1, 0, 0, 1, 1]); b = np.array([1, 1, 0, 0, 0])
    r = mcnemar(y, a, b)
    assert r["a_right_b_wrong"] == 1 and r["a_wrong_b_right"] == 2
