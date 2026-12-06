"""Tests for kaggle/bundle/evaluate.py (numpy only; uses scikit-learn as the reference when available).

Run: python tests/test_evaluate.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kaggle" / "bundle"))
import evaluate as E  # noqa: E402


def test_ap_auc_match_sklearn():
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score
    except ImportError:
        print("  (sklearn missing, skipped)")
        return
    rng = np.random.default_rng(0)
    for _ in range(50):
        n = rng.integers(10, 300)
        y = rng.random(n) < 0.4
        if y.all() or not y.any():
            continue
        s = np.round(rng.random(n) + 0.5 * y, 2)            # rounding creates ties
        assert abs(E.average_precision(y, s) - average_precision_score(y, s)) < 1e-12
        assert abs(E.roc_auc(y, s) - roc_auc_score(y, s)) < 1e-12


def test_nexar_map():
    y = np.array([1, 0, 1, 0, 1, 0])
    s = np.array([0.9, 0.1, 0.8, 0.2, 0.3, 0.7])
    g = np.array([0.5, 0.5, 1.0, 1.0, 1.5, 1.5])
    r = E.nexar_map(s, y, g)
    assert r["AP@0.5"] == 1.0 and r["AP@1.0"] == 1.0 and abs(r["AP@1.5"] - 0.5) < 1e-12
    assert abs(r["mAP"] - 2.5 / 3) < 1e-12


def test_partial_auc_perfect_and_random():
    y = np.r_[np.ones(50), np.zeros(50)]
    assert abs(E.partial_auc(y, np.r_[np.ones(50), np.zeros(50)], 0.1) - 1.0) < 1e-9
    rng = np.random.default_rng(1)
    y = rng.random(20000) < 0.5
    pa = E.partial_auc(y.astype(int), rng.random(20000), 0.1)
    assert abs(pa - 0.05) < 0.01                              # random classifier: FPR/2 on average


def test_top_metrics_and_ustring_sanity():
    rng = np.random.default_rng(2)
    preds, labels, acc = [], [], []
    for i in range(40):
        pos = i < 20
        T = 50
        base = rng.random(T) * 0.2
        if pos:
            base[30:] += np.linspace(0, 0.8, 20)               # rising risk before the accident at frame 49
        preds.append(np.clip(base, 0, 1))
        labels.append(pos)
        acc.append(T - 1 if pos else 0)
    r = E.top_metrics(preds, labels, acc, fps=10.0)
    assert r["mAUC"] > 0.9 and r["mTTA^0.1"] > 0.5, r
    AP, mTTA, R80 = E.ustring_evaluation(np.stack(preds), np.array(labels, int), np.array([49] * 40), fps=10.0)
    assert AP > 0.9 and mTTA > 0, (AP, mTTA)


def test_survival_metrics():
    rng = np.random.default_rng(3)
    n, K = 4000, 15
    risk = rng.random(n)                                     # true per-decision hazard multiplier
    h = np.clip(0.02 + 0.2 * risk[:, None] * np.ones(K), 0, 0.99)
    hit = rng.random((n, K)) < h
    first = np.where(hit.any(1), hit.argmax(1) + 1, K + 1)
    cens = rng.integers(0, K + 1, n)
    is_event = (first <= K) & (first <= cens)
    eb = np.where(is_event, first, 0)
    cb = np.where(is_event, 0, np.minimum(cens, first - 1))
    surv_true = np.cumprod(1 - h, axis=1)
    surv_const = np.tile(surv_true.mean(0), (n, 1))
    c_true = E.cindex_td(surv_true, is_event, eb, cb)
    c_const = E.cindex_td(surv_const, is_event, eb, cb)
    assert c_true > 0.6 and abs(c_const - 0.5) < 1e-9, (c_true, c_const)
    assert E.integrated_brier(surv_true, is_event, eb, cb) < E.integrated_brier(1 - 0 * surv_const + 0, is_event, eb, cb)
    e = E.ece_at_horizon(1 - surv_true[:, 4], is_event, eb, cb, 5)
    assert e["ece"] < 0.03, e
    assert E.monotonicity_violation_rate(np.array([[0.1, 0.2, 0.3], [0.3, 0.2, 0.4]])) == 0.5


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print("ok ", fn.__name__)
    print(f"all {len(tests)} tests passed")
