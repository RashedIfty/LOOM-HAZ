"""Evaluation metrics for LOOM-HAZ and all baselines (pure numpy).

  nexar_map            competition metric: AP per offset group (0.5/1.0/1.5 s), then the mean
  average_precision    step-wise AP identical to sklearn.metrics.average_precision_score
  ustring_evaluation   AP, mTTA, TTA@R80 on per-frame scores (DAD/CCD protocol), vendored from UString
  top_metrics          false-alarm-constrained AUC^0.1 per offset, mAUC^0.1, mTTA^0.1 (protocol of TOP)
  cindex_td            time-dependent concordance on discrete bins (Antolini-style)
  integrated_brier     integrated Brier score with inverse-probability-of-censoring weights
  ece_at_horizon       expected calibration error of F(t, h) on decisions with known status at h
  monotonicity_violation_rate  share of decisions whose multi-horizon scores decrease with horizon
"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- AP / Nexar
def average_precision(y, s) -> float:
    """Same definition as sklearn average_precision_score: sum_n (R_n - R_{n-1}) P_n over thresholds."""
    y, s = np.asarray(y).astype(bool), np.asarray(s, float)
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    distinct = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    tp = np.cumsum(y)[distinct]
    fp = (distinct + 1) - tp
    prec = tp / (tp + fp)
    rec = tp / y.sum()
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def nexar_map(scores, labels, groups, offsets=(0.5, 1.0, 1.5)) -> dict:
    """Mean of AP over offset groups; every clip (positive or negative) belongs to one group."""
    scores, labels, groups = map(np.asarray, (scores, labels, groups))
    out = {}
    for o in offsets:
        m = np.isclose(groups, o)
        out[f"AP@{o}"] = average_precision(labels[m], scores[m])
    out["mAP"] = float(np.mean([out[f"AP@{o}"] for o in offsets]))
    return out


def roc_auc(y, s) -> float:
    """Mann-Whitney AUC with ties counted as 1/2."""
    y, s = np.asarray(y).astype(bool), np.asarray(s, float)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    # average ranks over ties
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, ranks)
    ranks = (sums / cnt)[inv]
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


# --------------------------------------------------------------------------- UString protocol
# The function below is copied from UString (src/eval_tools.py, function `evaluation`) without
# changes to its logic (array sizing only, see below) so that DAD/CCD numbers are comparable with published results.
# MIT License, Copyright (c) 2020 Wentao Bao. https://github.com/Cogito2012/UString
def ustring_evaluation(all_pred, all_labels, time_of_accidents, fps=20.0):
    """all_pred (N, T) per-frame scores; all_labels (N,); time_of_accidents (N,) frame index.
    Returns AP, mTTA (s), TTA@R80 (s)."""
    preds_eval = []
    min_pred = np.inf
    n_frames = 0
    for idx, toa in enumerate(time_of_accidents):
        if all_labels[idx] > 0:
            pred = all_pred[idx, :int(toa)]  # positive video
        else:
            pred = all_pred[idx, :]  # negative video
        min_pred = np.min(pred) if min_pred > np.min(pred) else min_pred
        preds_eval.append(pred)
        n_frames += len(pred)
    total_seconds = all_pred.shape[1] / fps
    # Only change to the original: arrays sized for the threshold count too (the original sized them by
    # n_frames, which overflows on very small evaluation sets); the computed metrics are unchanged.
    n_slots = max(n_frames, len(np.arange(max(min_pred, 0), 1.0, 0.001)) + 1)
    Precision = np.zeros((n_slots))
    Recall = np.zeros((n_slots))
    Time = np.zeros((n_slots))
    cnt = 0
    for Th in np.arange(max(min_pred, 0), 1.0, 0.001):
        Tp = 0.0
        Tp_Fp = 0.0
        time = 0.0
        counter = 0.0
        for i in range(len(preds_eval)):
            tp = np.where(preds_eval[i] * all_labels[i] >= Th)
            Tp += float(len(tp[0]) > 0)
            if float(len(tp[0]) > 0) > 0:
                time += tp[0][0] / float(time_of_accidents[i])
                counter = counter + 1
            Tp_Fp += float(len(np.where(preds_eval[i] >= Th)[0]) > 0)
        if Tp_Fp == 0:
            continue
        else:
            Precision[cnt] = Tp / Tp_Fp
        if np.sum(all_labels) == 0:
            continue
        else:
            Recall[cnt] = Tp / np.sum(all_labels)
        if counter == 0:
            continue
        else:
            Time[cnt] = (1 - time / counter)
        cnt += 1
    new_index = np.argsort(Recall)
    Precision = Precision[new_index]
    Recall = Recall[new_index]
    Time = Time[new_index]
    _, rep_index = np.unique(Recall, return_index=1)
    rep_index = rep_index[1:]
    new_Time = np.zeros(len(rep_index))
    new_Precision = np.zeros(len(rep_index))
    for i in range(len(rep_index) - 1):
        new_Time[i] = np.max(Time[rep_index[i]:rep_index[i + 1]])
        new_Precision[i] = np.max(Precision[rep_index[i]:rep_index[i + 1]])
    new_Time[-1] = Time[rep_index[-1]]
    new_Precision[-1] = Precision[rep_index[-1]]
    new_Recall = Recall[rep_index]
    AP = 0.0
    if new_Recall[0] != 0:
        AP += new_Precision[0] * (new_Recall[0] - 0)
    for i in range(1, len(new_Precision)):
        AP += (new_Precision[i - 1] + new_Precision[i]) * (new_Recall[i] - new_Recall[i - 1]) / 2
    mTTA = np.mean(new_Time) * total_seconds
    sort_time = new_Time[np.argsort(new_Recall)]
    sort_recall = np.sort(new_Recall)
    TTA_R80 = sort_time[np.argmin(np.abs(sort_recall - 0.8))] * total_seconds
    return float(AP), float(mTTA), float(TTA_R80)


# --------------------------------------------------------------------------- TOP protocol
def partial_auc(y, s, fpr_max=0.1) -> float:
    """ROC area up to FPR fpr_max, normalised by fpr_max (TOP's `auc`, trapezoid on the sorted list)."""
    y, s = np.asarray(y), np.asarray(s, float)
    order = np.argsort(s)[::-1]
    ys = y[order]
    P, N = np.sum(y == 1), np.sum(y == 0)
    tpr = np.r_[0.0, np.cumsum(ys == 1) / P]
    fpr = np.r_[0.0, np.cumsum(ys == 0) / N]
    keep = fpr <= fpr_max
    stop = np.argmin(keep[1:]) + 1 if not keep.all() else len(fpr)
    a = np.sum((fpr[1:stop] - fpr[:stop - 1]) * (tpr[1:stop] + tpr[:stop - 1]) / 2)
    return float(a / fpr_max)


def top_metrics(preds, labels, accident_inds, abnormal_start_inds=None, fps=10.0, fpr_max=0.1) -> dict:
    """Re-implementation of TOP's AnticipationMetric.calculate (Apache-2.0, github.com/happytianhao/TOP).

    preds  list of per-frame score arrays at `fps` (10 fps in TOP); for positives the sequence must
           end at the accident frame. accident_inds: index of the accident frame per video (positives).
    AUC^lambda at offset o uses, for positives, the max score in the 0.5 s window ending o seconds
    before the end, and for negatives the max over their last 0.5 s.
    mTTA^lambda: thresholds are the sorted frame scores of negative videos; for each threshold the
    time from the first crossing (after the abnormal start, or from the start) to the accident is
    averaged over positives (0 if never crossed); the mean is taken over the lowest-FPR fpr_max share.
    """
    w = int(round(0.5 * fps))
    labels = [bool(x) for x in labels]
    pos = [p for p, y in zip(preds, labels) if y]
    neg = [p for p, y in zip(preds, labels) if not y]
    out = {}
    pn = np.array([np.max(p[-w:]) for p in neg])
    for k, o in enumerate((0.0, 0.5, 1.0, 1.5)):
        pp = np.array([np.max(p[len(p) - (k + 1) * w:len(p) - k * w]) if len(p) >= (k + 1) * w else 0.0 for p in pos])
        y = np.r_[np.ones(len(pp)), np.zeros(len(pn))]
        sc = np.r_[pp, pn]
        out[f"AUC^{fpr_max}@{o}s"] = partial_auc(y, sc, fpr_max)
        out[f"AUC@{o}s"] = roc_auc(y, sc)
        out[f"AP@{o}s"] = average_precision(y, sc)
    out[f"mAUC^{fpr_max}"] = float(np.mean([out[f"AUC^{fpr_max}@{o}s"] for o in (0.5, 1.0, 1.5)]))
    out["mAUC"] = float(np.mean([out[f"AUC@{o}s"] for o in (0.5, 1.0, 1.5)]))
    out["mAP_offsets"] = float(np.mean([out[f"AP@{o}s"] for o in (0.5, 1.0, 1.5)]))
    thr = -np.sort(-np.concatenate(neg))
    acc = [i for i, y in zip(accident_inds, labels) if y]
    starts = ([s for s, y in zip(abnormal_start_inds, labels) if y] if abnormal_start_inds is not None
              else [0] * len(pos))
    n_keep = max(1, int(len(thr) * fpr_max))
    th = thr[:n_keep]
    ttas = []
    for p, i, s0 in zip(pos, acc, starts):
        seg = np.asarray(p)[s0:i + 1]
        hit = seg[:, None] >= th[None, :]
        first = np.argmax(hit, axis=0)
        ttas.append(np.where(hit.any(0), (i - s0 - first) / fps, 0.0))
    out[f"mTTA^{fpr_max}"] = float(np.mean(ttas)) if ttas else float("nan")
    return out


# --------------------------------------------------------------------------- survival metrics
def _km_censoring(is_event, event_bin, censor_bin, K):
    """Kaplan-Meier estimate of the censoring survival G(k) = P(C > k), k = 0..K."""
    t = np.where(is_event, event_bin, censor_bin)
    G = np.ones(K + 1)
    g = 1.0
    for k in range(1, K + 1):
        at_risk = np.sum(t >= k)
        cens_k = np.sum((~is_event) & (censor_bin == k))
        if at_risk > 0:
            g *= 1 - cens_k / at_risk
        G[k] = g
    return G


def integrated_brier(surv, is_event, event_bin, censor_bin) -> float:
    """IPCW integrated Brier score over bins 1..K. surv (n, K) = S(k) per decision."""
    n, K = surv.shape
    is_event = np.asarray(is_event, bool)
    G = _km_censoring(is_event, np.asarray(event_bin), np.asarray(censor_bin), K)
    bs = []
    for k in range(1, K + 1):
        died = is_event & (event_bin <= k)
        alive = np.where(is_event, event_bin > k, censor_bin >= k)
        w_d = np.where(died, 1.0 / np.maximum(G[np.clip(event_bin - 1, 0, K)], 1e-6), 0.0)
        w_a = np.where(alive, 1.0 / max(G[k], 1e-6), 0.0)
        bs.append(np.mean(w_d * surv[:, k - 1] ** 2 + w_a * (1 - surv[:, k - 1]) ** 2))
    return float(np.mean(bs))


def cindex_td(surv, is_event, event_bin, censor_bin) -> float:
    """Antolini time-dependent concordance on discrete bins.

    A pair (i, j) is comparable if i has an event at bin e_i and j is known event-free through e_i
    (event later, or censored at or after e_i). Concordant if S_i(e_i) < S_j(e_i); ties count 1/2.
    """
    is_event = np.asarray(is_event, bool)
    event_bin, censor_bin = np.asarray(event_bin), np.asarray(censor_bin)
    conc = total = 0.0
    for k in np.unique(event_bin[is_event]):
        a = surv[is_event & (event_bin == k), k - 1]
        b_mask = np.where(is_event, event_bin > k, censor_bin >= k)
        b = np.sort(surv[b_mask, k - 1])
        if len(a) == 0 or len(b) == 0:
            continue
        lo = np.searchsorted(b, a, side="left")
        hi = np.searchsorted(b, a, side="right")
        conc += np.sum(len(b) - hi) + 0.5 * np.sum(hi - lo)
        total += len(a) * len(b)
    return float(conc / total) if total else float("nan")


def status_at(is_event, event_bin, censor_bin, kh):
    """(known, y): whether the event status within kh bins is known, and the label."""
    is_event = np.asarray(is_event, bool)
    y = is_event & (event_bin <= kh)
    known = y | np.where(is_event, event_bin > kh, censor_bin >= kh)
    return known, y


def ece_at_horizon(F, is_event, event_bin, censor_bin, kh, n_bins=15, K=None) -> dict:
    """ECE and Brier score of the predicted incidence F (n,) within kh bins.

    Only decisions with known status at kh can be scored, and events are observed more often than
    long event-free spans, so the known subset over-represents events. Inverse-probability-of-
    censoring weights (Kaplan-Meier estimate of the censoring distribution) remove this bias:
    events at bin e get weight 1/G(e-1), decisions known event-free through kh get 1/G(kh).
    """
    is_event = np.asarray(is_event, bool)
    event_bin, censor_bin = np.asarray(event_bin), np.asarray(censor_bin)
    K = K or int(max(event_bin.max(initial=0), censor_bin.max(initial=0), kh))
    G = _km_censoring(is_event, event_bin, censor_bin, K)
    known, y = status_at(is_event, event_bin, censor_bin, kh)
    w_all = np.where(y, 1.0 / np.maximum(G[np.clip(event_bin - 1, 0, K)], 1e-6), 1.0 / max(G[kh], 1e-6))
    f, y, w = np.asarray(F, float)[known], y[known].astype(float), w_all[known]
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(f, edges[1:-1]), 0, n_bins - 1)
    ece, W = 0.0, w.sum()
    for b in range(n_bins):
        m = idx == b
        if m.any():
            wb = w[m]
            ece += wb.sum() / W * abs(np.average(f[m], weights=wb) - np.average(y[m], weights=wb))
    brier = float(np.average((f - y) ** 2, weights=w)) if len(f) else float("nan")
    return {"ece": float(ece), "brier": brier, "n_known": int(known.sum()),
            "base_rate_ipcw": float(np.average(y, weights=w)) if len(y) else float("nan")}


def monotonicity_violation_rate(multi_horizon_scores, tol=1e-6) -> float:
    """Share of decisions whose scores for increasing horizons ever decrease (e.g. TOP-style heads)."""
    s = np.asarray(multi_horizon_scores, float)
    return float(np.mean(np.any(np.diff(s, axis=1) < -tol, axis=1)))
