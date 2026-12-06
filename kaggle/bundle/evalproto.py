"""DAD / CCD evaluation of per-decision scores (same protocol as train_head.py's evaluate_set), for scripts
that cannot import train_head.py (it parses arguments at import). Used by finetune.py.

score_full: array over all decisions of `arr` (NaN where not predicted); clips: the evaluated clip dicts.
"""

from __future__ import annotations

import numpy as np

import evaluate as E

HORIZONS = (1.0, 1.5, 2.0, 2.5)


def clip_sequences(arr, clips, score, fps=10.0):
    seqs, labels, acc = [], [], []
    for c in clips:
        s, e = c["dec_start"], c["dec_end"]
        t = np.asarray(arr["t"][s:e])
        seg = np.asarray(arr["seg"][s:e])
        last = seg == seg.max()
        t, sc = t[last], score[s:e][last]
        if len(t) == 0:
            continue
        grid = np.arange(t[0], t[-1] + 1e-6, 1.0 / fps)
        k = np.clip(np.searchsorted(t, grid + 1e-6) - 1, 0, len(t) - 1)
        seqs.append(sc[k])
        labels.append(int(c["label"]))
        acc.append(len(grid) - 1 if c["label"] else 0)
    return seqs, labels, acc


def clip_metrics(arr, clips, score_full):
    r = {}
    seqs, labels, acc = clip_sequences(arr, clips, score_full)
    r.update({f"top_{k}": v for k, v in E.top_metrics(seqs, labels, acc).items()})
    ds = clips[0]["dataset"]
    nat_fps, n_fr = (20.0, 100) if ds == "dad" else (10.0, 50)
    P_ = np.zeros((len(clips), n_fr), np.float32)
    toa = np.zeros(len(clips))
    for ci, c in enumerate(clips):
        t = np.asarray(arr["t"][c["dec_start"]:c["dec_end"]])
        sc = score_full[c["dec_start"]:c["dec_end"]]
        ft = np.arange(n_fr) / nat_fps
        k = np.clip(np.searchsorted(t, ft + 1e-6) - 1, 0, len(t) - 1)
        P_[ci] = sc[k]
        toa[ci] = (90 if ds == "dad" else round(c["t_event"] * 10)) if c["label"] else n_fr + 1
    labs = np.array([int(c["label"]) for c in clips])
    APu, mTTA, R80 = E.ustring_evaluation(P_, labs, toa, fps=nat_fps)
    r.update(ustring_AP=APu, ustring_mTTA=mTTA, ustring_TTA_R80=R80)
    vid = [P_[i, :int(toa[i])].max() if labs[i] else P_[i].max() for i in range(len(clips))]
    r["video_AP"] = E.average_precision(labs, vid)
    return r


def evaluate_curves(arr, clips, idx, curves, K=15, delta=0.2):
    """curves: (len(idx), K) incidence F(t, h) for decisions idx. Metrics per horizon + survival block."""
    res = {}
    for h in HORIZONS:
        full = np.full(len(arr["t"]), np.nan, np.float32)
        full[idx] = curves[:, int(round(h / delta)) - 1]
        res[f"h{h}"] = clip_metrics(arr, clips, full)
    ie, eb, cb = (np.asarray(arr[k])[idx] for k in ("is_event", "event_bin", "censor_bin"))
    if np.ptp(curves, axis=1).max() > 1e-6:           # a real multi-horizon curve (not a repeated score)
        surv = 1 - curves
        res["survival"] = {"cindex_td": E.cindex_td(surv, ie, eb, cb), "ibs": E.integrated_brier(surv, ie, eb, cb),
                           "ece_1s": E.ece_at_horizon(curves[:, 4], ie, eb, cb, 5, K=K),
                           "ece_2s": E.ece_at_horizon(curves[:, 9], ie, eb, cb, 10, K=K),
                           "monotone_violation": E.monotonicity_violation_rate(curves)}
    return res


def primary(r):
    for k in ("ustring_AP", "video_AP", "top_mAUC"):
        v = r.get(k)
        if v is not None and np.isfinite(v):
            return float(v)
    return -1.0
