"""Alarm policies at a fixed false-alarm budget, evaluated offline on saved per-decision predictions.

For every run, each clip gives a sequence of decisions (time t_k; score s_k; for hazard/TOP runs also the
multi-horizon curve F_k(h), h = 0.2 .. 3.0 s). A policy maps the sequence to an alarm statistic a_k; an alarm
is raised when a_k >= theta. theta is set so that a share `fpr` of the decisions of negative clips alarm
(frame-level FPR, as in TOP). Metrics, per policy and run:
  mTTA      mean over positives of (event time - first alarm in [onset, event)), 0 if no alarm
  rec@1s    share of positives with a first alarm at least 1 s before the event
  mTTA_curve mean TTA over FPR in (0, fpr] (TOP's mTTA^fpr definition)
Policies (all methods): score, ema (smoothed score), persist2 (2 consecutive decisions).
Policies (curve methods): F@h for h in 1.0/1.5/2.0/2.5, mh_or (max over horizons of the negative-quantile of
F(h), i.e. horizon-normalised OR), ettc (minus the expected time to event within 3 s).

usage: python src/alarm_policy.py nexar|dad
"""

import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DELTA, K = 0.2, 15
HS = (1.0, 1.5, 2.0, 2.5)


def clip_meta(ds):
    """Global clip index -> (label, event time, onset time). Cache arrays are sorted by clip id."""
    if ds == "nexar":
        tr = pd.read_csv(ROOT / "notes/nexar_meta/train.csv", dtype={"id": str}).sort_values("id").reset_index(drop=True)
        return {i: (int(r.target), float(r.time_of_event) if r.target else np.inf,
                    float(r.time_of_alert) if r.target else np.inf) for i, r in tr.iterrows()}
    recs = {}
    for p in glob.glob(str(ROOT / "results/kaggle/*pre-dad*/out/dad*/shard*/index.jsonl")):
        for ln in open(p):
            r = json.loads(ln)
            recs[r["clip"]] = r
    keys = sorted(recs)
    return {i: (int(recs[k]["label"]), 4.5 if recs[k]["label"] else np.inf, 0.0) for i, k in enumerate(keys)}


def sequences(z, m):
    """Per clip: sorted times, score at h*, curve (or None)."""
    t, clip = z["t"], z["clip"]
    h = m["h_star"]
    s = z[f"s{h}"]
    curves = z["curves"] if z["curves"].size else None
    out = {}
    for c in np.unique(clip):
        mk = np.where(clip == c)[0]
        o = mk[np.argsort(t[mk])]
        out[int(c)] = (t[o], s[o], curves[o] if curves is not None else None)
    return out


def policies(seqs, has_curve, neg_ref):
    """Return {policy: {clip: alarm statistic sequence}}."""
    P = {"score": {}, "ema": {}, "persist2": {}}
    if has_curve:
        for h in HS:
            P[f"F@{h}"] = {}
        P["mh_or"], P["ettc"] = {}, {}
    for c, (t, s, F) in seqs.items():
        P["score"][c] = s
        e = np.empty_like(s)
        acc = s[0]
        for k in range(len(s)):
            acc = 0.6 * acc + 0.4 * s[k]
            e[k] = acc
        P["ema"][c] = e
        P["persist2"][c] = np.minimum(s, np.r_[s[:1], s[:-1]])
        if has_curve:
            for h in HS:
                P[f"F@{h}"][c] = F[:, int(round(h / DELTA)) - 1]
            # horizon-normalised OR: each horizon's F mapped to its quantile among negative decisions
            qs = [np.searchsorted(neg_ref[h], F[:, int(round(h / DELTA)) - 1]) / len(neg_ref[h]) for h in HS]
            P["mh_or"][c] = np.max(np.stack(qs), axis=0)
            S = 1 - F
            P["ettc"][c] = -(S.sum(1) * DELTA)            # minus E[min(T, 3 s)]
    return P


def evaluate(stat, seqs, meta, fpr=0.1):
    neg = np.concatenate([stat[c] for c in stat if meta[c][0] == 0])
    thr_all = -np.sort(-neg)
    n_keep = max(1, int(len(thr_all) * fpr))
    theta = thr_all[n_keep - 1]
    ttas, rec1, curve_ttas = [], [], []
    ths = thr_all[:n_keep]
    for c in stat:
        lab, te, onset = meta[c]
        if not lab:
            continue
        t = seqs[c][0]
        a = stat[c]
        w = (t >= onset - 1e-6) & (t < te)
        tw, aw = t[w], a[w]
        hit = np.where(aw >= theta)[0]
        tta = te - tw[hit[0]] if len(hit) else 0.0
        ttas.append(tta)
        rec1.append(tta >= 1.0)
        if len(tw):
            hm = aw[:, None] >= ths[None, :]
            first = np.argmax(hm, axis=0)
            curve_ttas.append(np.where(hm.any(0), te - tw[first], 0.0))
    return {"mTTA": float(np.mean(ttas)), "rec@1s": float(np.mean(rec1)),
            "mTTA_curve": float(np.mean(curve_ttas)) if curve_ttas else np.nan}


def main(ds):
    meta = clip_meta(ds)
    pat = "results/kaggle/heads-nexar/out/runs/ncv_*_s0" if ds == "nexar" else "results/kaggle/heads-dad/out/runs/dad_*_s[0-4]"
    rows = []
    for rd in sorted(glob.glob(str(ROOT / pat))):
        name = os.path.basename(rd)
        if "_abl_" in name or "_rob_" in name or not os.path.exists(f"{rd}/preds.npz"):
            continue
        z = np.load(f"{rd}/preds.npz")
        m = json.load(open(f"{rd}/metrics.json"))
        seqs = sequences(z, m)
        has_curve = z["curves"].size > 0
        neg_ref = None
        if has_curve:
            negF = np.concatenate([seqs[c][2] for c in seqs if meta[c][0] == 0])
            neg_ref = {h: np.sort(negF[:, int(round(h / DELTA)) - 1]) for h in HS}
        for pol, stat in policies(seqs, has_curve, neg_ref).items():
            r = evaluate(stat, seqs, meta)
            rows.append({"run": name, "method": m["method"], "policy": pol, **r})
    df = pd.DataFrame(rows)
    g = df.groupby(["method", "policy"])[["mTTA", "rec@1s", "mTTA_curve"]].agg(["mean", "std"]).round(3)
    g.columns = [f"{a}{'' if b == 'mean' else '±'}" for a, b in g.columns]
    pd.set_option("display.width", 200)
    print(f"{ds}: FPR budget 10 % of negative decisions; runs per method = {df.groupby('method').run.nunique().to_dict()}")
    print(g.to_string())
    out = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"alarm_policy_{ds}.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
