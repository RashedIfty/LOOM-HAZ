"""Paired statistics: LOOM-HAZ vs each baseline.

  python src/stats.py runs     # Wilcoxon signed-rank over paired runs (same seed/fold) per protocol + Holm
  python src/stats.py boot <results_dir> <ours_group> <baseline_group> [...]   # clip-cluster paired bootstrap
                               #   of the difference in video-level AP (DAD/CCD/cross) or Nexar crop mAP
Reads results/tables/runs.csv (from src/collect.py) and the runs' preds.npz files.
"""

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle" / "bundle"))
import evaluate as E  # noqa: E402


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run_max = 0.0
    for r, i in enumerate(order):
        run_max = max(run_max, (len(p) - r) * p[i])
        adj[i] = min(1.0, run_max)
    return adj


def paired_runs():
    df = pd.read_csv(ROOT / "results" / "tables" / "runs.csv")
    out = []
    for proto, metric in (("nexar_cv", "mAP"), ("dad", "ustring_AP"), ("ccd", "ustring_AP"), ("cross", "ustring_AP")):
        d = df[(df.protocol == proto) & df.run.str.contains("_abl_|_rob_") == False]  # noqa: E712
        if proto == "cross":
            d = d.assign(key=d.run.str.replace(r"_(loomhaz|b\d_\w+?)_s\d+$", "", regex=True))
        else:
            d = d.assign(key=proto)
        for key, g in d.groupby("key"):
            ours = g[g.method == "loomhaz"].set_index(["fold", "seed"])[metric]
            rows = []
            for m, gb in g[g.method != "loomhaz"].groupby("method"):
                b = gb.set_index(["fold", "seed"])[metric]
                common = ours.index.intersection(b.index)
                if len(common) < 3:
                    continue
                diff = ours[common].values - b[common].values
                p = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
                rows.append({"setting": key, "baseline": m, "n_pairs": len(common), "ours": ours[common].mean(),
                             "baseline_score": b[common].mean(), "diff": diff.mean(), "p_wilcoxon": p})
            if rows:
                r = pd.DataFrame(rows)
                r["p_holm"] = holm(r.p_wilcoxon)
                out.append(r)
    res = pd.concat(out) if out else pd.DataFrame()
    res.to_csv(ROOT / "results" / "tables" / "paired_runs.csv", index=False)
    print(res.round(4).to_string(index=False))


def load_preds(d, run):
    p = glob.glob(f"{d}/**/runs/{run}/preds.npz", recursive=True)
    m = glob.glob(f"{d}/**/runs/{run}/metrics.json", recursive=True)
    z = np.load(p[0])
    return z, json.load(open(m[0]))


def video_scores(z, h):
    """Video-level score per clip: max over its decisions (decisions are strictly before the event)."""
    s, clip = z[f"s{h}"], z["clip"]
    u = np.unique(clip)
    return u, np.array([s[clip == c].max() for c in u])


def boot(d, ours_run, base_runs, labels_by_clip_index, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    zo, mo = load_preds(d, ours_run)
    uo, so = video_scores(zo, mo["h_star"])
    y = np.array([labels_by_clip_index[c] for c in uo])
    res = []
    for br in base_runs:
        zb, mb = load_preds(d, br)
        ub, sb = video_scores(zb, mb["h_star"])
        assert np.array_equal(uo, ub)
        diffs = []
        for _ in range(n):
            ii = rng.integers(0, len(uo), len(uo))
            if y[ii].min() == y[ii].max():
                continue
            diffs.append(E.average_precision(y[ii], so[ii]) - E.average_precision(y[ii], sb[ii]))
        diffs = np.array(diffs)
        res.append({"baseline": br, "diff": E.average_precision(y, so) - E.average_precision(y, sb),
                    "ci_lo": np.percentile(diffs, 2.5), "ci_hi": np.percentile(diffs, 97.5),
                    "p_one_sided": float(np.mean(diffs <= 0))})
    return pd.DataFrame(res)


if __name__ == "__main__":
    if sys.argv[1] == "runs":
        paired_runs()
    else:
        sys.exit("boot mode: call boot() from a notebook with the clip labels of the evaluation set")
