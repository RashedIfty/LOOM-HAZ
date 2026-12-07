"""Every number in the manuscript, regenerated from stored run outputs.

Inputs (regenerate them first):
  results/tables/runs.csv            src/collect.py over the head / fine-tuning result folders (DAD, CCD, Nexar CV)
  results/nexar_test/scores_by_run.csv and results/nexar_test/<run>.csv   src/score_nexar_test.py (official metric)
  results/kaggle/tre-*/out/runs/ft_dad_*/metrics.json                      end-to-end DAD runs
  results/kaggle/bench/out/bench_latency.json                              T4 latency benchmark
Outputs: paper/numbers.json and paper/tables/*.tex (booktabs rows; captions live in the manuscript).

usage: python src/paper_numbers.py
"""

import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
TAB = PAPER / "tables"
SOL = ROOT / "notes" / "nexar_meta" / "solution.csv"
N = {}                                                   # numbers.json


def f3(x):
    return "--" if x is None or not np.isfinite(x) else f"{x:.3f}"


def pm(mean, sd, n, d=3):
    if mean is None or not np.isfinite(mean):
        return "--"
    if n is None or n < 2 or sd is None or not np.isfinite(sd):
        return f"{mean:.{d}f}"
    return f"{mean:.{d}f} $\\pm$ {sd:.{d}f}"


def write(name, rows):
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / f"{name}.tex").write_text("\n".join(rows) + "\n")


# ------------------------------------------------------------------ head / fine-tuning runs (DAD, CCD, Nexar CV)
runs = pd.read_csv(ROOT / "results" / "tables" / "runs.csv")


def grp(g, col):
    v = runs.loc[runs.group == g, col].astype(float).dropna().values
    return (float(v.mean()) if len(v) else np.nan, float(v.std(ddof=1)) if len(v) > 1 else np.nan, len(v), v)


def record(key, g, cols=("ustring_AP", "ustring_mTTA", "top_mAUC^0.1", "top_mTTA^0.1", "video_AP", "cindex", "ibs",
                         "ece_1s", "ece_2s", "mono_viol", "mAP")):
    out = {}
    for c in cols:
        m, s, n, _ = grp(g, c)
        if n:
            out[c] = {"mean": m, "sd": s, "n": n}
    N[key] = out
    return out


# Frozen DAD, pooled video tokens (heads-dad, 5 seeds)
HEADS = [("loomhaz", "LOOM-HAZ (ours)"), ("b1_probe", "B1 attentive probe + BCE"), ("b2_dsa", "B2 DSA exponential loss"),
         ("b3_top", "B3 multi-horizon BCE (TOP)"), ("b4_riskprop", "B4 RiskProp"), ("b5_preact", "B5 PRE-ACT loss"),
         ("b6_flara", "B6 latent forecasting (FLaRA)"), ("b7_dsta", "B7 DSTA, bounding boxes only")]


def head_rows(prefix, label_map, cols):
    rows = []
    for h, lab in label_map:
        r = record(f"{prefix}{h}", f"{prefix}{h}")
        if not r:
            continue
        cells = []
        for c in cols:
            v = r.get(c)
            cells.append(pm(v["mean"], v["sd"], v["n"]) if v and c in ("ustring_AP", "mAP") else
                         (f"{v['mean']:.2f}" if v and "mTTA" in c else (f3(v["mean"]) if v else "--")))
        n = max(v["n"] for v in r.values())
        rows.append(f"{lab} & " + " & ".join(cells) + f" & {n} \\\\")
    return rows


dad_cols = ["ustring_AP", "ustring_mTTA", "top_mAUC^0.1", "top_mTTA^0.1", "ece_1s"]
write("dad_frozen_base", head_rows("dad_", HEADS, dad_cols))
write("ccd_frozen_base", head_rows("ccd_", HEADS, dad_cols))
write("ncv_frozen_base", head_rows("ncv_", HEADS, ["mAP", "ece_1s", "cindex"]))

# Frozen DAD with object-centric inputs (heads-dad-x s0-2 + heads-dad-x2 s3-4)
MX = [("loomhaz_roi_crop", "LOOM-HAZ (full): RoI + TTC-guided crop (ours)"), ("loomhaz_roi", "LOOM-HAZ + RoI-pooled features"),
      ("loomhaz_crop", "LOOM-HAZ + TTC-guided crop"), ("loomhaz_roi_cropc", "LOOM-HAZ + RoI + fixed central crop"),
      ("loomhaz_cropc", "LOOM-HAZ + fixed central crop"), ("loomhaz_base", "LOOM-HAZ, pooled video features only"),
      ("b2_roi", "B2 DSA + RoI-pooled features"), ("b7_roi_crop", "B7 DSTA + RoI + TTC-guided crop"),
      ("b2_roi_crop", "B2 DSA + RoI + TTC-guided crop"), ("b6_crop", "B6 latent forecasting + TTC-guided crop"),
      ("b5_crop", "B5 PRE-ACT loss + TTC-guided crop"), ("b1_crop", "B1 attentive probe + TTC-guided crop"),
      ("b4_crop", "B4 RiskProp + TTC-guided crop"), ("b3_crop", "B3 multi-horizon BCE + TTC-guided crop"),
      ("b1_cropc", "B1 attentive probe + fixed central crop")]
write("dad_frozen_extras", head_rows("mx_dad_", MX, dad_cols))

# paired-by-seed tests on DAD (same seeds and splits)
def seed_paired(g1, g2, col="ustring_AP"):
    a = runs[runs.group == g1].set_index("seed")[col]
    b = runs[runs.group == g2].set_index("seed")[col]
    s = sorted(set(a.index) & set(b.index))
    d = (a.loc[s] - b.loc[s]).values.astype(float)
    t = stats.ttest_rel(a.loc[s].values, b.loc[s].values) if len(s) > 1 else None
    return {"n": len(s), "mean_diff": float(d.mean()), "sd_diff": float(d.std(ddof=1)) if len(s) > 1 else None,
            "wins": int((d > 0).sum()), "p_ttest": float(t.pvalue) if t is not None else None}


N["dad_paired"] = {
    "full_vs_b2_roi": seed_paired("mx_dad_loomhaz_roi_crop", "mx_dad_b2_roi"),
    "full_vs_b7_roi_crop": seed_paired("mx_dad_loomhaz_roi_crop", "mx_dad_b7_roi_crop"),
    "guided_vs_fixed_crop": seed_paired("mx_dad_loomhaz_crop", "mx_dad_loomhaz_cropc"),
    "guided_vs_fixed_crop_roi": seed_paired("mx_dad_loomhaz_roi_crop", "mx_dad_loomhaz_roi_cropc"),
    "full_vs_base": seed_paired("mx_dad_loomhaz_roi_crop", "mx_dad_loomhaz_base"),
    "b1_guided_vs_fixed": seed_paired("mx_dad_b1_crop", "mx_dad_b1_cropc"),
}

# Ablations (frozen, DAD and Nexar CV) and robustness
ABL = [("loomhaz", "LOOM-HAZ, pooled video features"), ("abl_no_agents", "Without agent features"),
       ("abl_no_ego", "Without ego-motion features"), ("abl_no_tau", "Without TTC"), ("abl_no_bearing", "Without bearing rate"),
       ("abl_no_offset", "Without lateral offset"), ("abl_raw_boxes", "Box coordinates, no TTC features"),
       ("abl_no_video", "Without video features"), ("abl_pooled", "Without agent-level hazards"),
       ("abl_no_td", "Without TD consistency loss"), ("abl_td_monotone_riskprop", "RiskProp regularizers, no TD loss"),
       ("abl_bce_same_net", "BCE loss"), ("abl_multi_same_net", "Multi-horizon BCE loss"),
       ("abl_drop_censored", "Censored time steps discarded"), ("abl_no_agent_drop", "Without agent dropout"),
       ("abl_k24", "24 agents instead of 8"), ("abl_with_age", "Track age as input")]
rows = []


def sel(g, col, seeds=None, folds=None):
    d = runs[runs.group == g]
    if seeds is not None:
        d = d[d.seed.isin(seeds)]
    if folds is not None:
        d = d[d.fold.isin(folds)]
    v = d[col].astype(float).dropna().values
    return (float(v.mean()) if len(v) else np.nan, float(v.std(ddof=1)) if len(v) > 1 else np.nan, len(v))


ABL_N = {}
for k, lab in ABL:
    ref = k == "loomhaz"           # reference row: same seeds (DAD) and folds (Nexar CV) as the ablations
    dap = sel(f"dad_{k}", "ustring_AP", seeds=[0, 1, 2] if ref else None)
    dmauc = sel(f"dad_{k}", "top_mAUC^0.1", seeds=[0, 1, 2] if ref else None)[0]
    dece = sel(f"dad_{k}", "ece_1s", seeds=[0, 1, 2] if ref else None)[0]
    cmap = sel(f"ncv_{k}", "mAP", seeds=[0] if ref else None, folds=[0, 1, 2] if ref else None)
    if not dap[2] and not cmap[2]:
        continue
    ABL_N[k] = {"dad_ap": dap, "dad_mauc": dmauc, "dad_ece": dece, "ncv_map": cmap}
    rows.append(f"{lab} & {pm(dap[0], dap[1], dap[2])} & {f3(dmauc)} & {f3(dece)} & {f3(cmap[0])} \\\\")
N["ablations_matched"] = ABL_N
write("ablations", rows)

rows = []
for k, lab in [("loomhaz", "LOOM-HAZ"), ("b2_dsa", "B2 DSA"), ("b7_dsta", "B7 DSTA")]:
    cells = [f3(grp(f"dad_{k}", "ustring_AP")[0])]
    for r in ("rob_drop30_", "rob_drop50_", "rob_jit5_"):
        cells.append(f3(grp(f"dad_{r}{k}", "ustring_AP")[0]))
        record(f"dad_{r}{k}", f"dad_{r}{k}")
    if k != "b7_dsta":
        pass
    rows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
# robustness: figure (paper_figures.py)
N["detector_swap"] = {g: record(g, g) for g in runs.group.unique() if g.startswith("dad_det_")}

# Calibration / survival quality of the multi-horizon heads
rows = []
for ds, dl in (("dad", "DAD"), ("ccd", "CCD"), ("ncv", "Nexar CV")):
    for h, lab in (("loomhaz", "LOOM-HAZ"), ("b3_top", "B3 multi-horizon BCE"), ("abl_multi_same_net", "Multi-horizon BCE loss")):
        r = record(f"{ds}_{h}", f"{ds}_{h}")
        if not r or "cindex" not in r:
            continue
        rows.append(f"{dl} & {lab} & {f3(r['cindex']['mean'])} & {f3(r['ece_1s']['mean'])} & "
                    f"{f3(r['ece_2s']['mean'])} & {f3(r['mono_viol']['mean'])} \\\\")
write("calibration", rows)
if "mx_dad_loomhaz_roi_crop" in runs.group.values:
    record("mx_dad_loomhaz_roi_crop", "mx_dad_loomhaz_roi_crop")

# Cross-dataset transfer (frozen, no adaptation) and leak-free adaptation control
for g in [g for g in runs.group.unique() if g.startswith(("x_", "xdiag_", "udactl_", "uda_"))]:
    record(g, g)

# Fine-tuned DAD (last 4 blocks)
for g in [g for g in runs.group.unique() if g.startswith("ft_dad_")]:
    record(g, g)

rows = []
for g, lab in (("ft_dad_loomhaz", "LOOM-HAZ"), ("ft_dad_loomhaz_vo", "LOOM-HAZ without agent features"),
               ("ft_dad_b4_riskprop", "B4 RiskProp"), ("ft_dad_b1_probe", "B1 attentive probe + BCE")):
    m, sd, n, _ = grp(g, "ustring_AP")
    mt = grp(g, "ustring_mTTA")[0]
    rows.append(f"{lab} & {pm(m, sd, n)} & {mt:.2f} & {n} \\\\")
write("dad_ft", rows)

# ------------------------------------------------------------------ Nexar official test
sc = pd.read_csv(ROOT / "results" / "nexar_test" / "scores_by_run.csv")
_need = {"nfull_loomhaz", "ft_nexar_full_loomhaz", "ft_nexar_full_badas", "mx_nfull_loomhaz_roi_crop"}
if not _need.issubset(set(sc.group)):
    raise SystemExit(f"scores_by_run.csv is incomplete (missing {sorted(_need - set(sc.group))}); rescore all run folders first")
sol = pd.read_csv(SOL, dtype={"id": str})


def nx(g):
    d = sc[sc.group == g]
    if not len(d):
        return None
    r = {"n": int(len(d)), "runs": d.run.tolist()}
    for c in ("mAP_all", "mAP_Public", "mAP_Private", "AP_group0", "AP_group1", "AP_group2"):
        r[c] = {"mean": float(d[c].mean()), "sd": float(d[c].std(ddof=1)) if len(d) > 1 else None,
                "values": [float(x) for x in d[c]]}
    return r


def sub(run):
    return pd.read_csv(ROOT / "results" / "nexar_test" / f"{run}.csv", dtype={"id": str}).set_index("id")["score"]


def official(scores, solution=sol):
    m = solution.merge(scores.rename("score"), left_on="id", right_index=True, how="left").fillna(0)
    return float(np.mean([average_precision_score(m.loc[m.group == g, "target"], m.loc[m.group == g, "score"])
                          for g in sorted(m.group.unique())]))


def ensemble(run_list):
    """Rank-mean over runs (scales differ between runs)."""
    return pd.concat([sub(r).rank(pct=True) for r in run_list], axis=1).mean(1)


NX = {}
for g in sorted(sc.group.unique()):
    NX[g] = nx(g)
    if NX[g]["n"] > 1:
        e = ensemble(NX[g]["runs"])
        NX[g]["ensemble_mAP_all"] = official(e)
        NX[g]["ensemble_mAP_Private"] = official(e, sol[sol.Usage == "Private"])
N["nexar"] = NX


def nrow(g, lab, extra=""):
    r = NX.get(g)
    if r is None:
        return None
    ens = f3(r.get("ensemble_mAP_all")) if r["n"] > 1 else "--"
    return (f"{lab} & {pm(r['mAP_all']['mean'], r['mAP_all']['sd'], r['n'])} & {f3(r['mAP_Private']['mean'])} & "
            f"{ens} & {r['n']}{extra} \\\\")


FROZEN = [("nfull_loomhaz", "LOOM-HAZ (ours)"), ("nfull_b1_probe", "B1 attentive probe + BCE"), ("nfull_b2_dsa", "B2 DSA"),
          ("nfull_b3_top", "B3 multi-horizon BCE"), ("nfull_b4_riskprop", "B4 RiskProp"), ("nfull_b5_preact", "B5 PRE-ACT loss"),
          ("nfull_b6_flara", "B6 latent forecasting"), ("nfull_b7_dsta", "B7 DSTA"),
          ("mx_nfull_loomhaz_roi_crop", "LOOM-HAZ (full) (ours)"), ("mx_nfull_loomhaz_crop", "LOOM-HAZ + TTC-guided crop"),
          ("mx_nfull_loomhaz_roi", "LOOM-HAZ + RoI-pooled features"), ("mx_nfull_b1_crop", "B1 + TTC-guided crop"),
          ("mx_nfull_b3_crop", "B3 + TTC-guided crop"), ("mx_nfull_b4_crop", "B4 + TTC-guided crop"),
          ("mx_nfull_b2_roi_crop", "B2 + RoI + TTC-guided crop")]
write("nexar_frozen", [x for x in (nrow(g, l) for g, l in FROZEN) if x])

PART = [("ft_nexar_full_loomhaz", "LOOM-HAZ (ours)"), ("ft_nexar_full_loomhaz_vo", "LOOM-HAZ, no agent features"),
        ("ft_nexar_full_b4_riskprop", "B4 RiskProp"), ("ft_nexar_full_b3_topfix", "B3 multi-horizon BCE"),
        ("ft_nexar_full_b1_probe", "B1 attentive probe + BCE"), ("ft_nexar_full_loomhaz_notd", "LOOM-HAZ, no TD loss"),
        ("ft_nexar_full_loomhaz_pooled", "LOOM-HAZ, no agent-level hazards")]
write("nexar_partial_ft", [x for x in (nrow(g, l) for g, l in PART) if x])

E2E = [("ft_nexar_full_badas", "BCE (BADAS-Open)"), ("ft_nexar_full_bhaz", "Censored NLL (ours)"),
       ("ft_nexar_full_top", "Multi-horizon BCE"), ("ft_nexar_full_tre", "Censored NLL + speed consistency")]
write("nexar_e2e", [x for x in (nrow(g, l) for g, l in E2E) if x])

SPEED = [("ft_nexar_full_badas", "none (baseline)"), ("ft_nexar_full_badas_notr", "speed augmentation, labels unchanged"),
         ("ft_nexar_full_badas_spd", "speed augmentation, labels rescaled (1 to 2)"),
         ("ft_nexar_full_badas_spd12", "speed augmentation, labels rescaled (1 to 1.5)")]
rows = []
for g, lab in SPEED:
    r, t = NX.get(g), NX.get(g + "_tta")
    if r is None:
        continue
    tt = pm(t["mAP_all"]["mean"], t["mAP_all"]["sd"], t["n"]) if t else "--"
    rows.append(f"{lab} & {pm(r['mAP_all']['mean'], r['mAP_all']['sd'], r['n'])} & {tt} & {r['n']} \\\\")
# speed augmentation: figure (paper_figures.py)

# paired clip bootstrap (Nexar): seed-mean official mAP difference, stratified by offset group
RNG = np.random.default_rng(0)


def boot_diff(runs_a, runs_b, B=2000):
    A = [sub(r).reindex(sol.id).fillna(0).values for r in runs_a]
    Bs = [sub(r).reindex(sol.id).fillna(0).values for r in runs_b]
    y, g = sol.target.values, sol.group.values
    idx_g = [np.where(g == k)[0] for k in sorted(np.unique(g))]

    def m(scores, ii):
        return np.mean([average_precision_score(y[i], scores[i]) for i in ii])

    obs = np.mean([m(a, idx_g) for a in A]) - np.mean([m(b, idx_g) for b in Bs])
    diffs = []
    for _ in range(B):
        ii = [RNG.choice(i, len(i), replace=True) for i in idx_g]
        diffs.append(np.mean([m(a, ii) for a in A]) - np.mean([m(b, ii) for b in Bs]))
    diffs = np.array(diffs)
    return {"diff": float(obs), "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
            "p_le0": float(np.mean(diffs <= 0)), "B": B, "n_a": len(A), "n_b": len(Bs)}


PAIRS = {
    "partial_loomhaz_vs_b1": ("ft_nexar_full_loomhaz", "ft_nexar_full_b1_probe"),
    "partial_loomhaz_vs_b4": ("ft_nexar_full_loomhaz", "ft_nexar_full_b4_riskprop"),
    "partial_vo_vs_b1": ("ft_nexar_full_loomhaz_vo", "ft_nexar_full_b1_probe"),
    "e2e_bhaz_vs_badas": ("ft_nexar_full_bhaz", "ft_nexar_full_badas"),
    "e2e_top_vs_badas": ("ft_nexar_full_top", "ft_nexar_full_badas"),
    "e2e_badas_vs_frozen_b4": ("ft_nexar_full_badas", "nfull_b4_riskprop"),
    "speed_tta_vs_badas_tta": ("ft_nexar_full_badas_spd_tta", "ft_nexar_full_badas_tta"),
    "notr_tta_vs_spd_tta": ("ft_nexar_full_badas_notr_tta", "ft_nexar_full_badas_spd_tta"),
    "notr_vs_badas": ("ft_nexar_full_badas_notr", "ft_nexar_full_badas"),
    "notr_tta_vs_badas_tta": ("ft_nexar_full_badas_notr_tta", "ft_nexar_full_badas_tta"),
}
N["nexar_bootstrap"] = {}
for k, (ga, gb) in PAIRS.items():
    if NX.get(ga) and NX.get(gb):
        N["nexar_bootstrap"][k] = boot_diff(NX[ga]["runs"], NX[gb]["runs"])

# temporal aggregation of the last decisions (end-to-end BCE runs): does pooling recent scores beat the last one?
def agg_scores(run_dir, how, n):
    z = np.load(run_dir / "preds.npz")
    sc_ = z["curves"][:, int(round(1.5 / 0.2)) - 1]
    t, clip, ids = z["t"], z["clip"], z["clip_ids"]
    out = {}
    for c in np.unique(clip):
        mk = np.where(clip == c)[0]
        last = mk[np.argsort(t[mk])][-n:]
        v = sc_[last]
        out[str(ids[c])] = float(v[-1] if how == "last" else (v.mean() if how == "mean" else v.max()))
    return pd.Series(out)


AGG = {}
for rd in sorted(glob.glob(str(ROOT / "results/kaggle/tre-a*/out/runs/ft_nexar_full_badas_s*"))):
    rd = Path(rd)
    r = {"last": official(agg_scores(rd, "last", 1))}
    for how in ("mean", "max"):
        for n in (2, 3):
            r[f"{how}{n}"] = official(agg_scores(rd, how, n))
    AGG[rd.name] = r
N["temporal_aggregation"] = AGG
N["temporal_aggregation_mean_delta"] = {k: float(np.mean([v[k] - v["last"] for v in AGG.values()]))
                                         for k in ("mean2", "mean3", "max2", "max3")} if AGG else {}


# ------------------------------------------------------------------ calibration with and without Platt scaling
# Validation predictions were not stored, so Platt scaling is cross-fitted on the test predictions: the test videos
# are split in half (stratified by label), the logistic map is fitted on one half and evaluated on the other, both
# directions, repeated over 20 random splits. ECE uses 15 equal-width bins and no censoring weights.
from sklearn.linear_model import LogisticRegression


def ece15(p, y, bins=15):
    p, y = np.asarray(p, float), np.asarray(y, float)
    k = np.clip((p * bins).astype(int), 0, bins - 1)
    return float(sum(abs(y[k == b].mean() - p[k == b].mean()) * (k == b).sum() for b in range(bins) if (k == b).any()) / len(p))


def platt_crossfit(p, y, groups, reps=20, seed=0):
    """Mean ECE after Platt scaling cross-fitted over halves of the evaluation units (groups = video ids)."""
    rng_ = np.random.default_rng(seed)
    x = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))[:, None]
    ug = np.unique(groups)
    lab_g = np.array([y[groups == g].max() for g in ug])
    out = []
    for _ in range(reps):
        half = np.zeros(len(ug), bool)
        for l in (0, 1):
            idx = np.where(lab_g == l)[0]
            half[rng_.choice(idx, len(idx) // 2, replace=False)] = True
        q = np.empty(len(p))
        for side in (True, False):
            tr_ = np.isin(groups, ug[half == side])
            lr = LogisticRegression(C=1e6).fit(x[tr_], y[tr_])
            q[~tr_] = lr.predict_proba(x[~tr_])[:, 1]
        out.append(ece15(q, y))
    return float(np.mean(out))


CAL = {}
# Nexar test, one score per video (label: event within the 0.5 to 1.5 s of the time-to-event groups)
ysol = sol.set_index("id")["target"]
for g in ("ft_nexar_full_badas", "ft_nexar_full_bhaz", "ft_nexar_full_top"):
    if not NX.get(g):
        continue
    raw, pl = [], []
    for r in NX[g]["runs"]:
        sc_ = sub(r).reindex(ysol.index).fillna(0).values
        yy = ysol.values.astype(float)
        raw.append(ece15(sc_, yy))
        pl.append(platt_crossfit(sc_, yy, np.arange(len(yy))))
    CAL[f"nexar_{g}"] = {"raw": float(np.mean(raw)), "platt": float(np.mean(pl)), "n": len(raw)}

# DAD test, every time step at a horizon of 1 s (frozen backbone, TTC-guided crop for all three heads)
T_EV, T_END = 4.5, 5.0


def dad_runs(prefix):
    out = []
    for s_ in range(5):
        for d in ("heads-dad-x", "heads-dad-x2"):
            f = ROOT / f"results/kaggle/{d}/out/runs/{prefix}_s{s_}/preds.npz"
            if f.exists():
                out.append(np.load(f))
                break
    return out


def dad_cal(z, use_curve):
    ids = z["clip_ids"]
    pos = np.array(["pos" in str(i) for i in ids])[z["clip"]]
    t = z["t"].astype(float)
    u = T_EV - t
    y = pos & (u <= 1.0 + 1e-6)
    known = y | np.where(pos, u > 1.0 + 1e-6, (T_END - t) >= 1.0 - 1e-6)
    p = (z["curves"][:, 4] if use_curve else z["s1.0"]).astype(float)
    return p[known], y[known].astype(float), z["clip"][known]


for prefix, curve, key in (("mx_dad_b1_crop", False, "dad_b1_crop"), ("mx_dad_loomhaz_roi_crop", True, "dad_loomhaz_full"),
                           ("mx_dad_b3_crop", True, "dad_b3_crop")):
    raw, pl = [], []
    for z in dad_runs(prefix):
        p_, y_, g_ = dad_cal(z, curve)
        raw.append(ece15(p_, y_))
        pl.append(platt_crossfit(p_, y_, g_))
    if raw:
        CAL[key] = {"raw": float(np.mean(raw)), "platt": float(np.mean(pl)), "n": len(raw)}


def labels_at(z, h):
    ids = z["clip_ids"]
    pos = np.array(["pos" in str(i) for i in ids])[z["clip"]]
    t = z["t"].astype(float)
    u = T_EV - t
    y = pos & (u <= h + 1e-6)
    known = y | np.where(pos, u > h + 1e-6, (T_END - t) >= h - 1e-6)
    return y.astype(float), known


def platt_curve_violations(z, use_curve, seed=0):
    """Fit one Platt map per horizon (cross-fitted over halves of the test videos) and return the share of
    time steps whose calibrated probabilities decrease for at least one increase of the horizon."""
    rng_ = np.random.default_rng(seed)
    ids = z["clip_ids"]
    lab_c = np.array(["pos" in str(i) for i in ids])
    half = np.zeros(len(ids), bool)
    for l in (False, True):
        idx = np.where(lab_c == l)[0]
        half[rng_.choice(idx, len(idx) // 2, replace=False)] = True
    in_half = half[z["clip"]]
    Q = np.zeros((len(z["t"]), 15))
    for k in range(15):
        h = 0.2 * (k + 1)
        p = (z["curves"][:, k] if use_curve else z["s1.0"]).astype(float)
        x = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))[:, None]
        y, known = labels_at(z, h)
        for side in (True, False):
            tr_ = (in_half == side) & known
            if len(np.unique(y[tr_])) < 2:
                Q[in_half != side, k] = y[tr_].mean()
                continue
            lr = LogisticRegression(C=1e6).fit(x[tr_], y[tr_])
            Q[in_half != side, k] = lr.predict_proba(x[in_half != side])[:, 1]
    return float(np.mean(np.any(np.diff(Q, axis=1) < -1e-6, axis=1)))


for prefix, curve, key in (("mx_dad_b1_crop", False, "dad_b1_crop"), ("mx_dad_b3_crop", True, "dad_b3_crop"),
                           ("mx_dad_loomhaz_roi_crop", True, "dad_loomhaz_full")):
    zs = dad_runs(prefix)
    if not zs or key not in CAL:
        continue
    raw_v = [float(np.mean(np.any(np.diff(z["curves"], axis=1) < -1e-6, axis=1))) if curve else 0.0 for z in zs]
    CAL[key]["viol_raw"] = float(np.mean(raw_v))
    CAL[key]["viol_platt"] = float(np.mean([platt_curve_violations(z, curve) for z in zs]))

N["calibration_platt"] = CAL
rows = []
for key, ds, lab in (("nexar_ft_nexar_full_badas", "Nexar", "Attentive probe + BCE"),
                     ("nexar_ft_nexar_full_bhaz", "Nexar", "Attentive probe + censored NLL"),
                     ("nexar_ft_nexar_full_top", "Nexar", "Attentive probe + multi-horizon BCE"),
                     ("dad_b1_crop", "DAD", "B1 attentive probe + BCE"),
                     ("dad_b3_crop", "DAD", "B3 multi-horizon BCE"),
                     ("dad_loomhaz_full", "DAD", "LOOM-HAZ (full)")):
    if key in CAL:
        c = CAL[key]
        vr = f"{c['viol_raw']:.3f}" if "viol_raw" in c else "--"
        vp = f"{c['viol_platt']:.3f}" if "viol_platt" in c else "--"
        rows.append(f"{ds} & {lab} & {c['raw']:.3f} & {c['platt']:.3f} & {vr} & {vp} & {c['n']} \\\\")
write("calibration_platt", rows)

# ------------------------------------------------------------------ end-to-end DAD
dad_e2e = {}
for p in sorted(glob.glob(str(ROOT / "results/kaggle/tre-a*/out/runs/ft_dad_*/metrics.json"))):
    m = json.load(open(p))
    g = re.sub(r"_s\d+$", "", m["run"])
    t, tt = m["test_at_h_star"], m.get("test_tta_at_h_star", {})
    dad_e2e.setdefault(g, []).append({"seed": m["args"]["seed"], "AP": t["ustring_AP"], "mTTA": t["ustring_mTTA"],
                                      "video_AP": t.get("video_AP"), "AP_tta": tt.get("ustring_AP"),
                                      "mTTA_tta": tt.get("ustring_mTTA")})
N["dad_e2e"] = {g: {"runs": v, **{k: {"mean": float(np.mean([x[k] for x in v])),
                                      "sd": float(np.std([x[k] for x in v], ddof=1)) if len(v) > 1 else None}
                                  for k in ("AP", "mTTA", "AP_tta")}} for g, v in dad_e2e.items()}

# ------------------------------------------------------------------ adaptation comparison (DAD <-> CCD, frozen)
uda = {}
for line in (ROOT / "results/kaggle/uda-cmp/kernel.log").read_text().splitlines():
    line = line.strip().lstrip("[,").rstrip("]")
    if "RESULT udacmp_" not in line:
        continue
    try:
        data = json.loads(line)["data"]
    except (json.JSONDecodeError, KeyError):
        continue
    mm = re.search(r"RESULT udacmp_(c2d|d2c)_(b1|b4)_(none|ent|coral|dann|tc)_s(\d) (\{.*\})", data)
    if mm:
        uda.setdefault(f"{mm.group(1)}_{mm.group(2)}_{mm.group(3)}", {})[int(mm.group(4))] = json.loads(mm.group(5))["ustring_AP"]
N["uda_cmp"] = {k: {"mean": float(np.mean(list(v.values()))), "sd": float(np.std(list(v.values()), ddof=1)), "n": len(v)}
                for k, v in sorted(uda.items())}

# ------------------------------------------------------------------ efficiency
b = json.load(open(ROOT / "results/kaggle/bench/out/bench_latency.json"))
N["latency"] = b
rows = [
    f"YOLO11s detection (per frame) & -- & -- & {b['per_frame_ms']['yolo']['mean']:.1f} \\\\",
    f"ByteTrack (per frame) & -- & -- & {b['per_frame_ms']['track']['mean']:.1f} \\\\",
    f"Lucas--Kanade ego flow (per frame) & -- & -- & {b['per_frame_ms']['flow']['mean']:.1f} \\\\",
    f"Looming features (per decision, CPU) & -- & -- & {b['looming_features_ms_per_decision']:.1f} \\\\",
    f"V-JEPA2-L window (per decision) & {b['facebook/vjepa2-vitl-fpc64-256']['params_M']:.0f} & "
    f"{b['facebook/vjepa2-vitl-fpc64-256']['gflops_window']:.0f} & {b['facebook/vjepa2-vitl-fpc64-256']['window']['ms_mean']:.0f} \\\\",
    f"VideoMAE-B window (per decision) & {b['MCG-NJU/videomae-base-finetuned-kinetics']['params_M']:.0f} & "
    f"{b['MCG-NJU/videomae-base-finetuned-kinetics']['gflops_window']:.0f} & {b['MCG-NJU/videomae-base-finetuned-kinetics']['window']['ms_mean']:.0f} \\\\",
    f"LOOM-HAZ head (per decision) & {b['head_loomhaz']['params_M']:.1f} & {b['head_loomhaz']['gflops']:.2f} & "
    f"{b['head_loomhaz']['latency']['ms_mean']:.1f} \\\\",
    f"Video-only probe head (per decision) & {b['head_video_only_probe']['params_M']:.1f} & {b['head_video_only_probe']['gflops']:.2f} & "
    f"{b['head_video_only_probe']['latency']['ms_mean']:.1f} \\\\",
]
# latency: figure (paper_figures.py); parameters and GFLOPs are quoted in the text


# ------------------------------------------------------------------ prose that depends on the number of runs
# Written to paper/tables/macros.tex and used in the manuscript, so that new runs update the text automatically.
def r3(x):
    return f"$-${abs(x):.3f}" if x < -0.0005 else f"{abs(x) if abs(x) < 0.0005 else x:.3f}"


def runs_phrase(n):
    return "in a single run" if n == 1 else f"over {n} seeds"


def ci_txt(c):
    return f"{r3(c['ci95'][0])} to {r3(c['ci95'][1])}"


def sig(c):
    return c["ci95"][0] > 0 or c["ci95"][1] < 0


M = {}
BOOT = N["nexar_bootstrap"]
b, t, a = NX.get("ft_nexar_full_bhaz"), NX.get("ft_nexar_full_top"), NX.get("ft_nexar_full_badas")
cb, ct = BOOT.get("e2e_bhaz_vs_badas"), BOOT.get("e2e_top_vs_badas")
if b and t and a and cb and ct:
    sb, st_ = sig(cb), sig(ct)
    if not sb and not st_:
        verdict = "neither difference with respect to BCE is statistically significant"
    elif sb and st_:
        verdict = "both differences with respect to BCE are statistically significant"
    else:
        which = "censored NLL" if sb else "multi-horizon BCE loss"
        verdict = f"only the difference of the {which} with respect to BCE is statistically significant"
    M["SentFullFT"] = (f"Training the attentive probe with the censored NLL yields {r3(b['mAP_all']['mean'])} {runs_phrase(b['n'])}, "
                       f"and training it with the multi-horizon BCE loss of B3 yields {r3(t['mAP_all']['mean'])} {runs_phrase(t['n'])}; "
                       f"{verdict} (CIs {ci_txt(cb)} and {ci_txt(ct)}).")
    g2b, g2a = b["AP_group2"]["mean"], a["AP_group2"]["mean"]
    if g2b > g2a + 0.005:
        rel = ("which is consistent with the hypothesis that a model trained on the complete distribution of the time to event "
               "degrades more gradually at the boundary of its horizon")
    elif g2b < g2a - 0.005:
        rel = "so the censored NLL does not degrade more gradually at the boundary of the horizon in this configuration"
    else:
        rel = "a comparable value"
    tail = ("Because only one run with the censored NLL is available, this observation is not conclusive." if b["n"] == 1
            else f"These values are averages over {b['n']} and {a['n']} seeds, respectively.")
    M["SentGroupTwo"] = f"With full fine-tuning, the censored NLL achieves {r3(g2b)} in this group, compared with {r3(g2a)} for BCE, {rel}. {tail}"
    sd_a = a["mAP_all"]["sd"] or 0.0
    if b["n"] < a["n"]:
        M["SentLimitSeeds"] = (f"First, the attentive probe trained with the censored NLL under full fine-tuning has fewer seeds ({b['n']}) "
                               f"than the BCE baseline ({a['n']}), and the standard deviation across seeds on Nexar (approximately {sd_a:.3f}) "
                               "is as large as most differences between heads; a conclusive ranking of heads under full fine-tuning requires additional runs.")
    else:
        M["SentLimitSeeds"] = (f"First, the standard deviation across seeds on Nexar under full fine-tuning (approximately {sd_a:.3f}) is as large "
                               "as most differences between heads, so the ranking of heads in this configuration rests on a small number of seeds.")
# time-to-event groups: range of AP at 0.5 s and 1.5 s over the series of the group figure
gser = [NX[g] for g in ("ft_nexar_full_badas", "ft_nexar_full_bhaz", "ft_nexar_full_loomhaz", "mx_nfull_loomhaz_roi_crop") if NX.get(g)]
if gser:
    g0 = [x["AP_group0"]["mean"] for x in gser]
    g2 = [x["AP_group2"]["mean"] for x in gser]
    M["GroupZeroRange"] = (f"{min(g0):.2f}" if f"{min(g0):.2f}" == f"{max(g0):.2f}" else f"{min(g0):.2f} to {max(g0):.2f}")
    M["GroupTwoRange"] = (f"approximately {min(g2):.2f}" if f"{min(g2):.2f}" == f"{max(g2):.2f}" else f"between {min(g2):.2f} and {max(g2):.2f}")
# Platt scaling on Nexar (full fine-tuning)
nx_c = [CAL[k] for k in ("nexar_ft_nexar_full_badas", "nexar_ft_nexar_full_bhaz", "nexar_ft_nexar_full_top") if k in CAL]
if nx_c:
    M["PlattNexarRaw"] = f"{min(c['raw'] for c in nx_c):.3f} to {max(c['raw'] for c in nx_c):.3f}"
    M["PlattNexarPlatt"] = f"{min(c['platt'] for c in nx_c):.3f} to {max(c['platt'] for c in nx_c):.3f}"
# playback-speed augmentation (Discussion)
sp = {g: NX.get(g) for g in ("ft_nexar_full_badas", "ft_nexar_full_badas_notr", "ft_nexar_full_badas_spd", "ft_nexar_full_badas_spd12",
                             "ft_nexar_full_badas_notr_tta", "ft_nexar_full_badas_spd_tta", "ft_nexar_full_badas_spd12_tta")}
if all(sp.values()):
    c1, c2 = BOOT.get("notr_tta_vs_spd_tta"), BOOT.get("speed_tta_vs_badas_tta")
    tta = [sp[g]["mAP_all"]["mean"] for g in ("ft_nexar_full_badas_notr_tta", "ft_nexar_full_badas_spd_tta", "ft_nexar_full_badas_spd12_tta")]
    c0 = BOOT.get("notr_vs_badas")
    c3 = BOOT.get("notr_tta_vs_badas_tta")
    m_notr, m_base = sp["ft_nexar_full_badas_notr"]["mAP_all"]["mean"], sp["ft_nexar_full_badas"]["mAP_all"]["mean"]
    m_spd, m_spd12 = sp["ft_nexar_full_badas_spd"]["mAP_all"]["mean"], sp["ft_nexar_full_badas_spd12"]["mAP_all"]["mean"]
    m_base_tta = NX["ft_nexar_full_badas_tta"]["mAP_all"]["mean"]
    m_notr_tta = sp["ft_nexar_full_badas_notr_tta"]["mAP_all"]["mean"]
    rescaled = (f"{r3(m_spd)} for both speed ranges" if r3(m_spd) == r3(m_spd12) else f"{r3(m_spd)} and {r3(m_spd12)}")
    if c0 and sig(c0):
        s1 = (f"At a single playback speed, augmentation with the original labels {'improves' if c0['diff'] > 0 else 'reduces'} the result "
              f"({r3(m_notr)}, compared with {r3(m_base)}; difference of {r3(c0['diff'])}, CI {ci_txt(c0)}), ")
    else:
        s1 = (f"At a single playback speed, augmentation with the original labels changes the result only slightly and not significantly "
              f"({r3(m_notr)}, compared with {r3(m_base)}), ")
    s1 += f"whereas time-rescaled labels reduce it ({rescaled}). "
    s2 = (f"Averaging the predictions over the playback speeds 1, 1.5 and 2 at test time yields {min(tta):.3f} to {max(tta):.3f} for the augmented models, "
          f"compared with {r3(m_base_tta)} for the baseline with the same averaging. With test-time averaging, the model trained with the original labels "
          f"exceeds the baseline by {r3(c3['diff'])} (CI {ci_txt(c3)}), which {'is' if sig(c3) else 'is not'} statistically significant, "
          f"whereas the model trained with time-rescaled labels (speeds 1 to 2) exceeds it by {r3(c2['diff'])} (CI {ci_txt(c2)}), which "
          f"{'is' if sig(c2) else 'is not'}. ")
    s2 += ("Time-rescaled labels therefore provide no benefit over the original labels."
           if not (sig(c1) and c1["diff"] < 0) else "Time-rescaled labels outperform the original labels in this configuration.")
    M["SpeedTTAOrig"] = r3(m_notr_tta)
    M["SpeedTTASig"] = "1" if sig(c3) else "0"
    M["SentSpeed"] = s1 + s2
N["prose_macros"] = M
with open(TAB / "macros.tex", "w") as fh:
    fh.write("%% Generated by src/paper_numbers.py: sentences whose content depends on the number of runs.\n")
    for k, v in M.items():
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

PAPER.mkdir(exist_ok=True)
(PAPER / "numbers.json").write_text(json.dumps(N, indent=1, default=float))
print("tables:", sorted(p.name for p in TAB.glob("*.tex")))
print("nexar groups:", len(NX), "| bootstrap:", {k: (round(v["diff"], 4), [round(x, 4) for x in v["ci95"]]) for k, v in N["nexar_bootstrap"].items()})
print("dad paired:", {k: (v["n"], round(v["mean_diff"], 4), v["wins"], None if v["p_ttest"] is None else round(v["p_ttest"], 4)) for k, v in N["dad_paired"].items()})
print("aggregation:", N["temporal_aggregation_mean_delta"])
print("platt:", N["calibration_platt"])
print("dad e2e:", {g: (round(v["AP"]["mean"], 4), round(v["mTTA"]["mean"], 2)) for g, v in N["dad_e2e"].items()})
