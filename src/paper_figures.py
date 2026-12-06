"""Result figures for the manuscript (vector PDF, IEEE Access column width), from stored outputs.

usage: python src/paper_figures.py        (run src/paper_numbers.py first; it writes paper/numbers.json)
Writes paper/figures/fig_nexar_runs.pdf, fig_groups.pdf, fig_reliability.pdf, fig_curves.pdf, fig_latency.pdf.
Colors: the first three slots of the dataviz reference palette (all-pairs validated), plus gray; every series also
has its own marker or line style so the figures read in grayscale.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
N = json.loads((ROOT / "paper" / "numbers.json").read_text())
BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#8c8c8c", "#191919", "#666666"
COL_W = 3.45                                              # IEEE two-column width (in)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 8,
    "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.5, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)
    print("wrote", FIG / name)


# ------------------------------------------------------------------ Fig: Nexar per-run dot plot
NX = N["nexar"]
CFG = [  # (group, label, family)
    ("nfull_b1_probe", "B1", "bce"), ("nfull_b4_riskprop", "B4", "rp"), ("mx_nfull_loomhaz_roi_crop", "Ours", "surv"),
    ("ft_nexar_full_b1_probe", "B1", "bce"), ("ft_nexar_full_b4_riskprop", "B4", "rp"), ("ft_nexar_full_loomhaz", "Ours", "surv"),
    ("ft_nexar_full_badas", "B1", "bce"), ("ft_nexar_full_top", "B3", "rp"), ("ft_nexar_full_bhaz", "Ours", "surv"),
]
FAM = {"bce": (BLUE, "o", "BCE"), "rp": (ORANGE, "s", "RiskProp / multi-horizon BCE"), "surv": (AQUA, "D", "Survival formulation (ours)")}
fig, ax = plt.subplots(figsize=(COL_W, 2.45))
xs = [0, 1, 2, 3.6, 4.6, 5.6, 7.2, 8.2, 9.2]
rng = np.random.default_rng(1)
for x, (g, lab, fam) in zip(xs, CFG):
    r = NX.get(g)
    if not r:
        continue
    v = np.array(r["mAP_all"]["values"])
    c, mk, _ = FAM[fam]
    ax.scatter(x + rng.uniform(-0.12, 0.12, len(v)), v, s=14, marker=mk, color=c, edgecolor="white", linewidth=0.5, zorder=3)
    ax.hlines(v.mean(), x - 0.3, x + 0.3, color=INK, linewidth=1.0, zorder=4)
ax.set_xticks(xs)
ax.set_xticklabels([c[1] for c in CFG])
ax.set_ylabel("Official Nexar mean AP")
ax.set_ylim(0.855, 0.94)
ax.grid(axis="y")
for x0, x1, name in ((0, 2, "Frozen backbone"), (3.6, 5.6, "Partial fine-tuning"), (7.2, 9.2, "Full fine-tuning")):
    ax.text((x0 + x1) / 2, 0.857, name, ha="center", va="bottom", fontsize=7, color=INK2)
for xb in (2.8, 6.4):
    ax.axvline(xb, color="#d0d0d0", linewidth=0.6)
handles = [plt.Line2D([], [], marker=m, color=c, linestyle="", markersize=4, label=l) for c, m, l in FAM.values()]
handles.append(plt.Line2D([], [], color=INK, linewidth=1.0, label="Mean over seeds"))
ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False, ncol=2, handletextpad=0.3, columnspacing=1.2)
save(fig, "fig_nexar_runs.pdf")

# ------------------------------------------------------------------ Fig: AP per offset group
SER = [("ft_nexar_full_badas", "Full fine-tuning, BCE", BLUE, "o", "-"),
       ("ft_nexar_full_bhaz", "Full fine-tuning, censored NLL", AQUA, "D", "-"),
       ("ft_nexar_full_loomhaz", "Partial fine-tuning, LOOM-HAZ", AQUA, "D", "--"),
       ("mx_nfull_loomhaz_roi_crop", "Frozen backbone, LOOM-HAZ (full)", GRAY, "^", ":")]
fig, ax = plt.subplots(figsize=(COL_W, 2.0))
for g, lab, c, mk, ls in SER:
    r = NX.get(g)
    if not r:
        continue
    y = [r[f"AP_group{k}"]["mean"] for k in range(3)]
    n = r["n"]
    ax.plot([0.5, 1.0, 1.5], y, color=c, marker=mk, linestyle=ls, linewidth=1.5, markersize=4,
            label=f"{lab} ({n} seed{'s' if n > 1 else ''})")
ax.set_xticks([0.5, 1.0, 1.5])
ax.set_xlabel("Time to event at the last observed frame (s)")
ax.set_ylabel("AP")
ax.grid(axis="y")
ax.legend(frameon=False, loc="lower left")
save(fig, "fig_groups.pdf")

# ------------------------------------------------------------------ DAD predictions (frozen heads, same seeds)
RUNS = ROOT / "results/kaggle/heads-dad-x2/out/runs"
T_EVENT, T_END = 4.5, 5.0


def load_dad(prefix, seeds=(3, 4)):
    out = []
    for s in seeds:
        z = np.load(RUNS / f"{prefix}_s{s}" / "preds.npz")
        ids = z["clip_ids"]
        pos = np.array(["pos" in str(i) for i in ids])
        out.append({"t": z["t"].astype(float), "clip": z["clip"], "curves": z["curves"], "pos": pos, "ids": ids})
    return out


def status(d, h):
    """Known event status within h seconds of each decision (DAD: event at 4.5 s, clips end at 5 s)."""
    p = d["pos"][d["clip"]]
    u = T_EVENT - d["t"]
    y = p & (u <= h + 1e-6)
    known = y | np.where(p, u > h + 1e-6, (T_END - d["t"]) >= h - 1e-6)
    return known, y


ours, top = load_dad("mx_dad_loomhaz_roi_crop"), load_dad("mx_dad_b3_crop")

# ------------------------------------------------------------------ Fig: reliability at h = 1 s
fig, ax = plt.subplots(figsize=(COL_W * 0.62, COL_W * 0.62))
bins = np.linspace(0, 1, 11)
for runs_, lab, c, mk in ((ours, "LOOM-HAZ (full)", AQUA, "D"), (top, "B3 multi-horizon BCE", ORANGE, "s")):
    P, Y = [], []
    for d in runs_:
        kn, y = status(d, 1.0)
        P.append(d["curves"][kn, 4])
        Y.append(y[kn])
    P, Y = np.concatenate(P), np.concatenate(Y)
    k = np.clip(np.digitize(P, bins) - 1, 0, 9)
    xm = [P[k == b].mean() for b in range(10) if (k == b).sum() >= 20]
    ym = [Y[k == b].mean() for b in range(10) if (k == b).sum() >= 20]
    ax.plot(xm, ym, color=c, marker=mk, markersize=4, linewidth=1.5, label=lab)
ax.plot([0, 1], [0, 1], color=GRAY, linestyle=":", linewidth=1.0, label="perfect calibration")
ax.set_xlabel("Predicted $F(t, 1\\,\\mathrm{s})$")
ax.set_ylabel("Observed collision frequency")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_aspect("equal")
ax.grid()
ax.legend(frameon=False, loc="upper left")
save(fig, "fig_reliability.pdf")

# ------------------------------------------------------------------ Fig: risk curves of one positive clip
d0, t0 = ours[0], top[0]
ci = list(map(str, d0["ids"])).index("test_pos_000588")      # example clip discussed in the text
fig, axs = plt.subplots(1, 2, figsize=(COL_W, 1.75), sharey=True)
for ax, d, name in ((axs[0], d0, "LOOM-HAZ (full)"), (axs[1], t0, "B3 multi-horizon BCE")):
    mk = d["clip"] == ci
    t = d["t"][mk]
    for h, ls, c in ((1.0, ":", GRAY), (2.0, "--", BLUE), (3.0, "-", INK)):
        ax.plot(t, d["curves"][mk][:, int(round(h / 0.2)) - 1], linestyle=ls, color=c, linewidth=1.3, label=f"$h$ = {h:.0f} s")
    ax.axvline(T_EVENT, color=ORANGE, linewidth=1.0)
    for h, ls, c in ((1.0, ":", GRAY), (2.0, "--", BLUE), (3.0, "-", INK)):   # time at which "event within h" becomes true
        ax.plot([T_EVENT - h], [-0.035], marker="^", color=c, markersize=4, clip_on=False, zorder=5)
    ax.set_title(name)
    ax.set_xlabel("Time step $t$ (s)")
    ax.set_xlim(0, 5)
    ax.set_ylim(0, 1.02)
    ax.grid(axis="y")
axs[0].set_ylabel("$F(t, h)$")
axs[0].legend(frameon=False, loc="lower center", bbox_to_anchor=(1.05, 1.12), ncol=4, handlelength=1.6)
axs[0].text(T_EVENT - 0.08, 0.5, "accident", rotation=90, ha="right", va="center", fontsize=6.5, color=INK2)
save(fig, "fig_curves.pdf")
N_FIG = {"curves_clip": str(d0["ids"][ci])}

# ------------------------------------------------------------------ Fig: latency per decision (5 Hz budget)
b = N["latency"]
pf = b["per_frame_ms"]
det = 2 * (pf["yolo"]["mean"] + pf["track"]["mean"] + pf["flow"]["mean"])
loom = b["looming_features_ms_per_decision"]
head = b["head_loomhaz"]["latency"]["ms_mean"]
rows = [("V-JEPA2-L", b["facebook/vjepa2-vitl-fpc64-256"]["window"]["ms_mean"]),
        ("VideoMAE-B", b["MCG-NJU/videomae-base-finetuned-kinetics"]["window"]["ms_mean"])]
fig, ax = plt.subplots(figsize=(COL_W, 1.25))
segs = [("Detection, tracking and optical flow (2 frames)", GRAY), ("TTC features", ORANGE), ("Video backbone", BLUE), ("LOOM-HAZ head", AQUA)]
for yi, (name, bb) in enumerate(rows):
    left = 0
    for (lab, c), w in zip(segs, (det, loom, bb, head)):
        ax.barh(yi, w, left=left, color=c, edgecolor="white", linewidth=1.0, height=0.55, label=lab if yi == 0 else None)
        left += w
    ax.text(left + 3, yi, f"{left:.0f} ms", va="center", fontsize=7, color=INK)
ax.axvline(200, color=INK, linestyle="--", linewidth=1.0)
ax.text(204, 1.45, "200 ms budget", fontsize=6.5, color=INK2, va="center")
ax.set_yticks([0, 1])
ax.set_yticklabels([r[0] for r in rows])
ax.set_ylim(-0.5, 1.7)
ax.invert_yaxis()
ax.set_xlabel("Latency per prediction on one T4 GPU (ms)")
ax.set_xlim(0, 250)
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, fontsize=6.5, handlelength=1.0, columnspacing=0.8)
save(fig, "fig_latency.pdf")
(ROOT / "paper" / "figures" / "figures_meta.json").write_text(json.dumps(N_FIG, indent=1))


# ------------------------------------------------------------------ Fig: robustness to degraded tracks (frozen, DAD)
fig, ax = plt.subplots(figsize=(COL_W, 1.9))
conds = [("", "No\nperturbation"), ("rob_drop30_", "30% of tracks\nremoved"), ("rob_drop50_", "50% of tracks\nremoved"), ("rob_jit5_", "5% box\nperturbation")]
for h, lab, c, mk, ls in (("loomhaz", "LOOM-HAZ", AQUA, "D", "-"), ("b2_dsa", "B2 DSA", BLUE, "o", "--"),
                          ("b7_dsta", "B7 DSTA (bounding boxes only)", ORANGE, "s", ":")):
    y = [N[f"dad_{p}{h}"]["ustring_AP"]["mean"] for p, _ in conds]
    ax.plot(range(len(conds)), y, color=c, marker=mk, linestyle=ls, linewidth=1.5, markersize=4, label=lab)
ax.set_xticks(range(len(conds)))
ax.set_xticklabels([c[1] for c in conds])
ax.set_ylabel("AP on DAD")
ax.set_ylim(0.35, 0.85)
ax.set_xlim(-0.3, len(conds) - 0.6)
ax.grid(axis="y")
ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.42))
save(fig, "fig_robustness.pdf")

# ------------------------------------------------------------------ Fig: speed augmentation and multi-speed test averaging
VAR = [("ft_nexar_full_badas", "No speed\naugmentation"), ("ft_nexar_full_badas_notr", "Speeds 1 to 2,\noriginal labels"),
       ("ft_nexar_full_badas_spd", "Speeds 1 to 2,\nrescaled labels"), ("ft_nexar_full_badas_spd12", "Speeds 1 to 1.5,\nrescaled labels")]
fig, ax = plt.subplots(figsize=(COL_W, 2.0))
for xi, (g, lab) in enumerate(VAR):
    for off, key, c, mk, name in ((-0.13, g, GRAY, "o", "Single playback speed"), (0.13, g + "_tta", BLUE, "s", "Average over speeds 1, 1.5 and 2")):
        r = NX.get(key)
        if not r:
            continue
        v = np.array(r["mAP_all"]["values"])
        ax.scatter(np.full(len(v), xi + off), v, s=13, marker=mk, color=c, edgecolor="white", linewidth=0.5, zorder=3,
                   label=name if xi == 0 else None)
        ax.hlines(v.mean(), xi + off - 0.1, xi + off + 0.1, color=INK, linewidth=1.0, zorder=4)
ax.set_xticks(range(len(VAR)))
ax.set_xticklabels([v[1] for v in VAR], fontsize=6.5)
ax.set_ylabel("Official Nexar mean AP")
ax.grid(axis="y")
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
save(fig, "fig_speed.pdf")

# ------------------------------------------------------------------ Fig: cross-dataset transfer with adaptation
U = N["uda_cmp"]
meth = [("none", "None"), ("ent", "EntMin"), ("coral", "CORAL"), ("dann", "DANN"), ("tc", "TC")]
fig, axs = plt.subplots(1, 2, figsize=(COL_W, 1.85), sharey=True)
for ax, (d, title) in zip(axs, (("d2c", "DAD $\\rightarrow$ CCD"), ("c2d", "CCD $\\rightarrow$ DAD"))):
    for off, h, c, lab in ((-0.19, "b1", BLUE, "B1 attentive probe"), (0.19, "b4", ORANGE, "B4 RiskProp")):
        m_ = [U[f"{d}_{h}_{k}"]["mean"] for k, _ in meth]
        sd = [U[f"{d}_{h}_{k}"]["sd"] for k, _ in meth]
        ax.bar(np.arange(len(meth)) + off, m_, width=0.36, color=c, edgecolor="white", linewidth=1.0, label=lab,
               yerr=sd, error_kw={"elinewidth": 0.6, "capsize": 1.5, "ecolor": INK2},
               hatch=None if h == "b1" else "////")
    ax.set_xticks(range(len(meth)))
    ax.set_xticklabels([m[1] for m in meth], fontsize=6.5, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_title(title)
    ax.grid(axis="y")
    ax.set_ylim(0, 0.9)
axs[0].set_ylabel("AP on target dataset")
axs[0].legend(frameon=False, loc="lower center", bbox_to_anchor=(1.05, 1.1), ncol=2)
save(fig, "fig_transfer.pdf")
