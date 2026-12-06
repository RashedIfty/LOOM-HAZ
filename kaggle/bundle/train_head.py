"""Train LOOM-HAZ or a baseline head on cached decision arrays and evaluate it.

Methods differ in the input streams and the loss/head, on one shared fusion encoder so that only the
studied factor changes:
  loomhaz   video + looming agents + ego; agent-decomposed hazard; censored NLL + S-TD     (ours)
  b1_probe  video only; attentive [RISK] probe; BCE at horizon h_b            (2nd place / BADAS style)
  b2_dsa    video + raw-box agents; exponential loss (DSA / UString)
  b3_top    video only; K per-horizon logits; per-horizon BCE (pos. weight 10)                  (TOP)
  b4_riskprop video only; BCE + detached next-decision term + monotonic constraint      (RiskProp)
  b5_preact video only; BCE + time-to-event progress regression + pairwise ranking         (PRE-ACT)
  b6_flara  video only; BCE + forecast of the pooled video embedding 1 s ahead (cosine)       (FLaRA)
  b7_dsta   raw-box agents only (object GRU with attention), exponential loss         (DSTA style)
Flags override any preset for ablations (--inputs, --loss, --agent_feats, --no_decomposed, --td 0, ...).

Protocols (--protocol):
  nexar_cv   train on nexar_train folds != k, evaluate fold k on the virtual test crops (+ TOP metrics)
  nexar_full train on all nexar_train clips, predict nexar_test (scored later with solution.csv)
  dad / ccd  official (DAD) / seeded (CCD) train -> test split; UString AP/mTTA/TTA@R80 + TOP metrics
  cross      train on --train_set (its train split), evaluate on --eval_set (its test split)
Writes out/runs/<run>/metrics.json and out/runs/<run>/preds.npz.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import data as D
import evaluate as E
from common import T0, log
from loomhaz.looming import FEATURES, N_FEAT
from loomhaz.model import LoomHaz
from loomhaz.survival import balanced_weights, incidence_curve, std_consistency, survival_nll

PRESETS = {
    "loomhaz": dict(inputs="video,agents,ego", loss="hazard", agent_feats="looming", agent_drop=0.2),
    "b1_probe": dict(inputs="video", loss="bce"),
    "b2_dsa": dict(inputs="video,agents", loss="exp", agent_feats="raw"),
    "b3_top": dict(inputs="video", loss="multi"),
    "b4_riskprop": dict(inputs="video", loss="riskprop"),
    "b5_preact": dict(inputs="video", loss="preact"),
    "b6_flara": dict(inputs="video", loss="flara"),
    "b7_dsta": dict(inputs="agents", loss="exp", agent_feats="raw"),
}
RAW_FEATS = ["x_c", "y2", "w", "h", "conf", "slope_ok", "interpolated", "truncated",
             "cls_person", "cls_two_wheeler", "cls_car", "cls_large"]
HORIZONS = (1.0, 1.5, 2.0, 2.5)

ap = argparse.ArgumentParser()
ap.add_argument("--method", default="loomhaz", choices=list(PRESETS))
ap.add_argument("--protocol", default="nexar_cv", choices=["nexar_cv", "nexar_full", "dad", "ccd", "cross"])
ap.add_argument("--data", default="/kaggle/input", help="root(s) with preprocess outputs, comma separated")
ap.add_argument("--train_set", default="")
ap.add_argument("--eval_set", default="")
ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--n_folds", type=int, default=5)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--inputs", default=None)
ap.add_argument("--loss", default=None)
ap.add_argument("--agent_feats", default=None, help="looming | raw | looming-minus:<feat,feat>")
ap.add_argument("--no_decomposed", action="store_true")
ap.add_argument("--td", type=float, default=0.5, help="S-TD weight (hazard loss)")
ap.add_argument("--td_js", default="1,2,5")
ap.add_argument("--nll_w", type=float, default=1.0, help="weight of the censored survival NLL (hazard loss)")
ap.add_argument("--inc_bce", type=float, default=0.0, help="weight of the incidence BCE term on F(t, h), h in --inc_hs")
ap.add_argument("--inc_hs", default="1.0,1.5,2.0", help="horizons (s) of the incidence BCE term")
ap.add_argument("--censor_alert", action="store_true", help="censor positives at the alert time (ablation)")
ap.add_argument("--drop_censored", action="store_true", help="drop censored windows (ablation)")
ap.add_argument("--h_b", type=float, default=1.5, help="horizon (s) of single-horizon BCE baselines")
ap.add_argument("--epochs", type=int, default=12)
ap.add_argument("--bs", type=int, default=256)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--wd", type=float, default=0.05)
ap.add_argument("--d", type=int, default=256)
ap.add_argument("--depth", type=int, default=3)
ap.add_argument("--dropout_tracks", type=float, default=0.0, help="robustness: test-time track dropout")
ap.add_argument("--jitter", type=float, default=0.0, help="robustness: test-time box jitter")
ap.add_argument("--set_tag", default="", help="load <dataset><tag> variants, e.g. _vmae or _y11n (eval sets only "
                "for detector variants: see --tag_eval_only)")
ap.add_argument("--tag_eval_only", action="store_true", help="apply --set_tag only to the evaluation set")
ap.add_argument("--no_norm", action="store_true", help="disable standardisation of agent / ego inputs")
ap.add_argument("--memory", type=int, default=0, help="M4: number of past window embeddings (0 = off)")
ap.add_argument("--roi", action="store_true", help="M1: object-centric backbone tokens for each agent")
ap.add_argument("--crop", default="", help="M2: foveated crop tokens: 'crop' (looming-guided) or 'crop_c' (fixed ego lane)")
ap.add_argument("--future", action="store_true", help="M3: V-JEPA2 predictor rollout tokens of the next 1.6 s")
ap.add_argument("--tok_source", default="", help="set (e.g. 'base') when the --set_tag dataset is an extras-only pass: "
                "pooled tokens then come from the dataset name without the tag")
ap.add_argument("--mem_step", type=float, default=0.4, help="M4: seconds between memory steps")
ap.add_argument("--mem_mask", action="store_true", help="M4: expose missing memory steps as a mask (leaks clip position); "
                "default pads them with the earliest available window, like frame padding")
ap.add_argument("--neg_event_free", action="store_true", help="treat clips without an event as event-free over the whole "
                "horizon (no censoring at the clip end), removing the 'late in the clip is unsupervised' loophole")
ap.add_argument("--agent_drop", type=float, default=None, help="training-time probability of dropping an agent "
                "(default: 0.2 for loomhaz, 0 otherwise)")
ap.add_argument("--max_agents", type=int, default=8, help="keep the top-K agents (sorted by collision score)")
ap.add_argument("--uda_set", default="", help="unsupervised adaptation: unlabelled clips of this dataset (its --uda_split) "
                "get a label-free temporal consistency loss: S-TD for hazard heads, next-decision agreement otherwise")
ap.add_argument("--uda_split", default="train")
ap.add_argument("--uda_mode", default="tc", choices=["tc", "ent", "coral", "dann"],
                help="tc: temporal consistency (ours); baselines: ent (target entropy minimisation), coral (feature "
                     "mean/covariance alignment), dann (domain-adversarial training with gradient reversal)")
ap.add_argument("--uda_w", type=float, default=0.5)
ap.add_argument("--uda_tmax", type=float, default=0.0, help="leak control: use only target decisions with t <= tmax "
                "(and partners within the same range), identical for clips with and without events")
ap.add_argument("--tok_file", default="", help="(M, N, D) .npy aligned with the dataset's decisions: replaces the "
                "cached pooled video tokens (e.g. a richer pooling)")
ap.add_argument("--extra_files", default="", help="name=path.npy[,name=path.npy]: (M, n, d) extra token streams aligned "
                "with the decisions (e.g. world-model surprise tokens)")
ap.add_argument("--extra_pos", action="store_true", help="learned positions for extra token streams")
ap.add_argument("--run", default="")
ap.add_argument("--out", required=True)
ap.add_argument("--time_limit", type=float, default=11.0)
a = ap.parse_args()
P = dict(PRESETS[a.method])
for k in ("inputs", "loss", "agent_feats"):
    if getattr(a, k):
        P[k] = getattr(a, k)
P.setdefault("agent_feats", "looming")
a.agent_drop = P.get("agent_drop", 0.0) if a.agent_drop is None else a.agent_drop
P["agent_drop"], P["max_agents"] = a.agent_drop, a.max_agents
INPUTS = set(P["inputs"].split(","))
DELTA, K = D.DELTA, D.K
torch.manual_seed(a.seed)
np.random.seed(a.seed)
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# Track age is excluded by default: on DAD (accident always at 4.5 s) it leaks the position in the clip,
# which the model exploits as a shortcut (see the diagnostic grid); "looming+age" keeps it for the ablation.
DEFAULT_DROP = {"log_age"}


def feat_index(spec):
    if spec == "raw":
        return [FEATURES.index(f) for f in RAW_FEATS]
    if spec == "looming+age":
        return list(range(N_FEAT))
    drop = set(DEFAULT_DROP)
    if spec.startswith("looming-minus:"):
        drop |= set(spec.split(":", 1)[1].split("+"))
    return [i for i, f in enumerate(FEATURES) if f not in drop]


FIDX = feat_index(P["agent_feats"])


# ------------------------------------------------------------------ model
class Net(nn.Module):
    def __init__(self, dv, n_video=48, extra_dims=None):
        super().__init__()
        self.enc = LoomHaz(dv=dv, fa=len(FIDX), n_video=n_video, use_video="video" in INPUTS, use_agents="agents" in INPUTS,
                           use_ego="ego" in INPUTS, decomposed=(P["loss"] == "hazard" and not a.no_decomposed),
                           d=a.d, depth=a.depth, mem_dim=dv if a.memory else 0,
                           roi_dim=2 * dv if a.roi else 0,
                           extra_kv=({"crop": dv} if a.crop else {}) | ({"future": dv} if a.future else {})
                           | (extra_dims or {}) or None, extra_pos=a.extra_pos)
        d = a.d
        if P["loss"] == "multi":
            self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, K))
        elif P["loss"] != "hazard":
            self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        if P["loss"] == "preact":
            self.prog = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        if P["loss"] == "flara":
            self.fore = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, dv))
        if a.uda_mode == "dann":
            self.dom = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))

    def forward(self, b):
        kw = dict(video=b.get("tok"), agents=b.get("agents"), amask=b.get("amask"), ego=b.get("ego"), emask=b.get("emask"),
                  memory=b.get("memory"), mmask=b.get("mmask"), roi=b.get("roi"), extra=b.get("extra"))
        if P["loss"] == "hazard":
            log1m, ag = self.enc(**kw)
            return {"log1m": log1m, "agent_logits": ag, "feat": self.enc.last_q0.float()}
        q, _, _ = self.enc.encode(**kw)
        out = {"logit": self.head(q[:, 0]).float(), "feat": q[:, 0].float()}
        if P["loss"] == "preact":
            out["prog"] = self.prog(q[:, 0]).float().squeeze(-1)
        if P["loss"] == "flara":
            out["fore"] = self.fore(q[:, 0]).float()
        return out


def score_of(out, h):
    """Risk score of one decision for horizon h (seconds)."""
    if "log1m" in out:
        return incidence_curve(out["log1m"])[:, int(round(h / DELTA)) - 1]
    if out["logit"].shape[1] == K:
        return torch.sigmoid(out["logit"]).max(1).values        # TOP: max over horizon heads
    return torch.sigmoid(out["logit"][:, 0])


# ------------------------------------------------------------------ batches
def memory_tables(arr, n, step):
    """M4: pooled window embedding per decision (mean of its tokens) and, per decision, the indices of the
    decisions k*step seconds earlier in the same clip and segment (k = n..1, oldest first; -1 if missing)."""
    M = len(arr["t"])
    pooled = np.zeros((M, arr["tok"].shape[-1]), np.float16)
    for s0 in range(0, M, 4096):
        pooled[s0:s0 + 4096] = np.asarray(arr["tok"][s0:s0 + 4096]).astype(np.float32).mean(1)
    t, seg, clip = np.asarray(arr["t"]), np.asarray(arr["seg"]), np.asarray(arr["clip"])
    key = {(int(c), int(g), int(round(x / 0.2))): i for i, (c, g, x) in enumerate(zip(clip, seg, t))}
    idx = np.full((M, n), -1, np.int64)
    for i in range(M):
        for k in range(1, n + 1):
            j = key.get((int(clip[i]), int(seg[i]), int(round((t[i] - k * step) / 0.2))))
            if j is not None:
                idx[i, n - k] = j
        if not a.mem_mask:                      # pad missing (earlier) steps with the earliest available window
            row = idx[i]
            have = np.where(row >= 0)[0]
            fill = row[have[0]] if len(have) else i
            row[row < 0] = fill
    return pooled, idx


class Data:
    """Batches from the cached arrays. Agent / ego features are standardised with statistics of the
    training decisions (observed entries only, clipped to +-6 sd); `train=True` enables agent dropout."""
    stats = None

    def __init__(self, arr, idx, train=False):
        self.a, self.idx, self.train = arr, np.asarray(idx), train
        self.mem = memory_tables(arr, a.memory, a.mem_step) if a.memory else None

    @classmethod
    def fit_stats(cls, arr, idx, n=20000, seed=0):
        ii = np.sort(np.random.default_rng(seed).choice(idx, min(n, len(idx)), replace=False))
        ag = np.asarray(arr["agents"][ii])[:, :a.max_agents][..., FIDX].astype(np.float32)
        am = np.asarray(arr["amask"][ii])[:, :a.max_agents]
        obs = ag[am]
        eg = np.asarray(arr["ego"][ii]).astype(np.float32)[np.asarray(arr["emask"][ii])]
        sd = lambda x: np.where(x.std(0) > 1e-6, x.std(0), 1.0)
        cls.stats = {"a_mu": torch.tensor(obs.mean(0), device=DEV), "a_sd": torch.tensor(sd(obs), device=DEV),
                     "e_mu": torch.tensor(eg.mean(0), device=DEV), "e_sd": torch.tensor(sd(eg), device=DEV)}

    def batch(self, ii):
        a_, b, st = self.a, {}, (None if a.no_norm else Data.stats)
        if "video" in INPUTS:
            b["tok"] = torch.from_numpy(np.asarray(a_["tok"][ii])).to(DEV, non_blocking=True).float()
        if "agents" in INPUTS:
            ag = torch.from_numpy(np.asarray(a_["agents"][ii])[:, :a.max_agents][..., FIDX].astype(np.float32)).to(DEV)
            am = torch.from_numpy(np.asarray(a_["amask"][ii])[:, :a.max_agents]).to(DEV)
            if st is not None:
                ag = ((ag - st["a_mu"]) / st["a_sd"]).clamp(-6, 6) * am.unsqueeze(-1)
            if self.train and a.agent_drop > 0:
                keep = torch.rand(am.shape[:2], device=DEV) >= a.agent_drop
                am = am & keep.unsqueeze(-1)
                ag = ag * am.unsqueeze(-1)
            b["agents"], b["amask"] = ag, am
        if "ego" in INPUTS:
            eg = torch.from_numpy(np.asarray(a_["ego"][ii]).astype(np.float32)).to(DEV)
            em = torch.from_numpy(np.asarray(a_["emask"][ii])).to(DEV)
            if st is not None:
                eg = ((eg - st["e_mu"]) / st["e_sd"]).clamp(-6, 6) * em.unsqueeze(-1)
            b["ego"], b["emask"] = eg, em
        if a.roi and "agents" in INPUTS:
            ro = torch.from_numpy(np.asarray(a_["roi"][ii])[:, :a.max_agents].astype(np.float32)).to(DEV)   # (B, A, 2, D)
            rok = torch.from_numpy(np.asarray(a_["roi_ok"][ii])[:, :a.max_agents]).to(DEV)
            b["roi"] = torch.cat([ro[:, :, 0], ro[:, :, 0] - ro[:, :, 1]], -1) * rok.unsqueeze(-1).float()
        if a.crop or a.future or EXTRA_NAMES:
            b["extra"] = {}
            for nm in EXTRA_NAMES:
                b["extra"][nm] = torch.from_numpy(np.asarray(a_[f"x_{nm}"][ii]).astype(np.float32)).to(DEV)
            if a.crop:
                b["extra"]["crop"] = torch.from_numpy(np.asarray(a_[a.crop][ii]).astype(np.float32)).to(DEV)
            if a.future:
                b["extra"]["future"] = torch.from_numpy(np.asarray(a_["future"][ii]).astype(np.float32)).to(DEV)
        if self.mem is not None:
            pooled, midx = self.mem
            mi = midx[np.asarray(ii)]
            b["memory"] = torch.from_numpy(pooled[np.clip(mi, 0, None)].astype(np.float32)).to(DEV)
            b["mmask"] = torch.from_numpy(mi >= 0).to(DEV)
        return b


EXTRA_NAMES = [kv.split("=")[0] for kv in a.extra_files.split(",") if kv]


def attach_files(arr, set_name):
    """Swap in decision-aligned token files (--tok_file, --extra_files; '{set}' in a path is replaced by the
    dataset name, so train and test sets get their own files); arr is a dict of memmaps."""
    M = len(arr["t"])
    if a.tok_file:
        tk = np.load(a.tok_file.replace("{set}", set_name), mmap_mode="r")
        assert len(tk) == M, f"{a.tok_file}: {len(tk)} rows, dataset has {M} decisions"
        arr["tok"] = tk
    for kv in (x for x in a.extra_files.split(",") if x):
        nm, path = kv.split("=", 1)
        path = path.replace("{set}", set_name)
        x = np.load(path, mmap_mode="r")
        assert len(x) == M, f"{path}: {len(x)} rows, dataset has {M} decisions"
        arr[f"x_{nm}"] = x if x.ndim == 3 else x[:, None, :]
    return arr


CLIP_LABEL = None      # set in main(): label per clip of the training array (for --neg_event_free)


def labels_at(a_, ii, h):
    """Known-status binary label 'event within h seconds' (1/0) and mask of known status."""
    kh = int(round(h / DELTA))
    cb = np.asarray(a_["censor_bin"][ii])
    if a.neg_event_free and CLIP_LABEL is not None:
        cb = np.where(CLIP_LABEL[np.asarray(a_["clip"][ii])] == 0, K, cb)
    known, y = E.status_at(np.asarray(a_["is_event"][ii]), np.asarray(a_["event_bin"][ii]), cb, kh)
    return torch.from_numpy(y.astype(np.float32)).to(DEV), torch.from_numpy(known).to(DEV)


LAST_SRC = None        # fused features of the last source batch (CORAL / DANN)


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def loss_fn(net, data, ii, clip_label, clips_t_event):
    global LAST_SRC
    a_ = data.a
    b = data.batch(ii)
    with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
        out = net(b)
    LAST_SRC = out.get("feat")
    t = torch.from_numpy(np.asarray(a_["t"][ii]).astype(np.float32)).to(DEV)
    if P["loss"] == "hazard":
        ie = torch.from_numpy(np.asarray(a_["is_event"][ii])).to(DEV)
        eb = torch.from_numpy(np.asarray(a_["event_bin"][ii]).astype(np.int64)).to(DEV)
        cb = torch.from_numpy(np.asarray(a_["censor_bin"][ii]).astype(np.int64)).to(DEV)
        if a.neg_event_free:
            negc = torch.from_numpy(clip_label[np.asarray(a_["clip"][ii])] == 0).to(DEV)
            cb = torch.where(negc, torch.full_like(cb, K), cb)
        if a.censor_alert:          # censor positives at the alert time instead of using the event before it
            te = clips_t_event[np.asarray(a_["clip"][ii])]
            ta = data.t_alert[np.asarray(a_["clip"][ii])]
            early = torch.from_numpy((np.asarray(a_["t"][ii]) < ta - 0.5) & np.isfinite(ta)).to(DEV)
            cb_alert = torch.from_numpy(np.clip(np.floor((ta - np.asarray(a_["t"][ii])) / DELTA), 0, K)
                                        .astype(np.int64)).to(DEV)
            ie, cb = ie & ~early, torch.where(early, cb_alert, cb)
        keep = torch.ones_like(ie) if not a.drop_censored else (ie | (cb >= K))
        w = balanced_weights(ie) * keep
        loss = a.nll_w * survival_nll(out["log1m"], ie, eb, cb, weight=w) if a.nll_w > 0 else 0.0
        if a.inc_bce > 0:           # hybrid: BCE on the hazard-derived incidence F(t, h) at decision horizons
            Fc = incidence_curve(out["log1m"]).clamp(1e-6, 1 - 1e-6)
            terms = []
            for h in (float(x) for x in a.inc_hs.split(",")):
                y, kn = labels_at(a_, ii, h)
                f = Fc[:, int(round(h / DELTA)) - 1]
                pw = ((kn & (y < 0.5)).sum() / (kn & (y > 0.5)).sum().clamp_min(1)).clamp(1, 50)
                l = -(pw * y * torch.log(f) + (1 - y) * torch.log(1 - f))
                terms.append((l * kn).sum() / kn.sum().clamp_min(1))
            loss = loss + a.inc_bce * torch.stack(terms).mean()
        if a.td > 0:
            js = [int(j) for j in a.td_js.split(",")]
            j = js[np.random.randint(len(js))]
            part = np.asarray(a_[f"partner_j{j}"][ii])
            m = part >= 0
            if m.sum() > 8:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
                    o2 = net(data.batch(part[m]))
                std = std_consistency(out["log1m"][torch.from_numpy(m).to(DEV)], o2["log1m"], j)
                loss = loss + a.td * warm * std
        return loss
    logit = out["logit"]
    if P["loss"] == "multi":
        ys, ks = zip(*[labels_at(a_, ii, (k + 1) * DELTA) for k in range(K)])
        y, kn = torch.stack(ys, 1), torch.stack(ks, 1)
        l = F.binary_cross_entropy_with_logits(logit, y, pos_weight=torch.tensor(10.0, device=DEV), reduction="none")
        return (l * kn).sum() / kn.sum().clamp_min(1)
    y, kn = labels_at(a_, ii, a.h_b)
    p_logit = logit[:, 0]
    if P["loss"] == "exp":          # DSA / UString: positives weighted by exp(-max(0, time to event - 0.1))
        u = torch.from_numpy(clips_t_event[np.asarray(a_["clip"][ii])].astype(np.float32)).to(DEV) - t
        pos = torch.isfinite(u)
        wpos = torch.exp(-torch.clamp(torch.nan_to_num(u, posinf=1e3) - 0.1, min=0))
        l = torch.where(pos, -wpos * F.logsigmoid(p_logit), -F.logsigmoid(-p_logit))
        return l.mean()
    pw = ((kn & (y < 0.5)).sum() / (kn & (y > 0.5)).sum().clamp_min(1)).clamp(1, 50)
    loss = (F.binary_cross_entropy_with_logits(p_logit, y, pos_weight=pw, reduction="none") * kn).sum() / kn.sum().clamp_min(1)
    pos_clip = torch.from_numpy(clip_label[np.asarray(a_["clip"][ii])] > 0).to(DEV)
    if P["loss"] in ("riskprop", "preact", "flara"):
        j = 1 if P["loss"] == "riskprop" else (2 if P["loss"] == "preact" else 5)
        part = np.asarray(a_[f"partner_j{j}"][ii])
        m = part >= 0
        if m.sum() > 8:
            mt = torch.from_numpy(m).to(DEV)
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
                o2 = net(data.batch(part[m]))
            p1, p2 = torch.sigmoid(p_logit[mt]), torch.sigmoid(o2["logit"][:, 0])
            pc = pos_clip[mt].float()
            if P["loss"] == "riskprop":   # detached next-decision regulariser + monotonic constraint (positives)
                loss = loss + ((p1 - p2.detach()) ** 2 * pc).sum() / pc.sum().clamp_min(1)
                loss = loss + (F.relu(p1 - p2) * pc).sum() / pc.sum().clamp_min(1)
            elif P["loss"] == "preact":   # pairwise ranking: later decisions in positive clips score higher
                loss = loss + (F.relu(0.05 - (p2 - p1)) * pc).sum() / pc.sum().clamp_min(1)
            else:                         # FLaRA-style: forecast the pooled video embedding 1 s ahead
                target = data.batch(part[m])["tok"].float().mean(1)
                loss = loss + 0.5 * (1 - F.cosine_similarity(out["fore"][mt], target, dim=-1)).mean()
    if P["loss"] == "preact":             # progress regression: (time to event) / 3 s, positives only
        u = torch.from_numpy(clips_t_event[np.asarray(a_["clip"][ii])].astype(np.float32)).to(DEV) - t
        m = torch.isfinite(u) & (u < 3.0)
        if m.any():
            loss = loss + F.smooth_l1_loss(out["prog"][m], (u[m] / 3.0).clamp(0, 1))
    return loss


def uda_loss(net, udata, rng):
    """Label-free consistency on unlabelled target decisions and their partners j steps later (same clip,
    same segment; partners are defined by time only). Other --uda_mode values are standard baselines."""
    if a.uda_mode != "tc":
        ii = np.sort(rng.choice(udata.idx, min(a.bs, len(udata.idx)), replace=False))
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
            out = net(udata.batch(ii))
        if a.uda_mode == "ent":
            if "log1m" in out:
                pr = incidence_curve(out["log1m"].float())[:, [4, 9]]
            else:
                pr = torch.sigmoid(out["logit"].float())
            pr = pr.clamp(1e-5, 1 - 1e-5)
            return -(pr * torch.log(pr) + (1 - pr) * torch.log(1 - pr)).mean()
        fs, ft = LAST_SRC.float(), out["feat"].float()
        if a.uda_mode == "coral":
            d = fs.shape[1]
            cs, ct = torch.cov(fs.T), torch.cov(ft.T)
            return ((cs - ct) ** 2).sum() / (4 * d * d) + ((fs.mean(0) - ft.mean(0)) ** 2).mean()
        lam = warm                                         # dann: ramp the reversal strength with the warm-up
        zs = net.dom(_GradReverse.apply(fs, lam)).squeeze(-1)
        zt = net.dom(_GradReverse.apply(ft, lam)).squeeze(-1)
        return 0.5 * (F.binary_cross_entropy_with_logits(zs, torch.zeros_like(zs))
                      + F.binary_cross_entropy_with_logits(zt, torch.ones_like(zt)))
    js = [int(j) for j in a.td_js.split(",")]
    j = js[rng.integers(len(js))]
    ii = np.sort(rng.choice(udata.idx, min(a.bs, len(udata.idx)), replace=False))
    part = np.asarray(udata.a[f"partner_j{j}"][ii])
    m = part >= 0
    if getattr(udata, "tmax", 0) > 0:                 # partners must also lie inside the label-independent window
        m &= np.where(part >= 0, np.asarray(udata.a["t"])[np.maximum(part, 0)], np.inf) <= udata.tmax
    if m.sum() <= 8:
        return torch.zeros((), device=DEV)
    ii, part = ii[m], part[m]
    o = np.argsort(part)
    ii, part = ii[o], part[o]
    with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
        out = net(udata.batch(ii))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
        o2 = net(udata.batch(part))
    if "log1m" in out:
        return std_consistency(out["log1m"].float(), o2["log1m"].float(), j)
    return ((torch.sigmoid(out["logit"].float()) - torch.sigmoid(o2["logit"].float())) ** 2).mean()


@torch.no_grad()
def predict(net, data, idx):
    net.eval()
    was_train, data.train = data.train, False          # no agent dropout at prediction time
    S = {h: [] for h in HORIZONS}
    curves = []
    for s in range(0, len(idx), 1024):
        ii = idx[s:s + 1024]
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
            out = net(data.batch(ii))
        for h in HORIZONS:
            S[h].append(score_of(out, h).float().cpu().numpy())
        if "log1m" in out:
            curves.append(incidence_curve(out["log1m"]).float().cpu().numpy())
        elif out["logit"].shape[1] == K:
            curves.append(torch.sigmoid(out["logit"]).float().cpu().numpy())
    net.train()
    data.train = was_train
    return {h: np.concatenate(v) for h, v in S.items()}, (np.concatenate(curves) if curves else None)


# ------------------------------------------------------------------ evaluation per protocol
def clip_sequences(arr, clips, score, fps=10.0, end_at_event=True):
    """Per-clip score sequences at `fps` (decision scores held forward) for TOP / UString metrics."""
    seqs, labels, acc = [], [], []
    for c in clips:
        s, e = c["dec_start"], c["dec_end"]
        t = np.asarray(arr["t"][s:e])
        seg = np.asarray(arr["seg"][s:e])
        last = seg == seg.max()                       # the last decoded segment
        t, sc = t[last], score[s:e][last]
        if len(t) == 0:
            continue
        grid = np.arange(t[0], t[-1] + 1e-6, 1.0 / fps)
        k = np.clip(np.searchsorted(t, grid + 1e-6) - 1, 0, len(t) - 1)
        seqs.append(sc[k])
        labels.append(int(c["label"]))
        acc.append(len(grid) - 1 if c["label"] else 0)
    return seqs, labels, acc


def evaluate_set(arr, clips, idx_by_clip, S, curves, protocol):
    res = {}
    allidx = np.concatenate([np.arange(c["dec_start"], c["dec_end"]) for c in clips])
    pos_of = {g: i for i, g in enumerate(allidx)}
    full = {h: np.full(len(arr["t"]), np.nan, np.float32) for h in HORIZONS}
    for h in HORIZONS:
        full[h][allidx] = S[h]
    for h in HORIZONS:
        r = {}
        if protocol in ("nexar_cv",):
            sc, yy, gg = [], [], []
            for c in clips:
                tt = np.asarray(arr["t"][c["dec_start"]:c["dec_end"]])
                for (tc, grp) in c.get("cv_crops") or []:
                    k = np.argmin(np.abs(tt - tc))
                    if abs(tt[k] - tc) < 0.06:
                        sc.append(full[h][c["dec_start"] + k])
                        yy.append(int(c["label"]))
                        gg.append(grp)
            r.update(E.nexar_map(sc, yy, gg))
            r["AUC_crops"] = E.roc_auc(yy, sc)
            seqs, labels, acc = clip_sequences(arr, clips, full[h])
            r.update({f"top_{k}": v for k, v in E.top_metrics(seqs, labels, acc).items()})
        elif protocol in ("dad", "ccd", "cross"):
            seqs, labels, acc = clip_sequences(arr, clips, full[h])
            r.update({f"top_{k}": v for k, v in E.top_metrics(seqs, labels, acc).items()})
            # UString protocol on native frames: DAD 100 frames @ 20 fps (toa 90), CCD 50 @ 10 fps (toa onset)
            ds = clips[0]["dataset"]
            nat_fps, n_fr = (20.0, 100) if ds == "dad" else (10.0, 50)
            P_ = np.zeros((len(clips), n_fr), np.float32)
            toa = np.zeros(len(clips))
            for ci, c in enumerate(clips):
                t = np.asarray(arr["t"][c["dec_start"]:c["dec_end"]])
                sc = full[h][c["dec_start"]:c["dec_end"]]
                ft = np.arange(n_fr) / nat_fps
                k = np.clip(np.searchsorted(t, ft + 1e-6) - 1, 0, len(t) - 1)
                P_[ci] = sc[k]
                toa[ci] = (90 if ds == "dad" else round(c["t_event"] * 10)) if c["label"] else n_fr + 1
            labs = np.array([int(c["label"]) for c in clips])
            APu, mTTA, R80 = E.ustring_evaluation(P_, labs, toa, fps=nat_fps)
            r.update(ustring_AP=APu, ustring_mTTA=mTTA, ustring_TTA_R80=R80)
            vid_score = [P_[i, :int(toa[i])].max() if labs[i] else P_[i].max() for i in range(len(clips))]
            r["video_AP"] = E.average_precision(labs, vid_score)
        res[f"h{h}"] = r
    if curves is not None:
        ie, eb, cb = (np.asarray(arr[k])[allidx] for k in ("is_event", "event_bin", "censor_bin"))
        surv = 1 - curves
        res["survival"] = {"cindex_td": E.cindex_td(surv, ie, eb, cb), "ibs": E.integrated_brier(surv, ie, eb, cb),
                           "ece_1s": E.ece_at_horizon(curves[:, 4], ie, eb, cb, 5, K=K),
                           "ece_2s": E.ece_at_horizon(curves[:, 9], ie, eb, cb, 10, K=K),
                           "monotone_violation": E.monotonicity_violation_rate(curves)}
    return res


def metric_of(r):
    """Primary metric of one evaluation dict; falls back when a metric is undefined on a small set."""
    for k in ("mAP", "ustring_AP", "video_AP", "AUC_crops", "top_mAUC"):
        v = r.get(k)
        if v is not None and np.isfinite(v):
            return float(v)
    return -1.0


def select_metric(res):
    """Model-selection criterion on the inner validation set: best primary metric over horizons."""
    return max(metric_of(res[f"h{h}"]) for h in HORIZONS)


# ------------------------------------------------------------------ main
def load_set(name, eval_set=False, **kw):
    roots = [x for x in a.data.split(",") if x]
    if a.set_tag and (eval_set or not a.tag_eval_only):
        name = name + a.set_tag
    # tokens are always cached (the cache is shared by all runs of a session, whatever their inputs);
    # perturbed (robustness) caches use a fixed seed so every method sees the same perturbation
    pert = kw.get("dropout", 0.0) > 0 or kw.get("jitter", 0.0) > 0
    tok_src = None
    if a.tok_source:            # an extras-only dataset (e.g. nexar_train_x) takes its tokens from the base dataset
        tok_src = name[:-len(a.set_tag)] if a.set_tag and name.endswith(a.set_tag) else a.tok_source
    return D.build(roots, name, dropout=kw.get("dropout", 0.0), jitter=kw.get("jitter", 0.0),
                   seed=1234 if pert else 0, need_tokens=True, tok_source=tok_src)


def split_clips(arr, which):
    clips = arr["clips"]
    if which == "all":
        return list(range(len(clips)))
    return [i for i, c in enumerate(clips) if c.get("split") == which]


def main():
    global warm
    warm = 1.0
    run = a.run or f"{a.protocol}_{a.method}_f{a.fold}_s{a.seed}"
    od = os.path.join(a.out, "runs", run)
    if os.path.exists(os.path.join(od, "metrics.json")):
        log("already done:", run)
        return
    os.makedirs(od, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    if a.protocol in ("nexar_cv", "nexar_full"):
        tr_arr = load_set("nexar_train")
        folds = D.assign_folds(tr_arr["clips"], a.n_folds, seed=0)
        if a.protocol == "nexar_cv":
            tr_c = [i for i in range(len(folds)) if folds[i] != a.fold]
            ev_arr, ev_c = tr_arr, [i for i in range(len(folds)) if folds[i] == a.fold]
        else:
            tr_c = list(range(len(folds)))
            ev_arr = load_set("nexar_test", eval_set=True, dropout=a.dropout_tracks, jitter=a.jitter)
            ev_c = list(range(len(ev_arr["clips"])))
    elif a.protocol in ("dad", "ccd"):
        tr_arr = load_set(a.protocol)
        tr_c, ev_arr = split_clips(tr_arr, "train"), tr_arr
        if a.dropout_tracks or a.jitter or (a.set_tag and a.tag_eval_only):
            ev_arr = load_set(a.protocol, eval_set=True, dropout=a.dropout_tracks, jitter=a.jitter)
        ev_c = split_clips(ev_arr, "test")
    else:
        tr_arr = load_set(a.train_set)
        tr_c = split_clips(tr_arr, "train") if a.train_set != "nexar_train" else list(range(len(tr_arr["clips"])))
        ev_arr = load_set(a.eval_set, eval_set=True)
        ev_c = split_clips(ev_arr, "test")
    # inner validation: 10 % of training clips, stratified by label
    tr_c = np.array(tr_c)
    labs = np.array([int(tr_arr["clips"][i]["label"]) for i in tr_c])
    val_c = np.concatenate([rng.choice(tr_c[labs == l], max(1, int(0.1 * (labs == l).sum())), replace=False) for l in (0, 1)])
    fit_c = np.setdiff1d(tr_c, val_c)
    dec = lambda arr, cs: np.concatenate([np.arange(arr["clips"][i]["dec_start"], arr["clips"][i]["dec_end"]) for i in cs])
    fit_idx, val_idx = dec(tr_arr, fit_c), dec(tr_arr, val_c)
    clip_label = np.array([int(c["label"]) for c in tr_arr["clips"]])
    global CLIP_LABEL
    CLIP_LABEL = clip_label
    t_event = np.array([np.inf if c["t_event"] is None else c["t_event"] for c in tr_arr["clips"]])
    Data.fit_stats(tr_arr, fit_idx)
    data = Data(tr_arr, fit_idx, train=True)
    data.t_alert = np.array([np.inf if c.get("t_alert") is None else c["t_alert"] for c in tr_arr["clips"]])
    udata = None
    if a.uda_set:
        uarr = ev_arr if (a.protocol == "cross" and a.uda_set == a.eval_set) else load_set(a.uda_set, eval_set=True)
        u_c = split_clips(uarr, a.uda_split)
        uidx = dec(uarr, u_c)
        if a.uda_tmax > 0:
            uidx = uidx[np.asarray(uarr["t"])[uidx] <= a.uda_tmax]
        udata = Data(uarr, uidx, train=True)
        udata.tmax = a.uda_tmax
        log(f"UDA: {len(u_c)} unlabelled {a.uda_set}/{a.uda_split} clips, {len(udata.idx)} decisions, w={a.uda_w}")
    urng = np.random.default_rng(a.seed + 7)
    if a.tok_file or a.extra_files:
        assert a.protocol in ("dad", "ccd", "nexar_cv", "nexar_full"), "--tok_file/--extra_files: not for cross"
        tr_name = {"nexar_cv": "nexar_train", "nexar_full": "nexar_train"}.get(a.protocol, a.protocol)
        attach_files(tr_arr, tr_name)
        if ev_arr is not tr_arr:
            attach_files(ev_arr, "nexar_test" if a.protocol == "nexar_full" else tr_name)
    dv = tr_arr["tok"].shape[-1] if "tok" in tr_arr else 1024
    net = Net(dv, n_video=tr_arr["tok"].shape[1] if "tok" in tr_arr else 48,
              extra_dims={nm: tr_arr[f"x_{nm}"].shape[-1] for nm in EXTRA_NAMES}).to(DEV)
    n_params = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = max(20, a.epochs * max(1, len(fit_idx) // a.bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")
    val_clips = [tr_arr["clips"][i] for i in val_c]
    best, best_state, hist, step = -1.0, None, [], 0
    t_run = time.time()
    for ep in range(a.epochs):
        perm = rng.permutation(fit_idx)
        tot = 0.0
        for s in range(0, len(perm) - a.bs + 1, a.bs):
            warm = min(1.0, step / (0.2 * steps))
            loss = loss_fn(net, data, np.sort(perm[s:s + a.bs]), clip_label, t_event)
            if udata is not None:
                loss = loss + a.uda_w * warm * uda_loss(net, udata, urng)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
            step += 1
        S, cv = predict(net, data, val_idx)
        vres = evaluate_set(tr_arr, val_clips, None, S, cv, "nexar_cv" if a.protocol.startswith("nexar") or
                            a.train_set == "nexar_train" else "dad" if tr_arr["clips"][0]["dataset"] == "dad" else "ccd")
        m = select_metric(vres)
        hist.append({"epoch": ep, "loss": tot / max(1, len(perm) // a.bs), "val": m})
        log(f"{run} ep {ep} loss {hist[-1]['loss']:.4f} val {m:.4f}")
        if best_state is None or m > best:
            best, best_state = m, {k: v.detach().clone() for k, v in net.state_dict().items()}
            best_vres = vres
        if (time.time() - T0) / 3600 > a.time_limit - 0.05:
            log("time limit")
            break
    net.load_state_dict(best_state)
    # horizon h* chosen on inner validation
    h_star = max(HORIZONS, key=lambda h: metric_of(best_vres[f"h{h}"]))
    ev_clips = [ev_arr["clips"][i] for i in ev_c]
    ev_idx = dec(ev_arr, ev_c)
    ev_data = Data(ev_arr, ev_idx)
    t_inf = time.time()
    S, cv = predict(net, ev_data, ev_idx)
    t_inf = (time.time() - t_inf) / max(1, len(ev_idx))
    res = {"run": run, "method": a.method, "preset": P, "args": vars(a), "n_params": n_params, "h_star": h_star,
           "val_best": best, "history": hist, "train_minutes": (time.time() - t_run) / 60,
           "head_ms_per_decision": 1000 * t_inf}
    if a.protocol != "nexar_full":
        proto = "nexar_cv" if a.protocol == "nexar_cv" else ("dad" if ev_clips[0]["dataset"] == "dad" else "ccd")
        res["test"] = evaluate_set(ev_arr, ev_clips, None, S, cv, proto)
        res["test_at_h_star"] = res["test"][f"h{h_star}"]
    json.dump(res, open(os.path.join(od, "metrics.json"), "w"), indent=1, default=float)
    np.savez_compressed(os.path.join(od, "preds.npz"), idx=ev_idx, t=np.asarray(ev_arr["t"])[ev_idx],
                        clip=np.asarray(ev_arr["clip"])[ev_idx], curves=cv if cv is not None else np.zeros(0),
                        **{f"s{h}": S[h] for h in HORIZONS},
                        clip_ids=np.array([c["clip"] for c in ev_clips]))
    log("RESULT", run, json.dumps({k: res.get("test_at_h_star", {}).get(k) for k in
                                   ("mAP", "AUC_crops", "ustring_AP", "ustring_mTTA", "top_mAUC^0.1", "top_mTTA^0.1")}))


warm = 1.0
if __name__ == "__main__":
    main()
