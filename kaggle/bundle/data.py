"""Assemble decision-level arrays from preprocess.py outputs (cached as .npy memmaps for reuse).

build(roots, dataset) returns a dict:
  tok    (M, 48, D) fp16   pooled video tokens            (memmap)
  agents (M, A, T, F) fp16 looming features, top-A agents  (memmap)
  amask  (M, A, T) bool
  ego    (M, T, 4) fp16, emask (M, T) bool
  t, clip, seg, is_event, event_bin, censor_bin   per decision
  partner_j{1,2,5}  index of the decision j*stride later in the same segment (-1 if none)
and a list `clips` of per-clip metadata (label, event/alert/censor times, cv_crops, split, luma, ...).
Optional perturbations for robustness tests: track dropout (share of observations removed) and
box jitter (Gaussian noise relative to box size), applied before the looming features.
"""

from __future__ import annotations

import glob
import hashlib
import json
import math
import os

import numpy as np

from loomhaz.looming import FEATURES, N_FEAT, interpolate_gaps, track_features
from loomhaz.survival import make_targets

IC, IS = FEATURES.index("c"), FEATURES.index("log_s")
DELTA, K = 0.2, 15


def index_records(roots, dataset):
    seen = {}
    for root in roots:
        for idx in sorted(glob.glob(f"{root}/**/{dataset}/shard*/index.jsonl", recursive=True)):
            for ln in open(idx):
                if ln.strip():
                    m = json.loads(ln)
                    m["npz"] = os.path.join(os.path.dirname(idx), m["clip"] + ".npz")
                    if os.path.exists(m["npz"]):
                        seen[m["clip"]] = m
    return [seen[k] for k in sorted(seen)]


def _track_tables(z, dropout=0.0, jitter=0.0, rng=None):
    """Dense per-track features (n_tr, n_frames, F) and observation mask."""
    times, W, H = z["times"], int(z["W"]), int(z["H"])
    nF = len(times)
    yaw = np.nan_to_num(z["ego"][:, 0])
    if "trk_id" not in z or len(z["trk_id"]) == 0:
        return np.zeros((0, nF, N_FEAT), np.float32), np.zeros((0, nF), bool), np.zeros(0, np.int64)
    tid, fr, box, conf, cls = z["trk_id"], z["trk_frame"], z["trk_box"].astype(float), z["trk_conf"], z["trk_cls"]
    if jitter > 0:
        wh = np.stack([box[:, 2] - box[:, 0], box[:, 3] - box[:, 1]], 1)
        box = box + rng.normal(0, jitter, box.shape) * np.concatenate([wh, wh], 1)
    keep = np.ones(len(tid), bool) if dropout <= 0 else rng.random(len(tid)) >= dropout
    feats, masks, ids = [], [], []
    for t_ in np.unique(tid):
        m = (tid == t_) & keep
        if m.sum() < 2:
            continue
        o = np.argsort(fr[m])
        f_, b_, c_ = fr[m][o], box[m][o], conf[m][o]
        f_, b_, c_, it = interpolate_gaps(f_, b_, c_, max_gap=5)
        ft = track_features(times[f_], b_, c_, int(cls[m][0]), it, W, H, yaw_rate=yaw[f_])
        dense = np.zeros((nF, N_FEAT), np.float32)
        mk = np.zeros(nF, bool)
        dense[f_], mk[f_] = ft, True
        feats.append(dense)
        masks.append(mk)
        ids.append(int(t_))
    if not feats:
        return np.zeros((0, nF, N_FEAT), np.float32), np.zeros((0, nF), bool), np.zeros(0, np.int64)
    return np.stack(feats), np.stack(masks), np.array(ids, np.int64)


def select_agents(feats, masks, seg, fi, A, T):
    """Top-A agents for the decision at frame fi: rows of `feats`, ranked by max collision-course score c
    over the window (tie-break: size). Returns (row indices, window frames, valid-window mask)."""
    w = np.arange(fi - T + 1, fi + 1)
    ok = (w >= 0)
    w = np.clip(w, 0, None)
    ok &= seg[w] == seg[fi]
    if not len(feats):
        return np.zeros(0, int), w, ok
    mw = masks[:, w] & ok[None, :]
    present = mw.any(1)
    if not present.any():
        return np.zeros(0, int), w, ok
    score = np.where(mw, feats[:, w, IC], -1).max(1) + 1e-3 * np.where(mw, feats[:, w, IS], -9).max(1)
    order = np.argsort(-np.where(present, score, -np.inf))[:A]
    return order[present[order]], w, ok


def clip_arrays(z, A=24, T=16, dropout=0.0, jitter=0.0, seed=0):
    rng = np.random.default_rng(seed)
    feats, masks, tids = _track_tables(z, dropout, jitter, rng)
    seg = z["seg"] if "seg" in z else np.zeros(len(z["times"]), int)
    dfr = z["dec_frame"]
    M = len(dfr)
    ag = np.zeros((M, A, T, N_FEAT), np.float16)
    am = np.zeros((M, A, T), bool)
    eg = np.zeros((M, T, 4), np.float16)
    em = np.zeros((M, T), bool)
    at = np.full((M, A), -1, np.int64)                       # track id of each agent slot
    ego = np.nan_to_num(z["ego"]).astype(np.float32)
    ego_ok = ~np.isnan(z["ego"]).any(1)
    for k, fi in enumerate(dfr):
        order, w, ok = select_agents(feats, masks, seg, fi, A, T)
        eg[k] = ego[w] * ok[:, None]
        em[k] = ok & ego_ok[w]
        if len(order):
            mw = masks[order][:, w] & ok[None, :]
            ag[k, :len(order)] = (feats[order][:, w] * mw[..., None]).astype(np.float16)
            am[k, :len(order)] = mw
            at[k, :len(order)] = tids[order]
    return ag, am, eg, em, at


def build(roots, dataset, A=24, T=16, cache_dir="/tmp/loomhaz_cache", dropout=0.0, jitter=0.0, seed=0,
          need_tokens=True, clip_filter=None, tok_source=None):
    """tok_source: name of another preprocessed dataset whose npz files supply 'tok' for the same clips
    (used when an extras-only pass did not store the pooled video tokens again)."""
    recs = index_records(roots, dataset)
    tok_recs = {r["clip"]: r for r in index_records(roots, tok_source)} if tok_source else None
    if clip_filter is not None:
        recs = [r for r in recs if clip_filter(r)]
    key = hashlib.md5(json.dumps([dataset, [r["clip"] for r in recs], A, T, dropout, jitter, seed, tok_source]).encode()).hexdigest()[:12]
    cd = os.path.join(cache_dir, f"{dataset}_{key}")
    os.makedirs(cd, exist_ok=True)
    done = os.path.join(cd, "meta.json")
    lock = os.path.join(cd, ".lock")
    # two GPU lanes may build the same cache: the first takes the lock, the other waits for meta.json
    while not os.path.exists(done):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            break
        except FileExistsError:
            import time
            time.sleep(10)
    if os.path.exists(done):
        meta = json.load(open(done))
        out = {k: np.load(os.path.join(cd, f"{k}.npy"), mmap_mode="r") for k in meta["arrays"]}
        out["clips"] = meta["clips"]
        return out
    n_dec = []
    D, has_roi, has_crop, n_crop, has_crop_c, has_future = None, False, False, 0, False, False
    for r in recs:
        with np.load(r["npz"]) as z:
            n_dec.append(len(z["dec_t"]))
            if D is None and "tok" in z:
                D = z["tok"].shape[-1]
            if "roi" in z:
                has_roi, Dr = True, z["roi"].shape[-1]
            if "crop" in z:
                has_crop, n_crop, Dc = True, z["crop"].shape[1], z["crop"].shape[-1]
            has_crop_c = "crop_c" in z
            has_future = "future" in z
    if D is None and tok_recs:
        with np.load(tok_recs[recs[0]["clip"]]["npz"]) as z:
            D = z["tok"].shape[-1]
    M = int(sum(n_dec))
    mm = lambda name, shape, dt: np.lib.format.open_memmap(os.path.join(cd, f"{name}.npy"), "w+", dt, shape)
    arrays = {"agents": mm("agents", (M, A, T, N_FEAT), np.float16), "amask": mm("amask", (M, A, T), bool),
              "ego": mm("ego", (M, T, 4), np.float16), "emask": mm("emask", (M, T), bool)}
    if need_tokens and D:
        arrays["tok"] = mm("tok", (M, 48, D), np.float16)
    if has_roi:
        arrays["roi"] = mm("roi", (M, A, 2, Dr), np.float16)
        arrays["roi_ok"] = mm("roi_ok", (M, A), bool)
    if has_crop:
        arrays["crop"] = mm("crop", (M, n_crop, Dc), np.float16)
    if has_crop_c:
        arrays["crop_c"] = mm("crop_c", (M, n_crop, Dc), np.float16)
    if has_future:
        arrays["future"] = mm("future", (M, 48, D), np.float16)
    vec = {k: np.zeros(M, dt) for k, dt in (("t", np.float32), ("clip", np.int32), ("seg", np.int16),
                                           ("is_event", bool), ("event_bin", np.int16), ("censor_bin", np.int16))}
    clips, off = [], 0
    for ci, (r, n) in enumerate(zip(recs, n_dec)):
        with np.load(r["npz"]) as zf:
            z = {k: zf[k] for k in zf.files}
        sl = slice(off, off + n)
        ag, am, eg, em, at = clip_arrays(z, A, T, dropout, jitter, seed + ci)
        arrays["agents"][sl], arrays["amask"][sl], arrays["ego"][sl], arrays["emask"][sl] = ag, am, eg, em
        if "tok" in arrays:
            if "tok" in z:
                arrays["tok"][sl] = z["tok"]
            elif tok_recs is not None:
                with np.load(tok_recs[r["clip"]]["npz"]) as zt:
                    if len(zt["dec_t"]) != n or not np.allclose(zt["dec_t"], z["dec_t"], atol=1e-3):
                        raise ValueError(f"decision times of {r['clip']} differ between {dataset} and {tok_source}")
                    arrays["tok"][sl] = zt["tok"]
        if has_roi and "roi" in z:                       # align RoI tokens with the agent slots by track id
            ro, rt = z["roi"], z["roi_tid"]
            R_ = np.zeros((n, A, 2, ro.shape[-1]), np.float16)
            ok_ = np.zeros((n, A), bool)
            for k in range(n):
                pos = {int(t_): j for j, t_ in enumerate(rt[k]) if t_ >= 0}
                for a_ in range(A):
                    j = pos.get(int(at[k, a_]), -1) if at[k, a_] >= 0 else -1
                    if j >= 0:
                        R_[k, a_], ok_[k, a_] = ro[k, j], True
            arrays["roi"][sl], arrays["roi_ok"][sl] = R_, ok_
        if has_crop and "crop" in z:
            arrays["crop"][sl] = z["crop"]
        if has_crop_c and "crop_c" in z:
            arrays["crop_c"][sl] = z["crop_c"]
        if has_future and "future" in z:
            arrays["future"][sl] = z["future"]
        t = z["dec_t"].astype(float)
        te = math.inf if r.get("t_event") is None else float(r["t_event"])
        cens = float(r.get("censor") or (z["times"][-1] if len(z["times"]) else t.max()))
        ie, eb, cb = make_targets(t, np.full(n, te), np.full(n, max(cens, t.max())), DELTA, K)
        vec["t"][sl], vec["clip"][sl] = t, ci
        vec["seg"][sl] = z["dec_seg"] if "dec_seg" in z else 0
        vec["is_event"][sl], vec["event_bin"][sl], vec["censor_bin"][sl] = ie, eb, cb
        luma = z["ego"][:, 3]
        last = z["times"] >= z["times"][-1] - 2.0
        clips.append({k: r.get(k) for k in ("clip", "dataset", "split", "label", "t_event", "t_alert", "censor",
                                            "cv_crops", "timing", "weather", "ego", "duration")}
                     | {"luma_last2s": float(np.nanmean(luma[last])) * 255 if len(luma) else None,
                        "n_tracks": r.get("n_tracks"), "dec_start": off, "dec_end": off + n})
        off += n
    # partners j steps later in the same clip and segment (exact time match on the 0.2 s grid)
    for j in (1, 2, 5):
        p = np.full(M, -1, np.int64)
        for c in clips:
            s, e = c["dec_start"], c["dec_end"]
            tt, sg = vec["t"][s:e], vec["seg"][s:e]
            for k in range(e - s):
                cand = np.where((sg == sg[k]) & (np.abs(tt - (tt[k] + j * DELTA)) < 1e-3))[0]
                if len(cand):
                    p[s + k] = s + cand[0]
        vec[f"partner_j{j}"] = p
    for k, v in vec.items():
        np.save(os.path.join(cd, f"{k}.npy"), v)
    for v in arrays.values():
        v.flush()
    names = list(arrays) + list(vec)
    json.dump({"arrays": names, "clips": clips}, open(done + ".tmp", "w"))
    os.replace(done + ".tmp", done)
    if os.path.exists(lock):
        os.remove(lock)
    out = {k: np.load(os.path.join(cd, f"{k}.npy"), mmap_mode="r") for k in names}
    out["clips"] = clips
    return out


def assign_folds(clips, n_folds=5, seed=0):
    """Stratified (by label) fold id per clip."""
    rng = np.random.default_rng(seed)
    folds = np.zeros(len(clips), int)
    for lab in (0, 1):
        idx = np.array([i for i, c in enumerate(clips) if int(c["label"]) == lab])
        rng.shuffle(idx)
        folds[idx] = np.arange(len(idx)) % n_folds
    return folds
