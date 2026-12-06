"""One-pass preprocessing per clip: decode (10 fps) -> YOLO + ByteTrack + ego flow -> backbone tokens.

Datasets (all attached as Kaggle inputs):
  nexar_train  competition train/ videos + train.csv. Positives: segment [T_event - 10 s, T_event).
               Negatives: the last 10 s and a middle 10 s of the clip. Censoring time = clip end.
  nexar_test   competition test/ videos: whole clip; decisions in the last 2 s (the official score
               uses the last decision).
  dad          DAD zip, official training/testing split; time base 20 fps by frame index
               (clips are encoded at 25 fps); accident at frame 90 -> 4.5 s.
  ccd          CCD zips + splits/ccd_split.json (seeded 80/20); 10 fps; accident onset per clip.

Per clip, writes out/<dataset>/shard<k>/<clip>.npz with
  times (N,) frame times; ego (N, 4); trk_* arrays (one row per track observation);
  dec_t (M,) decision times; tok (M, 48, D) fp16 pooled backbone tokens
and appends one JSON line to out/<dataset>/shard<k>/index.jsonl (labels, event/alert/censor times).
Clips already present in index.jsonl are skipped (resumable).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import zipfile

import numpy as np

from common import T0, find_input, log, read_frames_av

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True, choices=["nexar_train", "nexar_test", "dad", "ccd"])
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--n_shards", type=int, default=1)
ap.add_argument("--split", default="all", help="dad/ccd: train | test | all")
ap.add_argument("--max_clips", type=int, default=0)
ap.add_argument("--stride", type=float, default=0.2, help="seconds between decisions")
ap.add_argument("--fps", type=float, default=10.0)
ap.add_argument("--win", type=int, default=16, help="frames per backbone window")
ap.add_argument("--backbone", default="facebook/vjepa2-vitl-fpc64-256")
ap.add_argument("--precision", default="half", choices=["half", "autocast", "fp32"])
ap.add_argument("--no_backbone", action="store_true")
ap.add_argument("--weights", default="yolo11s.pt")
ap.add_argument("--save_frames", action="store_true", help="also store 256x256 JPEG frames (fine-tuning)")
ap.add_argument("--out_name", default="", help="output dataset name (default: --dataset), e.g. dad_vmae")
ap.add_argument("--extras", action="store_true", help="M1 object-centric RoI tokens + M2 looming-guided foveated crop tokens")
ap.add_argument("--no_tok", action="store_true", help="do not store the pooled video tokens (use data.build tok_source)")
ap.add_argument("--n_agents", type=int, default=8)
ap.add_argument("--crop_center_too", action="store_true", help="also store a fixed ego-lane crop (ablation control)")
ap.add_argument("--crop_n", type=int, default=24, help="crop tokens kept: 24 (4x4 recent + 8 temporal) or 16 (4x4 recent)")
ap.add_argument("--future", action="store_true", help="M3: V-JEPA2 predictor rollout of the next 16 frames (48 pooled tokens)")
ap.add_argument("--out", required=True)
ap.add_argument("--time_limit", type=float, default=11.0)
a = ap.parse_args()

MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


# ------------------------------------------------------------------ clip lists
def nexar_clips(split):
    root = os.path.dirname(find_input("train.csv")) if split == "train" else os.path.dirname(find_input("test.csv"))
    import pandas as pd
    df = pd.read_csv(os.path.join(root, f"{split}.csv"))
    clips = []
    for r in df.itertuples():
        cid = f"{int(r.id):05d}"
        rec = {"clip": cid, "path": os.path.join(root, split, f"{cid}.mp4"), "dataset": f"nexar_{split}"}
        if split == "train":
            pos = int(r.target) == 1
            rec.update(label=int(pos), t_event=float(r.time_of_event) if pos else math.inf,
                       t_alert=float(r.time_of_alert) if pos else math.inf)
        clips.append(rec)
    return clips


def dad_clips(split):
    zp = find_input("Dachcam_dataset.zip.bin")
    names = sorted(n for n in zipfile.ZipFile(zp).namelist() if n.endswith(".mp4"))
    out = []
    for n in names:
        sp = "train" if "/training/" in n else "test"
        if split != "all" and sp != split:
            continue
        pos = "/positive/" in n
        out.append({"clip": f"{sp}_{'pos' if pos else 'neg'}_{os.path.basename(n)[:-4]}", "zip": zp, "member": n,
                    "dataset": "dad", "split": sp, "label": int(pos), "t_event": 4.5 if pos else math.inf,
                    "fps_override": 20.0})
    return out


def ccd_clips(split):
    meta = json.load(open(os.path.join(os.path.dirname(__file__), "splits", "ccd_split.json")))["clips"]
    zips = {"Crash-1500.zip.bin": find_input("Crash-1500.zip.bin"), "Normal.zip.bin": find_input("Normal.zip.bin")}
    out = []
    for sid, m in sorted(meta.items()):
        if split != "all" and m["split"] != split:
            continue
        pos = m["label"] == 1
        out.append({"clip": sid.replace("/", "_").replace(".mp4", ""), "zip": zips[m["archive"]], "member": m["member"],
                    "dataset": "ccd", "split": m["split"], "label": int(pos),
                    "t_event": m["onset_frame"] / 10.0 if pos else math.inf,
                    **({k: m[k] for k in ("timing", "weather", "ego")} if pos else {})})
    return out


# ------------------------------------------------------------------ backbone
class Backbone:
    """V-JEPA2 (default) or VideoMAE video encoder -> 48 pooled tokens per 16-frame window.

    Pooling: 2x2 spatial cells per temporal position (8 x 4 = 32 tokens) plus a 4x4 grid of the last
    two temporal positions (16 tokens). Adaptive average pooling equals exact block means for
    V-JEPA2's 16x16 grid and handles VideoMAE's 14x14 grid."""

    def __init__(self, rid, precision):
        import torch
        from transformers import AutoModel
        self.torch, self.precision = torch, precision
        self.kind = "videomae" if "videomae" in rid.lower() else "vjepa2"
        try:
            m = AutoModel.from_pretrained(rid, dtype=torch.float32, attn_implementation="sdpa")
        except Exception:  # noqa: BLE001
            m = AutoModel.from_pretrained(rid, dtype=torch.float32)
        m = m.cuda().eval()
        self.model = m.half() if precision == "half" else m
        self.size = 224 if self.kind == "videomae" else 256

    def tokens(self, clips16):
        """clips16: (B, T, H, W, 3) uint8 at self.size -> (B, 48, D) fp16 pooled tokens."""
        return self.pool48(self.grid(clips16)).half().cpu().numpy()

    def pool48(self, g5):
        """(B, tt, gs, gs, D) grid -> (B, 48, D): 2x2 cells per temporal position + 4x4 of the last 2 positions."""
        F = self.torch.nn.functional
        B, tt, gs, _, D = g5.shape
        g = g5.float().reshape(B * tt, gs, gs, D).permute(0, 3, 1, 2)
        coarse = F.adaptive_avg_pool2d(g, 2).view(B, tt, D, 4).permute(0, 1, 3, 2).reshape(B, tt * 4, D)
        recent = F.adaptive_avg_pool2d(g.view(B, tt, D, gs, gs)[:, -2:].mean(1), 4).view(B, D, 16).permute(0, 2, 1)
        return self.torch.cat([coarse, recent], 1)

    def pool_crop(self, g5):
        """Crop grid -> (B, 24, D): 4x4 of the last 2 temporal positions + the mean of every temporal position."""
        F = self.torch.nn.functional
        B, tt, gs, _, D = g5.shape
        g = g5.float()
        recent = F.adaptive_avg_pool2d(g[:, -2:].mean(1).permute(0, 3, 1, 2), 4).view(B, D, 16).permute(0, 2, 1)
        return self.torch.cat([recent, g.mean((2, 3))], 1)

    def future_grid(self, clips16):
        """M3: tokens of the NEXT 16 frames predicted by V-JEPA2's pretrained predictor from the observed 16.
        The encoder attends over all positions, so the unseen future positions are filled with the last
        observed frame (no future information enters). Returns (B, tt, gs, gs, D) on the GPU."""
        torch = self.torch
        x = (clips16.astype(np.float32) / 255.0 - MEAN) / STD
        x = torch.from_numpy(x).permute(0, 1, 4, 2, 3).cuda()
        x = torch.cat([x, x[:, -1:].repeat(1, x.shape[1], 1, 1, 1)], 1)
        x = x.half() if self.precision == "half" else x
        B, gs = x.shape[0], self.size // 16
        n_tok = gs * gs
        half_t = clips16.shape[1] // 2                              # tubelets observed
        ctx = torch.arange(0, half_t * n_tok, device="cuda").unsqueeze(0).repeat(B, 1)
        tgt = torch.arange(half_t * n_tok, 2 * half_t * n_tok, device="cuda").unsqueeze(0).repeat(B, 1)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=self.precision == "autocast"):
            h = self.model(pixel_values_videos=x, context_mask=[ctx], target_mask=[tgt]).predictor_output.last_hidden_state
        return h.view(B, half_t, gs, gs, h.shape[-1])

    def grid(self, clips16):
        """clips16: (B, T, H, W, 3) uint8 -> (B, tt, gs, gs, D) token grid on the GPU (fp16)."""
        torch = self.torch
        x = (clips16.astype(np.float32) / 255.0 - MEAN) / STD
        x = torch.from_numpy(x).permute(0, 1, 4, 2, 3).cuda()
        x = x.half() if self.precision == "half" else x
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=self.precision == "autocast"):
            if self.kind == "vjepa2":
                h = self.model.get_vision_features(pixel_values_videos=x)        # (B, T/2 * 16 * 16, D)
            else:
                h = self.model(pixel_values=x).last_hidden_state                 # (B, T/2 * 14 * 14, D)
        B, N, D = h.shape
        gs = self.size // 16
        return h.view(B, N // (gs * gs), gs, gs, D)


# ------------------------------------------------------------------ per clip
def extras_for(vid, frames, di, bb, W, H):
    """M1 + M2 for the decisions at frame indices `di` of one decoded segment.

    Agents: the top-n by collision-course score over the window (same rule as data.select_agents).
    M1 roi (M, n, 2, D): backbone tokens averaged inside each agent's box (enlarged 1.5x) on the 16x16 grid,
       for the last two temporal positions (now) and the first two (about 1.6 s earlier); roi_tid = track ids.
    M2 crop (M, 24, D): a second backbone pass on a square crop centred on the top agent (ego-lane centre if
       no agent is approaching), side max(0.35 H, 2.5 x box height), same 16-frame window.
    Also returns the pooled 48 video tokens from the same grid."""
    import cv2

    import data as D
    zs = {"times": vid["times"], "W": W, "H": H, "ego": vid["ego"]}
    rows = [(tr["id"], f, b, c, tr["cls_group"]) for tr in vid["tracks"] for f, b, c in zip(tr["frames"], tr["boxes"], tr["conf"])]
    if rows:
        zs.update(trk_id=np.array([r[0] for r in rows]), trk_frame=np.array([r[1] for r in rows]),
                  trk_box=np.array([r[2] for r in rows]), trk_conf=np.array([r[3] for r in rows]),
                  trk_cls=np.array([r[4] for r in rows]))
    feats, masks, tids = D._track_tables(zs)
    seg = np.zeros(len(vid["times"]), int)
    box_of = {tr["id"]: (tr["frames"], tr["boxes"]) for tr in vid["tracks"]}
    n = a.n_agents
    small = np.stack([cv2.resize(f, (bb.size, bb.size), interpolation=cv2.INTER_AREA) for f in frames])
    toks, rois, rtids, crops, cboxes, crops_c = [], [], [], [], [], []
    for b0 in range(0, len(di), 8):
        chunk = di[b0:b0 + 8]
        idx = np.clip(chunk[:, None] - np.arange(a.win - 1, -1, -1)[None, :], 0, None)
        g5 = bb.grid(small[idx])                                    # (B, tt, gs, gs, D) on the GPU
        toks.append(bb.pool48(g5).half().cpu().numpy())
        gs, Dm = g5.shape[2], g5.shape[-1]
        roi = np.zeros((len(chunk), n, 2, Dm), np.float16)
        rt = np.full((len(chunk), n), -1, np.int64)
        crop_wins, cb = [], []
        for bi, fi in enumerate(chunk):
            order, w, ok = D.select_agents(feats, masks, seg, int(fi), n, a.win)
            top_box, top_c = None, 0.0
            for j, row in enumerate(order):
                tid = int(tids[row])
                fr_, bx_ = box_of[tid]
                k = np.searchsorted(fr_, fi, side="right") - 1
                if k < 0:
                    continue
                x1, y1, x2, y2 = bx_[k]
                cx, cy, hw, hh = (x1 + x2) / 2, (y1 + y2) / 2, 0.75 * (x2 - x1), 0.75 * (y2 - y1)
                gx1, gx2 = int(np.clip(np.floor((cx - hw) / W * gs), 0, gs - 1)), int(np.clip(np.ceil((cx + hw) / W * gs), 1, gs))
                gy1, gy2 = int(np.clip(np.floor((cy - hh) / H * gs), 0, gs - 1)), int(np.clip(np.ceil((cy + hh) / H * gs), 1, gs))
                gx2, gy2 = max(gx2, gx1 + 1), max(gy2, gy1 + 1)
                cell = g5[bi, :, gy1:gy2, gx1:gx2].float().mean((1, 2))      # (tt, D)
                roi[bi, j, 0] = cell[-2:].mean(0).half().cpu().numpy()
                roi[bi, j, 1] = cell[:2].mean(0).half().cpu().numpy()
                rt[bi, j] = tid
                if j == 0:
                    cmax = float(np.max(np.where(masks[row, w] & ok, feats[row, w, D.IC], 0)))
                    top_box, top_c = (x1, y1, x2, y2), cmax
            if top_box is not None and top_c > 0.05:
                x1, y1, x2, y2 = top_box
                cx, cy, side = (x1 + x2) / 2, (y1 + y2) / 2, max(0.35 * H, 2.5 * (y2 - y1))
            else:
                cx, cy, side = W / 2, 0.58 * H, 0.35 * H
            side = min(side, H)
            X1 = int(np.clip(cx - side / 2, 0, W - side)); Y1 = int(np.clip(cy - side / 2, 0, H - side))
            S = int(side)
            cb.append((X1, Y1, X1 + S, Y1 + S))
            crop_wins.append(np.stack([cv2.resize(frames[f][Y1:Y1 + S, X1:X1 + S], (bb.size, bb.size), interpolation=cv2.INTER_AREA)
                                       for f in idx[bi]]))
        crops.append(bb.pool_crop(bb.grid(np.stack(crop_wins)))[:, :a.crop_n].half().cpu().numpy())
        if a.crop_center_too:                                     # fixed ego-lane crop, same size as the default
            S = int(0.35 * H); X1 = int(W / 2 - S / 2); Y1 = int(np.clip(0.58 * H - S / 2, 0, H - S))
            cwin = [np.stack([cv2.resize(frames[f][Y1:Y1 + S, X1:X1 + S], (bb.size, bb.size), interpolation=cv2.INTER_AREA)
                              for f in idx[bi]]) for bi in range(len(chunk))]
            crops_c.append(bb.pool_crop(bb.grid(np.stack(cwin)))[:, :a.crop_n].half().cpu().numpy())
        rois.append(roi); rtids.append(rt); cboxes.append(np.array(cb))
    ext = {"roi": np.concatenate(rois), "roi_tid": np.concatenate(rtids),
           "crop": np.concatenate(crops), "crop_box": np.concatenate(cboxes)}
    if a.crop_center_too:
        ext["crop_c"] = np.concatenate(crops_c)
    return np.concatenate(toks), ext


def decisions_for(rec, t0, t1):
    """Decision times on the grid t0 + k*stride (t0 = segment start + window), strictly before the event."""
    ts = np.arange(t0, t1 + 1e-6, a.stride)
    return ts[ts < rec.get("t_event", math.inf) - 1e-6]


def segments(rec, duration):
    if rec["dataset"] == "nexar_train":
        if rec["label"]:
            te = rec["t_event"]
            return [(max(0.0, te - 10.0), te)]
        mid = duration / 2
        segs = [(max(0.0, duration - 10.0), duration)]
        if duration > 25:
            segs.insert(0, (max(0.0, mid - 5.0), mid + 5.0))
        return segs
    return [(0.0, duration)]


def add_cv_crops(rec, duration):
    """Virtual test crops for Nexar cross-validation, following the official test construction:
    a positive gets a decision at T_event - o for o in {0.5, 1.0, 1.5} s when T_event - T_alert > o;
    a negative gets one seeded random decision per offset group inside its decoded segments."""
    if rec["label"]:
        te, ta = rec["t_event"], rec["t_alert"]
        rec["cv_crops"] = [(round(te - o, 4), o) for o in (0.5, 1.0, 1.5) if te - ta > o]
    else:
        rng = np.random.default_rng(int(rec["clip"]))
        segs = segments(rec, duration)
        crops = []
        for o in (0.5, 1.0, 1.5):
            s0, s1 = segs[int(rng.integers(len(segs)))]
            lo = s0 + (a.win - 1) / a.fps if s0 == 0 else s0
            crops.append((round(float(rng.uniform(lo, s1 - 0.05)), 4), o))
        rec["cv_crops"] = crops


def video_duration(path):
    import av
    with av.open(path) as c:
        s = c.streams.video[0]
        if s.duration is not None:
            return float(s.duration * s.time_base)
        return float(c.duration / 1e6) if c.duration else math.nan


def process(rec, yolo, bb, tmp_dir):
    import cv2

    import tracking
    path = rec.get("path")
    if path is None:
        with zipfile.ZipFile(rec["zip"]) as z:
            path = z.extract(rec["member"], tmp_dir)
    fpso = rec.get("fps_override")
    dur = video_duration(path) if fpso is None else None
    seg_list = segments(rec, dur) if dur is not None else [(0.0, math.inf)]
    if rec["dataset"] == "nexar_train":
        add_cv_crops(rec, dur)
    parts = []
    for (s0, s1) in seg_list:
        start = max(0.0, s0 - (a.win - 1) / a.fps) if rec["dataset"] == "nexar_train" else s0
        frames, times, cfps, wh = read_frames_av(path, a.fps, start, None if math.isinf(s1) else s1, fps_override=fpso)
        if len(frames) < 2:
            continue
        if math.isinf(s1):
            s1 = float(times[-1])
            dur = s1 if dur is None else dur
        vid = tracking.run_video(frames, times, yolo)
        if rec["dataset"] == "nexar_test":
            d0 = max(float(times[0]), float(times[-1]) - 2.0)
            dec_t = np.arange(float(times[-1]), d0 - 1e-6, -a.stride)[::-1]
        else:
            first_full = float(times[0]) + (a.win - 1) / a.fps if rec["dataset"] == "nexar_train" else float(times[0])
            lo = max(first_full, s0)
            dec_t = decisions_for(rec, lo, s1)
            extra = [t for t, _ in rec.get("cv_crops", []) if lo - 1e-6 <= t <= s1 + 1e-6]
            if extra:
                dec_t = np.unique(np.round(np.r_[dec_t, extra], 4))
        # frame index at or before each decision time
        di = np.clip(np.searchsorted(times, dec_t + 1e-6) - 1, 0, len(times) - 1)
        tok, ext = None, None
        if bb is not None and len(di) and a.extras:
            tok, ext = extras_for(vid, frames, di, bb, vid["W"], vid["H"])
            if a.no_tok:
                tok = None
        elif bb is not None and len(di):
            small = np.stack([cv2.resize(f, (bb.size, bb.size), interpolation=cv2.INTER_AREA) for f in frames])
            idx = np.clip(di[:, None] - np.arange(a.win - 1, -1, -1)[None, :], 0, None)   # pad by repeating frame 0
            tok = np.concatenate([bb.tokens(small[idx[b:b + 8]]) for b in range(0, len(idx), 8)])
            if a.future:
                fut = np.concatenate([bb.pool48(bb.future_grid(small[idx[b:b + 4]])).half().cpu().numpy()
                                      for b in range(0, len(idx), 4)])
                ext = {"future": fut}
        jpg = None
        if a.save_frames:
            enc = [cv2.imencode(".jpg", cv2.cvtColor(cv2.resize(f, (256, 256), interpolation=cv2.INTER_AREA),
                                                     cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])[1] for f in frames]
            jpg = np.array([e.tobytes() for e in enc], dtype=object)
        parts.append((vid, dec_t, di, tok, jpg, ext))
    if path != rec.get("path") and os.path.exists(path):
        os.remove(path)
    return parts, dur


def pack(parts):
    """Concatenate segments into flat arrays (segment id per frame/track row/decision)."""
    out = {k: [] for k in ("times", "ego", "seg", "dec_t", "dec_frame", "dec_seg", "tok",
                           "trk_id", "trk_frame", "trk_box", "trk_conf", "trk_cls", "jpg",
                           "roi", "roi_tid", "crop", "crop_box", "crop_c", "future")}
    off = 0
    for s, (vid, dec_t, di, tok, jpg, ext) in enumerate(parts):
        if ext is not None:
            for k in ("roi", "crop", "crop_box", "crop_c", "future"):
                if k in ext:
                    out[k].append(ext[k])
            if "roi_tid" in ext:
                out["roi_tid"].append(np.where(ext["roi_tid"] >= 0, ext["roi_tid"] + 100000 * s, -1))
        n = len(vid["times"])
        out["times"].append(vid["times"])
        out["ego"].append(vid["ego"])
        out["seg"].append(np.full(n, s))
        out["dec_t"].append(dec_t)
        out["dec_frame"].append(di + off)
        out["dec_seg"].append(np.full(len(dec_t), s))
        if tok is not None:
            out["tok"].append(tok)
        if jpg is not None:
            out["jpg"].append(jpg)
        for tr in vid["tracks"]:
            m = len(tr["frames"])
            out["trk_id"].append(np.full(m, tr["id"] + 100000 * s))
            out["trk_frame"].append(tr["frames"] + off)
            out["trk_box"].append(tr["boxes"])
            out["trk_conf"].append(tr["conf"])
            out["trk_cls"].append(np.full(m, tr["cls_group"]))
        off += n
    res = {}
    for k, v in out.items():
        if v:
            res[k] = np.concatenate(v)
    res["W"], res["H"] = parts[0][0]["W"], parts[0][0]["H"]
    return res


def main():
    ds = a.dataset
    clips = (nexar_clips("train") if ds == "nexar_train" else nexar_clips("test") if ds == "nexar_test"
             else dad_clips(a.split) if ds == "dad" else ccd_clips(a.split))
    clips = clips[a.shard::a.n_shards]
    if a.max_clips:
        clips = clips[:a.max_clips]
    od = os.path.join(a.out, a.out_name or ds, f"shard{a.shard}")
    os.makedirs(od, exist_ok=True)
    idx_path = os.path.join(od, "index.jsonl")
    done = set()
    if os.path.exists(idx_path):
        done = {json.loads(ln)["clip"] for ln in open(idx_path) if ln.strip()}
    log(f"{ds} shard {a.shard}/{a.n_shards}: {len(clips)} clips, {len(done)} done")

    import logging

    from ultralytics import YOLO
    from ultralytics.utils import LOGGER
    LOGGER.setLevel(logging.ERROR)
    yolo = YOLO(a.weights)
    bb = None if a.no_backbone else Backbone(a.backbone, a.precision)
    if bb is not None:                       # start-up check: abort at once if the backbone output is wrong
        probe = np.random.default_rng(0).integers(0, 255, (2, a.win, bb.size, bb.size, 3), dtype=np.uint8)
        tok = bb.tokens(probe)
        ok = tok.shape[:2] == (2, 48) and np.isfinite(tok.astype(np.float32)).all()
        log(f"backbone probe: shape {tok.shape}, finite {np.isfinite(tok.astype(np.float32)).all()}")
        if not ok:
            raise SystemExit("backbone probe failed")
    tmp = f"/tmp/clips_{ds}_{a.shard}"
    os.makedirs(tmp, exist_ok=True)
    n_new, t_start, fails = 0, time.time(), 0
    for rec in clips:
        if rec["clip"] in done:
            continue
        if (time.time() - T0) / 3600 > a.time_limit - 0.1:
            log("time limit reached")
            break
        try:
            parts, dur = process(rec, yolo, bb, tmp)
        except Exception as e:  # noqa: BLE001
            import traceback
            fails += 1
            log("FAILED", rec["clip"], traceback.format_exc()[-1500:] if fails <= 2 else repr(e)[:300])
            if fails >= 5 and n_new == 0 or fails >= 25:
                raise SystemExit(f"aborting after {fails} failures")
            continue
        fails = 0
        if not parts:
            log("no frames", rec["clip"])
            continue
        arr = pack(parts)
        np.savez(os.path.join(od, f"{rec['clip']}.npz"), **{k: v for k, v in arr.items() if k != "jpg"})
        if "jpg" in arr:
            np.save(os.path.join(od, f"{rec['clip']}.jpg.npy"), arr["jpg"], allow_pickle=True)
        meta = {k: (None if isinstance(v, float) and math.isinf(v) else v) for k, v in rec.items()
                if k not in ("path", "zip")}
        meta.update(duration=dur, censor=dur, n_frames=int(len(arr["times"])), n_dec=int(len(arr["dec_t"])),
                    n_tracks=int(len(np.unique(arr["trk_id"]))) if "trk_id" in arr else 0)
        with open(idx_path, "a") as f:
            f.write(json.dumps(meta) + "\n")
        n_new += 1
        if n_new % 25 == 0:
            el = time.time() - t_start
            log(f"{n_new} clips, {el / n_new:.1f} s/clip")
    log(f"done: {n_new} new clips in {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
