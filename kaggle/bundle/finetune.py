"""Fine-tune the last k V-JEPA2 blocks together with a head (LOOM-HAZ or a baseline) on Nexar train,
then predict Nexar test (scored locally with solution.csv) or a cross-validation fold; or on DAD's
official training split (10 % inner validation, as in train_head.py, selects the epoch and h*), then
predict and score DAD's testing split.

Video windows (16 frames, 10 fps, 256x256) are decoded from the JPEG frames stored by
preprocess.py --save_frames; agents and ego come from the data.py cache of the same decisions, so
the only difference from the frozen-feature runs is that the backbone's last blocks are trained.
fp32 master weights, fp16 autocast with GradScaler, gradient checkpointing (T4 has no bf16).
Each epoch uses a balanced subset: all decisions of positive clips within 3.5 s of the event, plus an
equal number of randomly drawn other decisions.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import data as D
from common import T0, log

ap = argparse.ArgumentParser()
ap.add_argument("--method", default="loomhaz", choices=["loomhaz", "b1_probe", "b4_riskprop", "b3_top"])
ap.add_argument("--no_decomposed", action="store_true", help="loomhaz: agents as tokens, but one pooled hazard (ablation)")
ap.add_argument("--protocol", default="nexar_full", choices=["nexar_full", "nexar_cv", "dad"])
ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--data", default="/kaggle/input")
ap.add_argument("--backbone", default="facebook/vjepa2-vitl-fpc64-256")
ap.add_argument("--train_blocks", type=int, default=4)
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--per_epoch", type=int, default=12000)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--lr_head", type=float, default=3e-4)
ap.add_argument("--lr_bb", type=float, default=2e-5)
ap.add_argument("--td", type=float, default=0.5)
ap.add_argument("--h_b", type=float, default=1.5)
ap.add_argument("--workers", type=int, default=3)
ap.add_argument("--max_agents", type=int, default=8)
ap.add_argument("--agent_drop", type=float, default=0.2)
ap.add_argument("--pool", default="p48", choices=["p48", "rich", "full"], help="token pooling fed to the head: 48 pooled tokens, "
                "or 352 (tubelets 0-5 at 4x4 + mean of the last 2 tubelets at full 16x16)")
ap.add_argument("--video_only", action="store_true", help="loomhaz: hazard head on video tokens only (no agents / ego)")
ap.add_argument("--set_name", default="", help="preprocessed dataset to train on (default: dad / nexar_train)")
ap.add_argument("--neg_event_free", action="store_true", help="clips without an event are event-free over the whole horizon")
ap.add_argument("--head", default="loomhaz", choices=["loomhaz", "badas"],
                help="badas: BADAS-Open head (attentive probe, 12 queries x 64, over all 2048 patch tokens + 3-layer "
                     "MLP 768, GELU, LayerNorm, dropout 0.1); b1_probe -> 1 BCE logit, loomhaz/b3_top -> K logits")
ap.add_argument("--wd", type=float, default=0.05)
ap.add_argument("--clip_norm", type=float, default=1.0)
ap.add_argument("--cosine", action="store_true", help="cosine learning-rate schedule over all steps")
ap.add_argument("--aug", action="store_true", help="BADAS-style weather / lighting augmentation (one draw per window)")
ap.add_argument("--speeds", default="1", help="time-rescaling: playback speeds s (window frames s x 0.1 s apart); "
                "labels are transported (apparent time-to-event = real / s)")
ap.add_argument("--speed_p", type=float, default=0.5, help="probability of a speed other than 1 per training window")
ap.add_argument("--no_transport", action="store_true", help="ablation: speed augmentation with the labels left at real time "
                "(no transport of time-to-event / censoring)")
ap.add_argument("--eqv", type=float, default=0.0, help="scale-invariance consistency weight: F(x_s, h) = F(x_1, s h); "
                "each item is a pair (x_1, x_s), s > 1")
ap.add_argument("--tta_speeds", default="", help="test-time: real-horizon risk averaged over speeds, F(x, h) = mean_s F(x_s, h/s)")
ap.add_argument("--extra_sets", default="", help="multi-source training (Nexar protocols): extra preprocessed sets as "
                "name:split[,name:split], e.g. dad_x:train,ccd:train; decoded frames are cached on local disk")
ap.add_argument("--extra_frac", type=float, default=0.33, help="share of each epoch's training windows drawn from the extra sets")
ap.add_argument("--extra_neg_ratio", type=float, default=1.0, help="negative clips kept per positive clip in each extra set")
ap.add_argument("--extra_ego_only", action="store_true", help="CCD: drop crashes that do not involve the ego vehicle")
ap.add_argument("--src_align", default="none", choices=["none", "shift", "warp", "bias"],
                help="multi-source, multi-horizon (b3_top) heads: map each extra set's event-time convention onto Nexar's. "
                     "The head predicts Nexar-time risk F(h); a decision of source s is scored with F_s(h) = F(a_s h + b_s). "
                     "shift: learn b_s (a_s = 1); warp: learn a_s and b_s; bias: free per-source logit offset per horizon "
                     "(unstructured control). Nexar keeps a = 1, b = 0")
ap.add_argument("--lr_align", type=float, default=5e-3, help="learning rate of the alignment parameters (no weight decay)")
ap.add_argument("--frame_cache", default="/tmp/ft_frames")
ap.add_argument("--no_ckpt", action="store_true", help="do not save a checkpoint (end-to-end runs: 1.2 GB each)")
ap.add_argument("--run", default="")
ap.add_argument("--out", required=True)
ap.add_argument("--time_limit", type=float, default=11.0)
a = ap.parse_args()
torch.manual_seed(a.seed)
np.random.seed(a.seed)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
AMP = DEV == "cuda"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)
DELTA, K = D.DELTA, D.K


# ------------------------------------------------------------------ frames
class Frames:
    """JPEG frames of every clip, decoded on demand; window = 16 frames ending at the decision frame,
    padded with the first frame of the same segment (as in preprocess.py)."""

    def __init__(self, clips):
        self.clips = clips
        self.cache = {}
        self.keep_all = False

    @classmethod
    def _load_item(cls, c):
        base = c["npz"][:-4]
        with np.load(c["npz"]) as z:
            seg, dfr, n_fr = z["seg"], z["dec_frame"], len(z["times"])
        if os.path.exists(base + ".jpg.npy"):
            jpg = np.load(base + ".jpg.npy", allow_pickle=True)
        elif c.get("cache") and os.path.exists(c["cache"]):
            jpg = np.load(c["cache"], allow_pickle=True)
        else:
            jpg = cls._decode_video(c, n_fr)
        return jpg, seg, dfr

    def _load(self, ci):
        if ci not in self.cache:
            self.cache[ci] = self._load_item(self.clips[ci])
            if len(self.cache) > 64 and not self.keep_all:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[ci]

    def preload(self, cis, workers=4):
        """Decode the given clips once, in parallel, and keep them (short clips such as DAD's: ~1 GB)."""
        import multiprocessing as mp
        todo = [int(ci) for ci in cis if int(ci) not in self.cache]
        t = time.time()
        with mp.get_context("fork").Pool(workers) as pool:
            for ci, item in zip(todo, pool.imap(Frames._load_item, [self.clips[ci] for ci in todo], chunksize=4)):
                self.cache[ci] = item
        self.keep_all = True
        log(f"preloaded {len(todo)} clips in {time.time() - t:.0f} s")

    @staticmethod
    def _decode_video(c, n_fr):
        """Frames were not stored (Nexar test): decode the competition video exactly as preprocess.py did
        (10 fps from t = 0, INTER_AREA resize to 256, JPEG quality 90) so inputs match training."""
        import cv2

        from common import find_input, read_frames_av
        if c["dataset"] == "dad":                   # as preprocess.py: whole clip, 20 fps time base by frame index
            import zipfile
            with zipfile.ZipFile(find_input("Dachcam_dataset.zip.bin")) as z:
                path = z.extract(c["member"], f"/tmp/dad_ft_{os.getpid()}")
            frames, _, _, _ = read_frames_av(path, 10.0, 0.0, None, fps_override=20.0)
            os.remove(path)
        elif c["dataset"] == "ccd":                 # as preprocess.py: whole clip, container timestamps, 10 fps
            import zipfile
            arch = "Crash-1500.zip.bin" if c["clip"].startswith("Crash") else "Normal.zip.bin"
            with zipfile.ZipFile(find_input(arch)) as z:
                path = z.extract(c["member"], f"/tmp/ccd_ft_{os.getpid()}")
            frames, _, _, _ = read_frames_av(path, 10.0, 0.0, None)
            os.remove(path)
        else:
            split = "test" if c["dataset"] == "nexar_test" else "train"
            root = os.path.dirname(find_input(f"{split}.csv"))
            frames, _, _, _ = read_frames_av(os.path.join(root, split, f"{c['clip']}.mp4"), 10.0, 0.0, None)
        frames = frames[:n_fr]
        enc = [cv2.imencode(".jpg", cv2.cvtColor(cv2.resize(f, (256, 256), interpolation=cv2.INTER_AREA),
                                                 cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
               for f in frames]
        if len(enc) != n_fr:
            raise RuntimeError(f"clip {c['clip']}: decoded {len(enc)} frames, index has {n_fr}")
        return np.array(enc, dtype=object)

    @staticmethod
    def cache_one(c):
        """Decode one clip into its disk cache (c["cache"]); a lock file lets the other GPU lane skip it.
        Returns 'done', 'busy' (the other lane has it) or an error message."""
        p = c["cache"]
        if os.path.exists(p) or os.path.exists(c["npz"][:-4] + ".jpg.npy"):
            return "done"
        lock = p + ".lock"
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            return "busy"
        try:
            with np.load(c["npz"]) as z:
                n_fr = len(z["times"])
            jpg = Frames._decode_video(c, n_fr)
            tmp = p[:-8] + f".tmp{os.getpid()}.npy"
            np.save(tmp, jpg, allow_pickle=True)
            os.replace(tmp, p)
            return "done"
        except Exception as e:                       # noqa: BLE001 (a broken clip is dropped, not fatal)
            return f"{c['clip']}: {type(e).__name__}: {e}"
        finally:
            if os.path.exists(lock):
                os.remove(lock)

    @staticmethod
    def cache_all(clips, workers=4, max_wait=7200):
        """Fill the disk cache for clips; both GPU lanes call this and share the work. Returns failed clip ids."""
        import multiprocessing as mp
        t = time.time()
        order = clips[::-1] if os.environ.get("CUDA_VISIBLE_DEVICES", "0").startswith("1") else clips
        with mp.get_context("fork").Pool(workers) as pool:
            res = list(pool.imap_unordered(Frames.cache_one, order, chunksize=2))
        failed = {r.split(":")[0] for r in res if r not in ("done", "busy")}
        for r in [r for r in res if r not in ("done", "busy")][:5]:
            log("frame cache error", r)
        while time.time() - t < max_wait:            # clips the other lane is decoding
            left = [c for c in clips if c["clip"] not in failed and not os.path.exists(c["cache"])
                    and not os.path.exists(c["npz"][:-4] + ".jpg.npy")]
            if not left:
                break
            for c in left:                           # stale or released locks: decode here
                lk = c["cache"] + ".lock"
                if not os.path.exists(lk) or time.time() - os.path.getmtime(lk) > 900:
                    if os.path.exists(lk):
                        os.remove(lk)
                    r = Frames.cache_one(c)
                    if r not in ("done", "busy"):
                        failed.add(c["clip"])
            time.sleep(5)
        log(f"frame cache: {len(clips)} clips ready in {time.time() - t:.0f} s, {len(failed)} failed")
        return failed

    def window(self, ci, k_local, T=16, s=1.0, allowed=(1.0,)):
        """T frames ending at the decision frame, s x 0.1 s apart (playback speed s). If the segment holds
        too little history for s, the largest allowed speed that fits is used. Returns (frames, s used)."""
        import io

        from PIL import Image
        jpg, seg, dfr = self._load(ci)
        fi = int(dfr[k_local])
        first = int(np.argmax(seg == seg[fi]))
        if s != 1.0 and np.floor(s * (T - 1) + 0.5) > fi - first:
            fit = [x for x in allowed if np.floor(x * (T - 1) + 0.5) <= fi - first]
            s = max(fit) if fit else 1.0
        off = np.floor(s * np.arange(T - 1, -1, -1) + 0.5).astype(int)
        idx = np.clip(fi - off, first, None)
        return np.stack([np.asarray(Image.open(io.BytesIO(jpg[i])).convert("RGB")) for i in idx]), float(s)


class WindowSet(torch.utils.data.Dataset):
    """speeds: per-item playback speed (drawn in the main process, so workers do not share a random stream);
    pair_speeds: if given, each item also returns the same decision at that speed ("win2", "s2")."""

    def __init__(self, arr, idx, frames, need_partner, js=(1, 2, 5), speeds=None, pair_speeds=None, allowed=(1.0,)):
        self.arr, self.idx, self.frames, self.need_partner, self.js = arr, np.asarray(idx), frames, need_partner, js
        self.start = np.array([c["dec_start"] for c in arr["clips"]])
        self.speeds = np.ones(len(self.idx)) if speeds is None else np.asarray(speeds, float)
        self.pair_speeds, self.allowed = pair_speeds, tuple(allowed)

    def __len__(self):
        return len(self.idx)

    def item(self, g, s=1.0):
        ci = int(self.arr["clip"][g])
        win, s = self.frames.window(ci, g - self.start[ci], s=s, allowed=self.allowed)
        return torch.from_numpy(win), s

    def __getitem__(self, i):
        g = int(self.idx[i])
        win, s = self.item(g, self.speeds[i])
        out = {"win": win, "g": g, "s": s}
        if self.pair_speeds is not None:
            out["win2"], out["s2"] = self.item(g, float(self.pair_speeds[i]))
        if self.need_partner:
            j = int(np.random.choice(self.js))
            p = int(self.arr[f"partner_j{j}"][g])
            out["j"] = j if p >= 0 else 0
            out["pwin"] = self.item(p)[0] if p >= 0 else torch.zeros_like(win)
            out["p"] = max(p, 0)
        return out


# ------------------------------------------------------------------ model
class _FakeVJEPA(nn.Module):
    """Stand-in with V-JEPA2's interface (encoder.layer, config.hidden_size, get_vision_features) for tests."""

    def __init__(self, d=32):
        super().__init__()
        self.config = type("C", (), {"hidden_size": d})()
        self.patch = nn.Conv3d(3, d, kernel_size=(2, 16, 16), stride=(2, 16, 16))
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList(nn.Linear(d, d) for _ in range(6))

    def get_vision_features(self, pixel_values_videos):
        x = self.patch(pixel_values_videos.permute(0, 2, 1, 3, 4))          # (B, d, T/2, 16, 16)
        h = x.flatten(2).transpose(1, 2)
        for lyr in self.encoder.layer:
            h = h + torch.tanh(lyr(h))
        return h


class Backbone(nn.Module):
    def __init__(self, rid, train_blocks, pool="p48"):
        super().__init__()
        self.pool = pool
        if os.environ.get("LOOMHAZ_FAKE_BACKBONE"):        # tests only: same interface, tiny network
            self.m = _FakeVJEPA()
        else:
            from transformers import AutoModel
            self.m = AutoModel.from_pretrained(rid, dtype=torch.float32, attn_implementation="sdpa")
        for p in self.m.parameters():
            p.requires_grad_(False)
        layers = list(self.m.encoder.layer)
        if train_blocks >= len(layers):                  # end-to-end (BADAS): every backbone parameter
            for p in self.m.parameters():
                p.requires_grad_(True)
        for blk in layers[-train_blocks:]:
            for p in blk.parameters():
                p.requires_grad_(True)
        for name, p in self.m.encoder.named_parameters():
            if "layernorm" in name.split(".")[0] or name.startswith("layernorm"):
                p.requires_grad_(True)
        if hasattr(self.m, "gradient_checkpointing_enable"):
            try:
                self.m.gradient_checkpointing_enable()
            except Exception:  # noqa: BLE001
                pass

    def forward(self, win_uint8):
        """(B, T, H, W, 3) uint8 -> (B, 48, D) pooled tokens (same pooling as preprocess.py)."""
        x = win_uint8.permute(0, 1, 4, 2, 3).float().div(255.0)
        x = (x - MEAN.to(x.device)) / STD.to(x.device)
        h = self.m.get_vision_features(pixel_values_videos=x)
        B, N, Dm = h.shape
        if self.pool == "full":                  # BADAS: all 2 x 16 x 16 tubelet tokens
            return h
        tt = N // 256
        g = h.view(B, tt, 16, 16, Dm)
        coarse = g.view(B, tt, 2, 8, 2, 8, Dm).mean((3, 5)).reshape(B, tt * 4, Dm)
        if self.pool == "rich":                  # as surprise.py's 'rich' tokens
            coarse4 = g[:, :tt - 2].reshape(B, tt - 2, 4, 4, 4, 4, Dm).mean((3, 5)).reshape(B, (tt - 2) * 16, Dm)
            return torch.cat([coarse4, g[:, -2:].mean(1).reshape(B, 256, Dm)], 1)
        recent = g[:, -2:].mean(1).view(B, 4, 4, 4, 4, Dm).mean((2, 4)).reshape(B, 16, Dm)
        return torch.cat([coarse, recent], 1)


class BadasHead(nn.Module):
    """BADAS-Open head (Goldshmidt et al., arXiv 2510.14876, Sec. 3.2): attentive probe with M = 12 learned
    queries, A = softmax(Q X^T / sqrt(D)), features A X W (d = 64 each, concatenated to 768), then a
    three-layer MLP (hidden 768, GELU, LayerNorm, dropout 0.1)."""

    def __init__(self, D, n_out=1, M=12, d=64, hidden=768, out_bias=0.0):
        super().__init__()
        self.q = nn.Parameter(torch.randn(M, D) * 0.02)
        self.w = nn.Linear(D, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(M * d, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.1),
                                 nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.1),
                                 nn.Linear(hidden, n_out))
        nn.init.constant_(self.mlp[-1].bias, out_bias)

    def forward(self, x):
        x = x.float()
        att = torch.softmax(torch.einsum("md,bnd->bmn", self.q, x) / x.shape[-1] ** 0.5, dim=-1)
        f = self.w(torch.einsum("bmn,bnd->bmd", att, x)).flatten(1)
        return self.mlp(f)


def augment(win, tile=1):
    """BADAS-style weather / lighting augmentation on a uint8 batch (B, T, H, W, 3), one draw per window:
    brightness / contrast / saturation jitter, fog (blend towards light grey) and night (gamma darkening).
    tile > 1: the batch is tile stacked views of the same B / tile windows, which share one draw."""
    x = win.float() / 255.0
    B = x.shape[0] // tile
    r = lambda lo, hi: torch.empty(B, 1, 1, 1, 1, device=x.device).uniform_(lo, hi).repeat(tile, 1, 1, 1, 1)
    on = lambda p: (torch.rand(B, 1, 1, 1, 1, device=x.device) < p).float().repeat(tile, 1, 1, 1, 1)
    j = on(0.8)
    x = x * (1 + j * (r(0.7, 1.3) - 1))                                           # brightness
    m = x.mean((1, 2, 3, 4), keepdim=True)
    x = (x - m) * (1 + j * (r(0.7, 1.3) - 1)) + m                                 # contrast
    g = x.mean(-1, keepdim=True)
    x = (x - g) * (1 + j * (r(0.6, 1.4) - 1)) + g                                 # saturation
    f = on(0.2) * r(0.15, 0.45)
    x = x * (1 - f) + 0.75 * f                                                    # fog
    n = on(0.15)
    x = n * (x.clamp(0, 1) ** 1.8 * 0.6) + (1 - n) * x                            # night
    return (x.clamp(0, 1) * 255).round().to(torch.uint8)


def interp_curve(Fc, pos):
    """Incidence F at fractional bin positions pos (B, P) from bin-edge values Fc (B, K) at k = 1..K, with
    F(0) = 0 and linear interpolation; pos must lie in [0, K]."""
    Fe = torch.cat([torch.zeros_like(Fc[:, :1]), Fc], 1)
    lo = pos.floor().long().clamp(0, Fc.shape[1] - 1)
    w = (pos - lo.float()).clamp(0, 1)
    return Fe.gather(1, lo) * (1 - w) + Fe.gather(1, lo + 1) * w


def scale_consistency(F1, Fs, s):
    """Scale invariance of the real-time risk: F(x_s, h) = F(x_1, s h) at every bin edge with s h <= K delta.
    F1, Fs: (B, K) incidence curves of the same decisions at speed 1 and speed s (B,), s >= 1."""
    K = F1.shape[1]
    k = torch.arange(1, K + 1, device=F1.device, dtype=torch.float32)[None]
    pos = s[:, None].float() * k
    ok = (pos <= K + 1e-6).float()
    tgt = interp_curve(F1, pos.clamp(max=K))
    return (((Fs - tgt) ** 2) * ok).sum() / ok.sum().clamp_min(1)


class SourceAlign(nn.Module):
    """Per-source timing alignment for multi-source training. Source 0 (the target set, Nexar) defines the horizon
    scale; for source s > 0 the Nexar-time incidence F (B, K, at h = k delta) is read at h' = a_s h + b_s, so the
    extra sets' labels supervise the same risk function under their own event-time convention."""

    def __init__(self, n_src, K, mode):
        super().__init__()
        self.mode, self.K = mode, K
        self.log_a = nn.Parameter(torch.zeros(n_src + 1))
        self.b = nn.Parameter(torch.zeros(n_src + 1))      # seconds
        self.bias = nn.Parameter(torch.zeros(n_src + 1, K))

    def params(self):
        m = torch.zeros_like(self.b); m[1:] = 1.0                # source 0 is fixed at a = 1, b = 0
        a_ = torch.exp(self.log_a * m) if self.mode == "warp" else torch.ones_like(self.b)
        return a_, self.b * m

    def forward(self, logits, src):
        """Logits (B, K) of the target-convention curve -> (logits in each row's own convention, valid mask (B, K))."""
        src = torch.as_tensor(src, device=logits.device, dtype=torch.long)
        ok = torch.ones_like(logits)
        if self.mode == "bias":
            return logits + self.bias[src] * (src > 0).float()[:, None], ok
        a_, b_ = self.params()
        k = torch.arange(1, self.K + 1, device=logits.device, dtype=torch.float32)[None]
        pos = a_[src][:, None] * k + b_[src][:, None] / DELTA
        ok = (pos <= self.K + 1e-6).float()                     # beyond the predicted horizon: no supervision
        # linear interpolation with F(0) = 0. Not interp_curve: its clamp on the weight has zero gradient at whole
        # bin positions, which is exactly where a = 1, b = 0 starts, so the alignment would never move
        Fe = torch.cat([torch.zeros_like(logits[:, :1]), torch.sigmoid(logits)], 1)
        pc = pos.clamp(0, self.K)
        lo = pc.detach().floor().long().clamp(0, self.K - 1)
        w = pc - lo.float()
        p = (Fe.gather(1, lo) * (1 - w) + Fe.gather(1, lo + 1) * w).clamp(1e-4, 1 - 1e-4)
        own = (src == 0)[:, None]
        return torch.where(own, logits, torch.log(p) - torch.log1p(-p)), torch.where(own, torch.ones_like(ok), ok)

    def summary(self, names):
        a_, b_ = self.params()
        if self.mode == "bias":
            return {n: [round(float(x), 3) for x in self.bias[i + 1]] for i, n in enumerate(names)}
        return {n: {"a": round(float(a_[i + 1]), 4), "b": round(float(b_[i + 1]), 4)} for i, n in enumerate(names)}


def tta_curve(curves_by_speed, speeds_by_row):
    """Real-horizon risk averaged over playback speeds: F(x, h) = mean_s F(x_s, h / s), (B, K).
    curves_by_speed: list of (B, K) curves; speeds_by_row: list of (B,) speeds actually used (>= 1)."""
    out = 0
    for Fc, s in zip(curves_by_speed, speeds_by_row):
        Fc = torch.as_tensor(np.asarray(Fc), dtype=torch.float32)
        s = torch.as_tensor(np.asarray(s), dtype=torch.float32)
        K = Fc.shape[1]
        pos = torch.arange(1, K + 1, dtype=torch.float32)[None] / s[:, None]
        out = out + interp_curve(Fc, pos)
    return (out / len(curves_by_speed)).numpy()


def main():
    from loomhaz.model import LoomHaz
    from loomhaz.survival import balanced_weights, incidence_curve, std_consistency, survival_nll
    run = a.run or f"ft_{a.protocol}_{a.method}_f{a.fold}_s{a.seed}"
    od = os.path.join(a.out, "runs", run)
    if os.path.exists(os.path.join(od, "metrics.json")):
        log("already done", run)
        return
    os.makedirs(od, exist_ok=True)
    roots = [x for x in a.data.split(",") if x]
    dsname = a.set_name or ("dad" if a.protocol == "dad" else "nexar_train")
    tr = D.build(roots, dsname, need_tokens=True)
    recs = {r["clip"]: r for r in D.index_records(roots, dsname)}
    for c in tr["clips"]:
        c["npz"] = recs[c["clip"]]["npz"]
        c["member"] = recs[c["clip"]].get("member")
    C0, M0 = len(tr["clips"]), len(tr["t"])          # target-set clips / decisions come first
    if a.extra_sets:                                 # multi-source training: append the extra sets' decisions
        assert a.protocol != "dad" and a.head == "badas" and a.td == 0 and a.method != "b4_riskprop", \
            "extra sets: Nexar protocols, BADAS head, no partner-based losses"
        tr = dict(tr)
        for spec in a.extra_sets.split(","):
            name, split = spec.split(":")
            xr_all = [r for r in D.index_records(roots, name) if r.get("split") == split
                      and not (a.extra_ego_only and r.get("dataset") == "ccd" and int(r["label"]) == 1 and r.get("ego") == "No")]
            pos = [r["clip"] for r in xr_all if int(r["label"]) == 1]
            neg = [r["clip"] for r in xr_all if int(r["label"]) == 0]
            keep_neg = np.random.default_rng(0).choice(neg, min(len(neg), int(round(a.extra_neg_ratio * len(pos)))), replace=False)
            keep = set(pos) | set(keep_neg.tolist())
            xr = D.build(roots, name, need_tokens=False, clip_filter=lambda r, keep=keep: r["clip"] in keep)
            xrecs = {r["clip"]: r for r in xr_all if r["clip"] in keep}
            Mx, Cx = len(tr["t"]), len(tr["clips"])
            for k in ("t", "seg", "is_event", "event_bin", "censor_bin"):
                tr[k] = np.concatenate([np.asarray(tr[k]), np.asarray(xr[k])])
            tr["clip"] = np.concatenate([np.asarray(tr["clip"]), np.asarray(xr["clip"]) + Cx])
            for j in (1, 2, 5):
                px = np.asarray(xr[f"partner_j{j}"])
                tr[f"partner_j{j}"] = np.concatenate([np.asarray(tr[f"partner_j{j}"]), np.where(px >= 0, px + Mx, -1)])
            for c in xr["clips"]:
                r = xrecs[c["clip"]]
                tr["clips"].append(dict(c, dec_start=c["dec_start"] + Mx, dec_end=c["dec_end"] + Mx, npz=r["npz"],
                                        member=r.get("member"), source=name,
                                        cache=os.path.join(a.frame_cache, f"{c['dataset']}_{c['clip']}.jpg.npy")))
            recs.update(xrecs)
            log(f"extra set {name}:{split}: {len(xr['clips'])} clips ({len(pos)} positive), {len(xr['t'])} decisions")
        os.makedirs(a.frame_cache, exist_ok=True)
        failed = Frames.cache_all(tr["clips"][C0:], workers=a.workers + 1)
    SRC = [spec.split(":")[0] for spec in a.extra_sets.split(",")] if a.extra_sets else []
    src_g = np.zeros(len(tr["t"]), np.int64)          # source of every decision: 0 = target set, i = i-th extra set
    for c in tr["clips"][C0:]:
        src_g[c["dec_start"]:c["dec_end"]] = 1 + SRC.index(c["source"])
    if a.src_align != "none":
        assert SRC and a.method == "b3_top", "--src_align: extra sets and a multi-horizon BCE head (b3_top)"
    rng = np.random.default_rng(a.seed)
    val_c, test_c = [], []
    if a.protocol == "dad":
        # same inner validation draw as train_head.py (first use of the seeded generator)
        tr_c = np.array([i for i, c in enumerate(tr["clips"]) if c.get("split") == "train"])
        labs = np.array([int(tr["clips"][i]["label"]) for i in tr_c])
        val_c = np.concatenate([rng.choice(tr_c[labs == l], max(1, int(0.1 * (labs == l).sum())), replace=False)
                                for l in (0, 1)])
        tr_c = np.setdiff1d(tr_c, val_c).tolist()
        test_c = [i for i, c in enumerate(tr["clips"]) if c.get("split") == "test"]
        folds = None
    else:
        folds = D.assign_folds(tr["clips"][:C0], 5, seed=0)
        tr_c = [i for i in range(len(folds)) if a.protocol == "nexar_full" or folds[i] != a.fold]
    dec = lambda arr, cs: np.concatenate([np.arange(arr["clips"][i]["dec_start"], arr["clips"][i]["dec_end"]) for i in cs])
    pool = dec(tr, tr_c)
    t_ev = np.array([np.inf if c["t_event"] is None else c["t_event"] for c in tr["clips"]])
    clip_label = np.array([int(c["label"]) for c in tr["clips"]])
    u = t_ev[np.asarray(tr["clip"])[pool]] - np.asarray(tr["t"])[pool]
    near = pool[u < 3.5]
    other = np.setdiff1d(pool, near)
    xc = [i for i in range(C0, len(tr["clips"])) if tr["clips"][i]["clip"] not in failed] if a.extra_sets else []
    if xc:                                           # extra-set windows: anticipation only (none at or after the event)
        xpool = dec(tr, xc)
        ux = t_ev[np.asarray(tr["clip"])[xpool]] - np.asarray(tr["t"])[xpool]
        near_x, other_x = xpool[(ux >= 0) & (ux < 3.5)], xpool[ux >= 3.5]
        log(f"extra pool: {len(xc)} clips, {len(near_x)} near-event and {len(other_x)} other decisions")
    is_hazard = a.method == "loomhaz"
    use_ag = is_hazard and not a.video_only and a.head == "loomhaz"
    is_top = a.method == "b3_top"                    # TOP: one logit per horizon bin, multi-horizon BCE
    multi = is_hazard or is_top                      # outputs a curve over horizons
    SP = [float(x) for x in a.speeds.split(",") if x]
    SP_UP = [x for x in SP if x != 1.0]
    TTA = [float(x) for x in a.tta_speeds.split(",") if x]
    if SP_UP or a.eqv > 0:
        assert a.td == 0 and a.method != "b4_riskprop", "time-rescaling: partner-based losses use speed-1 partners"
    if a.eqv > 0:
        assert multi and SP_UP, "--eqv needs a multi-horizon head and speeds > 1"
    # censoring time per clip (as data.py), for labels transported to other playback speeds
    cens_c = np.zeros(len(tr["clips"]))
    t_all = np.asarray(tr["t"]).astype(np.float64)   # cached as float32: exact float64 times from the clip files
    for ci, c in enumerate(tr["clips"]):
        with np.load(c["npz"]) as z:
            times = z["times"]
            if c["dec_end"] > c["dec_start"]:
                assert len(z["dec_t"]) == c["dec_end"] - c["dec_start"], c["clip"]
                t_all[c["dec_start"]:c["dec_end"]] = z["dec_t"].astype(np.float64)
        r = recs[c["clip"]]
        tmax = t_all[c["dec_start"]:c["dec_end"]].max() if c["dec_end"] > c["dec_start"] else 0.0
        cens_c[ci] = max(float(r.get("censor") or (times[-1] if len(times) else tmax)), tmax)
    bb = Backbone(a.backbone, a.train_blocks, a.pool).to(DEV)
    dv = bb.m.config.hidden_size
    # same agent configuration as the frozen-feature runs (train_head.py): no track age, top-K agents,
    # inputs standardised with training statistics, agent dropout during training
    from loomhaz.looming import FEATURES
    fidx = [i for i, f in enumerate(FEATURES) if f != "log_age"]
    ii = np.sort(rng.choice(pool, min(20000, len(pool)), replace=False))
    obs = np.asarray(tr["agents"][ii])[:, :a.max_agents][..., fidx].astype(np.float32)[np.asarray(tr["amask"][ii])[:, :a.max_agents]]
    egs = np.asarray(tr["ego"][ii]).astype(np.float32)[np.asarray(tr["emask"][ii])]
    sd = lambda x: np.where(x.std(0) > 1e-6, x.std(0), 1.0)
    ST = {k: torch.tensor(v, device=DEV) for k, v in
          (("a_mu", obs.mean(0)), ("a_sd", sd(obs)), ("e_mu", egs.mean(0)), ("e_sd", sd(egs)))}

    def agent_inputs(arr, gs, train):
        ag = torch.from_numpy(np.asarray(arr["agents"][gs])[:, :a.max_agents][..., fidx].astype(np.float32)).to(DEV)
        am = torch.from_numpy(np.asarray(arr["amask"][gs])[:, :a.max_agents]).to(DEV)
        ag = ((ag - ST["a_mu"]) / ST["a_sd"]).clamp(-6, 6) * am.unsqueeze(-1)
        if train and a.agent_drop > 0:
            am = am & (torch.rand(am.shape[:2], device=DEV) >= a.agent_drop).unsqueeze(-1)
            ag = ag * am.unsqueeze(-1)
        eg = torch.from_numpy(np.asarray(arr["ego"][gs]).astype(np.float32)).to(DEV)
        em = torch.from_numpy(np.asarray(arr["emask"][gs])).to(DEV)
        eg = ((eg - ST["e_mu"]) / ST["e_sd"]).clamp(-6, 6) * em.unsqueeze(-1)
        return {"agents": ag, "amask": am, "ego": eg, "emask": em}

    if a.head == "badas":
        head = BadasHead(dv, n_out=K if multi else 1, out_bias=-3.0 if is_hazard else 0.0).to(DEV)
        single = None
        bb.train()                                   # from_pretrained leaves eval mode: enables checkpointing
    else:
        head = LoomHaz(dv=dv, fa=len(fidx), n_video=352 if a.pool == "rich" else 48, use_agents=use_ag, use_ego=use_ag, decomposed=use_ag and not a.no_decomposed).to(DEV)
        single = None if is_hazard else nn.Sequential(nn.Linear(256, 256), nn.GELU(), nn.Linear(256, K if is_top else 1)).to(DEV)
    params = [{"params": [p for p in bb.parameters() if p.requires_grad], "lr": a.lr_bb},
              {"params": list(head.parameters()) + (list(single.parameters()) if single else []), "lr": a.lr_head}]
    align = SourceAlign(len(SRC), K, a.src_align).to(DEV) if a.src_align != "none" else None
    if align is not None:
        params.append({"params": list(align.parameters()), "lr": a.lr_align, "weight_decay": 0.0})
    opt = torch.optim.AdamW(params, weight_decay=a.wd)
    pair = a.eqv > 0
    steps_per_epoch = a.per_epoch // (a.bs * (1 if pair else 1))
    total_steps = max(1, a.epochs * steps_per_epoch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: 0.5 * (1 + np.cos(np.pi * min(st, total_steps) / total_steps))
                                              if a.cosine else 1.0)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    frames = Frames(tr["clips"])
    if a.protocol == "dad":
        frames.preload(list(tr_c) + list(val_c) + list(test_c), workers=a.workers + 1)
    log(f"{run}: pool {len(pool)} decisions ({len(near)} near events); trainable backbone params "
        f"{sum(p.numel() for p in bb.parameters() if p.requires_grad) / 1e6:.1f}M")

    def censor_bins(gs):
        cb = np.asarray(tr["censor_bin"][gs])
        if a.neg_event_free:
            cb = np.where(clip_label[np.asarray(tr["clip"][gs])] == 0, K, cb)
        return cb

    from loomhaz.survival import make_targets

    def labels(gs, s=None):
        """(is_event, event_bin, censor_bin) of decisions gs seen at playback speeds s: a video played s times
        faster reaches every future time s times sooner, so apparent time-to-event / censoring = real / s."""
        gs = np.asarray(gs)
        if s is None or np.all(np.asarray(s) == 1.0) or a.no_transport:
            return np.asarray(tr["is_event"][gs]), np.asarray(tr["event_bin"][gs]), censor_bins(gs)
        return transported(gs, np.asarray(s, float))

    def transported(gs, s):
        cl = np.asarray(tr["clip"][gs])
        u = (t_ev[cl] - t_all[gs]) / s
        c = (cens_c[cl] - t_all[gs]) / s
        ie, eb, cb = make_targets(np.zeros(len(gs)), u, c, DELTA, K)
        if a.neg_event_free:
            cb = np.where(clip_label[cl] == 0, K, cb)
        return ie, eb, cb

    if SP_UP:                                        # at s = 1 the transport must reproduce the stored targets
        chk = np.random.default_rng(123).choice(pool, min(5000, len(pool)), replace=False)
        for x, y in zip(transported(chk, np.ones(len(chk))), labels(chk)):
            assert np.array_equal(np.asarray(x).astype(np.int64), np.asarray(y).astype(np.int64)), "label transport mismatch"
        ie2, _, _ = transported(chk, np.full(len(chk), 2.0))
        log(f"label transport check passed; events among checked decisions: s=1 {np.mean(labels(chk)[0]):.3f}, s=2 {np.mean(ie2):.3f}")

    def head_out(tok, sk):
        if a.head == "badas":
            o = head(tok).float()
            return F.logsigmoid(-o) if is_hazard else (o if is_top else o.squeeze(-1))
        if is_hazard:
            lm, _ = head(video=tok, **sk)
            return lm
        q, _, _ = head.encode(video=tok)
        o = single(q[:, 0]).float()
        return o if is_top else o.squeeze(-1)

    def to_curve(o):
        if is_hazard:
            return incidence_curve(o).float()
        pr = torch.sigmoid(o.float())
        return pr if is_top else pr[:, None].expand(-1, K)

    def side(gs, train=True):
        return agent_inputs(tr, np.asarray(gs), train) if use_ag else {}

    def fwd(win, gs, grad=True, aug_tile=1):
        win = win.to(DEV, non_blocking=True)
        if a.aug and grad:
            win = augment(win, tile=aug_tile)
        with torch.autocast("cuda", dtype=torch.float16, enabled=AMP), torch.set_grad_enabled(grad):
            tok = bb(win)
            return head_out(tok, side(gs, train=grad))

    def predict_curves(arr, idx, frm, s=1.0, allowed=(1.0,), return_speeds=False):
        """Incidence curves F(t, h), (len(idx), K); single-horizon baselines repeat their score over K."""
        bb.eval(); head.eval()
        ds_ = WindowSet(arr, idx, frm, need_partner=False, speeds=np.full(len(idx), s), allowed=allowed)
        dl_ = torch.utils.data.DataLoader(ds_, batch_size=16, num_workers=a.workers)
        out, used = [], []
        with torch.no_grad():
            for b in dl_:
                gs = b["g"].numpy()
                with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
                    tok = bb(b["win"].to(DEV))
                    o = head_out(tok, agent_inputs(arr, gs, train=False) if use_ag else {})
                out.append(to_curve(o).cpu().numpy())
                used.append(b["s"].numpy())
        bb.train(); head.train()
        return (np.concatenate(out), np.concatenate(used)) if return_speeds else np.concatenate(out)

    def trainable_state():
        st = {"bb": {n: p.detach().cpu().clone() for n, p in bb.named_parameters() if p.requires_grad},
              "head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}}
        if single is not None:
            st["single"] = {k: v.detach().cpu().clone() for k, v in single.state_dict().items()}
        return st

    import evalproto as EP
    best, best_state, best_vres, hist = -1.0, None, None, []
    t0 = time.time()
    step = 0
    for ep in range(a.epochs):
        n_x = int(round(a.extra_frac * a.per_epoch)) if xc else 0
        n_n = a.per_epoch - n_x
        sel = np.r_[rng.choice(near, min(len(near), n_n // 2), replace=False),
                    rng.choice(other, n_n - n_n // 2, replace=False)]
        if n_x:
            sel = np.r_[sel, rng.choice(near_x, min(len(near_x), n_x // 2), replace=False),
                        rng.choice(other_x, min(len(other_x), n_x - n_x // 2), replace=False)]
            log(f"{run} epoch {ep}: {len(sel)} windows, {int(np.sum(sel >= M0))} from the extra sets")
        is_rp = a.method == "b4_riskprop"
        order = rng.permutation(sel)
        if pair:                                     # (x_1, x_s): every item at speed 1 and at one s > 1
            spd, spd2 = np.ones(len(order)), rng.choice(SP_UP, len(order))
            order = order[:len(order) // 2]          # same number of windows per epoch as the other runs
            spd, spd2 = spd[:len(order)], spd2[:len(order)]
        else:
            spd2 = None
            spd = np.where(rng.random(len(order)) < a.speed_p, rng.choice(SP_UP, len(order)), 1.0) if SP_UP \
                else np.ones(len(order))
        ds = WindowSet(tr, order, frames, need_partner=(is_hazard and a.td > 0) or is_rp,
                       js=(1,) if is_rp else (1, 2, 5), speeds=spd, pair_speeds=spd2, allowed=SP)
        dl = torch.utils.data.DataLoader(ds, batch_size=a.bs // 2 if pair else a.bs, shuffle=False,
                                         num_workers=a.workers, drop_last=True, persistent_workers=False)
        tot, tot_c = 0.0, 0.0
        for b in dl:
            gs = b["g"].numpy()
            sv = b["s"].numpy().astype(float)
            if pair:
                n1 = len(gs)
                win = torch.cat([b["win"], b["win2"]])
                gs, sv = np.r_[gs, gs], np.r_[sv, b["s2"].numpy().astype(float)]
                out = fwd(win, gs, aug_tile=2)
            else:
                out = fwd(b["win"], gs)
            ie_, eb_, cb_ = labels(gs, sv)
            if is_hazard:
                ie = torch.from_numpy(np.asarray(ie_)).to(DEV)
                eb = torch.from_numpy(np.asarray(eb_).astype(np.int64)).to(DEV)
                cb = torch.from_numpy(np.asarray(cb_).astype(np.int64)).to(DEV)
                loss = survival_nll(out, ie, eb, cb, weight=balanced_weights(ie))
                js = b["j"].numpy() if "j" in b else np.zeros(len(gs), int)
                m = js > 0
                if a.td > 0 and m.any():
                    j = int(np.bincount(js[m]).argmax())        # one gap per step (largest group)
                    mj = js == j
                    with torch.no_grad():
                        o2 = fwd(b["pwin"][torch.from_numpy(mj)], b["p"].numpy()[mj], grad=False)
                    warm = min(1.0, step / (0.2 * a.epochs * len(dl)))
                    loss = loss + a.td * warm * std_consistency(out[torch.from_numpy(mj).to(DEV)], o2, j)
            elif is_top:
                from evaluate import status_at
                ks, ys = zip(*[status_at(ie_, eb_, cb_, k + 1) for k in range(K)])
                kn = torch.from_numpy(np.stack(ks, 1)).to(DEV).float()
                yt = torch.from_numpy(np.stack(ys, 1).astype(np.float32)).to(DEV)
                if align is not None:                # extra-set rows: Nexar-time curve read in their own convention
                    out, okm = align(out, src_g[gs])
                    kn = kn * okm
                loss = (F.binary_cross_entropy_with_logits(out, yt, reduction="none") * kn).sum() / kn.sum().clamp_min(1)
            else:
                kh = int(round(a.h_b / DELTA))
                from evaluate import status_at
                known, y = status_at(ie_, eb_, cb_, kh)
                kn = torch.from_numpy(known).to(DEV)
                yt = torch.from_numpy(y.astype(np.float32)).to(DEV)
                loss = (F.binary_cross_entropy_with_logits(out, yt, reduction="none") * kn).sum() / kn.sum().clamp_min(1)
                if is_rp:                 # RiskProp (as train_head.py): next-decision regulariser + monotonic, positives
                    mj = b["j"].numpy() > 0
                    if mj.sum() > 1:
                        mt = torch.from_numpy(mj).to(DEV)
                        o2 = fwd(b["pwin"][torch.from_numpy(mj)], b["p"].numpy()[mj])
                        p1, p2 = torch.sigmoid(out[mt]), torch.sigmoid(o2)
                        pc = torch.from_numpy(clip_label[np.asarray(tr["clip"][gs])][mj] > 0).to(DEV).float()
                        loss = loss + ((p1 - p2.detach()) ** 2 * pc).sum() / pc.sum().clamp_min(1)
                        loss = loss + (F.relu(p1 - p2) * pc).sum() / pc.sum().clamp_min(1)
            if pair:                                 # scale invariance of the real-time risk
                cfr = torch.from_numpy(sv[n1:] / sv[:n1]).to(DEV)
                lc = scale_consistency(to_curve(out[:n1]), to_curve(out[n1:]), cfr)
                loss = loss + a.eqv * lc
                tot_c += lc.item()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_([p for g in params[:2] for p in g["params"]], a.clip_norm)
            if align is not None:                    # own clip: BCE on interpolated probabilities can spike (-y/p)
                nn.utils.clip_grad_norm_(list(align.parameters()), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
            step += 1
            if step % 200 == 0:
                log(f"{run} ep {ep} step {step} loss {tot / 200:.4f}" + (f" cons {tot_c / 200:.5f}" if pair else "")
                    + f" lr_bb {opt.param_groups[0]['lr']:.2e} {(time.time() - t0) / step:.2f} s/step"
                    + (f" align {json.dumps(align.summary(SRC))}" if align is not None and a.src_align != "bias" else ""))
                tot, tot_c = 0.0, 0.0
            if (time.time() - T0) / 3600 > a.time_limit - 0.6:
                break
        if not a.no_ckpt:
            torch.save({"head": head.state_dict(), "single": single.state_dict() if single else None,
                        "bb_trainable": {k: v for k, v in bb.state_dict().items() if any(
                            k.startswith(f"m.encoder.layer.{i}.") for i in range(len(bb.m.encoder.layer) - a.train_blocks, len(bb.m.encoder.layer)))}},
                       os.path.join(od, "ckpt.pt"))
        if a.protocol == "dad":                       # epoch selection on the inner validation clips
            vidx = dec(tr, val_c)
            vres = EP.evaluate_curves(tr, [tr["clips"][i] for i in val_c], vidx, predict_curves(tr, vidx, frames))
            m = max(EP.primary(vres[f"h{h}"]) for h in EP.HORIZONS)
            hist.append({"epoch": ep, "steps": step, "val": m})
            log(f"{run} epoch {ep} val {m:.4f}")
            if best_state is None or m > best:
                best, best_state, best_vres = m, trainable_state(), vres
        if (time.time() - T0) / 3600 > a.time_limit - 0.6:
            log("time limit: stopping training")
            break

    # ---------------- prediction
    res = {"run": run, "method": a.method, "args": vars(a), "train_minutes": (time.time() - t0) / 60, "steps": step}
    if align is not None:
        res["src_align"] = align.summary(SRC)
        log(f"{run} learned alignment: {json.dumps(res['src_align'])}")
    if a.protocol == "nexar_full":
        ev = D.build(roots, "nexar_test", need_tokens=True)
        erecs = {r["clip"]: r for r in D.index_records(roots, "nexar_test")}
        for c in ev["clips"]:
            c["npz"] = erecs[c["clip"]]["npz"]
        ev_c, efr = list(range(len(ev["clips"]))), None
        if TTA:                                      # decode the test videos once for all speeds
            efr = Frames(ev["clips"])
            efr.preload(ev_c, workers=a.workers + 1)
    elif a.protocol == "dad":
        bb.load_state_dict(best_state["bb"], strict=False)
        head.load_state_dict(best_state["head"])
        if single is not None:
            single.load_state_dict(best_state["single"])
        ev, ev_c, efr = tr, test_c, frames
        res.update(val_best=best, history=hist,
                   h_star=max(EP.HORIZONS, key=lambda h: EP.primary(best_vres[f"h{h}"])))
    else:
        ev, ev_c, efr = tr, [i for i in range(len(folds)) if folds[i] == a.fold], None
    eidx = dec(ev, ev_c)
    curves = predict_curves(ev, eidx, efr if efr is not None else Frames(ev["clips"]))
    np.savez_compressed(os.path.join(od, "preds.npz"), idx=eidx, t=np.asarray(ev["t"])[eidx],
                        clip=np.asarray(ev["clip"])[eidx], curves=curves,
                        clip_ids=np.array([ev["clips"][i]["clip"] for i in ev_c]))
    if TTA and a.protocol != "dad":                  # last decision of each clip (the one that is scored)
        import re
        t_ev_all = np.asarray(ev["t"])
        lidx = np.array([ev["clips"][i]["dec_start"] + int(np.argmax(t_ev_all[ev["clips"][i]["dec_start"]:ev["clips"][i]["dec_end"]]))
                         for i in ev_c])
        frm = efr if efr is not None else Frames(ev["clips"])
        base = curves[np.searchsorted(eidx, lidx)]            # speed 1 is already predicted
        cs, us = zip(*[(base, np.ones(len(lidx))) if sp == 1.0 else
                       predict_curves(ev, lidx, frm, s=sp, allowed=tuple(TTA), return_speeds=True) for sp in TTA])
        if multi:
            ctta = tta_curve(cs, us)
        else:                                        # one horizon: no equivariant form, plain average
            ctta = np.mean(cs, 0)
        trun = re.sub(r"(_s\d+)$", r"_tta\1", run) if re.search(r"_s\d+$", run) else run + "_tta"
        tod = os.path.join(a.out, "runs", trun)
        os.makedirs(tod, exist_ok=True)
        np.savez_compressed(os.path.join(tod, "preds.npz"), idx=lidx, t=t_ev_all[lidx], clip=np.asarray(ev["clip"])[lidx],
                            curves=ctta, clip_ids=np.array([ev["clips"][i]["clip"] for i in ev_c]),
                            **{f"curves_s{sp}": c for sp, c in zip(TTA, cs)}, **{f"used_s{sp}": u for sp, u in zip(TTA, us)})
        json.dump(res | {"run": trun, "tta_speeds": TTA, "tta_fallback": {str(sp): float(np.mean(u != sp)) for sp, u in zip(TTA, us)}},
                  open(os.path.join(tod, "metrics.json"), "w"), indent=1, default=float)
        log(f"TTA {trun}: speeds {TTA}, fallback " + ", ".join(f"{sp}: {np.mean(u != sp):.3f}" for sp, u in zip(TTA, us)))
    if a.protocol == "dad":
        res["test"] = EP.evaluate_curves(ev, [ev["clips"][i] for i in ev_c], eidx, curves)
        res["test_at_h_star"] = res["test"][f"h{res['h_star']}"]
        log("RESULT", run, json.dumps({k: res["test_at_h_star"].get(k) for k in
                                       ("ustring_AP", "ustring_mTTA", "video_AP", "top_mAUC^0.1", "top_mTTA^0.1")}))
        if TTA:                                      # every test decision at every speed (per-frame metrics)
            cs, us = zip(*[(curves, np.ones(len(eidx))) if sp == 1.0 else
                           predict_curves(ev, eidx, efr, s=sp, allowed=tuple(TTA), return_speeds=True) for sp in TTA])
            ctta = tta_curve(cs, us) if multi else np.mean(cs, 0)
            np.savez_compressed(os.path.join(od, "preds_tta.npz"), idx=eidx, curves=ctta)
            res["tta_speeds"] = TTA
            res["tta_fallback"] = {str(sp): float(np.mean(u != sp)) for sp, u in zip(TTA, us)}
            res["test_tta"] = EP.evaluate_curves(ev, [ev["clips"][i] for i in ev_c], eidx, ctta)
            res["test_tta_at_h_star"] = res["test_tta"][f"h{res['h_star']}"]
            log("RESULT_TTA", run, json.dumps({k: res["test_tta_at_h_star"].get(k) for k in
                                               ("ustring_AP", "ustring_mTTA", "video_AP", "top_mAUC^0.1", "top_mTTA^0.1")}))
    json.dump(res, open(os.path.join(od, "metrics.json"), "w"), indent=1, default=float)
    log("done", run)


if __name__ == "__main__":
    main()
