"""Efficiency benchmark on one T4 (batch 1, streaming): per-frame and per-decision latency of every stage.

Stages: YOLO11s detection + ByteTrack + Lucas-Kanade ego flow (every frame, 10 fps); backbone window
(V-JEPA2-L or VideoMAE-B, every decision = every 2nd frame); looming features + head. Also parameter
counts and FLOPs (torch.utils.flop_counter) of the backbone window and of each head.
Writes out/bench_latency.json.
"""

from __future__ import annotations

import argparse
import json
import time
import zipfile

import numpy as np
import torch

from common import extract_members, find_input, log, read_frames_av

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--time_limit", type=float, default=2.0)
ap.add_argument("--n_clips", type=int, default=6)
a = ap.parse_args()
R = {}


def timed(fn, n_warm=3, n=20):
    for _ in range(n_warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(1000 * (time.perf_counter() - t))
    return {"ms_mean": float(np.mean(ts)), "ms_p95": float(np.percentile(ts, 95))}


def flops(fn):
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as fc:
        fn()
    return fc.get_total_flops() / 1e9


zp = find_input("Dachcam_dataset.zip.bin")
names = sorted(n for n in zipfile.ZipFile(zp).namelist() if n.endswith(".mp4") and "/testing/positive/" in n)[:a.n_clips]
paths = extract_members(zp, names, "/tmp/dad")
clips = [read_frames_av(p, 10.0, fps_override=20.0)[0] for p in paths]

# ---------------- detection + tracking + ego flow, per frame
import logging

from ultralytics import YOLO
from ultralytics.utils import LOGGER

import tracking
LOGGER.setLevel(logging.ERROR)
yolo = YOLO("yolo11s.pt")
per_frame = {"yolo": [], "track": [], "flow": []}
import cv2  # noqa: E402
for fr_list in clips:
    tr = tracking.make_bytetracker(10.0)
    prev = None
    for fr in fr_list:
        bgr = np.ascontiguousarray(fr[:, :, ::-1])
        torch.cuda.synchronize(); t = time.perf_counter()
        res = yolo.predict(bgr, imgsz=640, conf=0.1, classes=tracking.COCO_KEEP, half=True, verbose=False)[0]
        torch.cuda.synchronize(); per_frame["yolo"].append(1000 * (time.perf_counter() - t))
        t = time.perf_counter()
        det = res.boxes.cpu().numpy()
        tr.update(det, bgr)
        per_frame["track"].append(1000 * (time.perf_counter() - t))
        t = time.perf_counter()
        g = cv2.cvtColor(cv2.resize(fr, (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        if prev is not None:
            tracking._ego_flow(prev, g, det.xyxy * [0.5, 0.5, 0.5, 0.5] if len(det) else np.zeros((0, 4)), 10.0)
        prev = g
        per_frame["flow"].append(1000 * (time.perf_counter() - t))
R["per_frame_ms"] = {k: {"mean": float(np.mean(v[10:])), "p95": float(np.percentile(v[10:], 95))} for k, v in per_frame.items()}
log("per frame", R["per_frame_ms"])

# ---------------- backbones, per decision window
from transformers import AutoModel  # noqa: E402

MEAN = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 1, 3, 1, 1)
for rid, size in (("facebook/vjepa2-vitl-fpc64-256", 256), ("MCG-NJU/videomae-base-finetuned-kinetics", 224)):
    m = AutoModel.from_pretrained(rid, dtype=torch.float32, attn_implementation="sdpa").cuda().eval()
    win = np.stack([cv2.resize(f, (size, size), interpolation=cv2.INTER_AREA) for f in clips[0][:16]])
    x = (torch.from_numpy(win).cuda().permute(0, 3, 1, 2).float().div(255).unsqueeze(0) - MEAN) / STD

    def run(m=m, x=x, rid=rid):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            return m.get_vision_features(pixel_values_videos=x) if "vjepa2" in rid else m(pixel_values=x).last_hidden_state
    R[rid] = {"params_M": sum(p.numel() for p in m.parameters()) / 1e6, "window": timed(run), "gflops_window": flops(run)}
    log(rid, R[rid])
    del m
    torch.cuda.empty_cache()

# ---------------- heads (random weights; latency and FLOPs do not depend on the values)
from loomhaz.looming import N_FEAT  # noqa: E402
from loomhaz.model import LoomHaz  # noqa: E402

B, A, T = 1, 8, 16
inp = dict(video=torch.randn(B, 48, 1024, device="cuda"), agents=torch.randn(B, A, T, N_FEAT - 1, device="cuda"),
           amask=torch.ones(B, A, T, dtype=torch.bool, device="cuda"), ego=torch.randn(B, T, 4, device="cuda"),
           emask=torch.ones(B, T, dtype=torch.bool, device="cuda"))
for name, kw, keys in (("loomhaz", {}, ("video", "agents", "amask", "ego", "emask")),
                       ("video_only_probe", {"use_agents": False, "use_ego": False, "decomposed": False}, ("video",))):
    h = LoomHaz(dv=1024, fa=N_FEAT - 1, **kw).cuda().eval()
    sub = {k: inp[k] for k in keys}

    def run(h=h, sub=sub):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            return h(**sub)
    R[f"head_{name}"] = {"params_M": sum(p.numel() for p in h.parameters()) / 1e6, "latency": timed(run, n=100),
                         "gflops": flops(run)}
    log(name, R[f"head_{name}"])

# looming feature assembly for one decision (8 agents x 16 frames), CPU
from loomhaz.looming import track_features  # noqa: E402
tt = np.arange(16) / 10.0
bx = np.column_stack([600 - np.arange(16), 400 - np.arange(16), 680 + np.arange(16), 460 + np.arange(16)]).astype(float)
t0 = time.perf_counter()
for _ in range(50):
    for _ in range(8):
        track_features(tt, bx, np.ones(16), 2, np.zeros(16, bool), 1280, 720)
R["looming_features_ms_per_decision"] = 1000 * (time.perf_counter() - t0) / 50
fr = R["per_frame_ms"]
per_frame_total = fr["yolo"]["mean"] + fr["track"]["mean"] + fr["flow"]["mean"]
vj = R["facebook/vjepa2-vitl-fpc64-256"]["window"]["ms_mean"]
R["summary"] = {"per_frame_ms": per_frame_total, "per_decision_ms_vjepa2": vj + R["head_loomhaz"]["latency"]["ms_mean"] +
                R["looming_features_ms_per_decision"],
                "throughput_note": "decisions every 2nd frame at 10 fps = 5 Hz; real time if 2 * per_frame + per_decision < 200 ms"}
R["summary"]["realtime_budget_ms_per_200ms"] = 2 * per_frame_total + R["summary"]["per_decision_ms_vjepa2"]
json.dump(R, open(f"{a.out}/bench_latency.json", "w"), indent=1)
log("SUMMARY", R["summary"])
