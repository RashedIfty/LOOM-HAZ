"""Shared helpers for LOOM-HAZ Kaggle scripts: locating inputs, reading zipped videos, sampling frames."""

from __future__ import annotations

import glob
import json
import os
import time
import zipfile

import numpy as np

T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def find_input(pattern: str) -> str:
    """First match of a glob pattern anywhere under /kaggle/input (recursive)."""
    root = os.environ.get("LOOMHAZ_INPUT_ROOT", "/kaggle/input")
    hits = sorted(glob.glob(f"{root}/**/{pattern}", recursive=True))
    if not hits:
        raise FileNotFoundError(f"{pattern} not found under {root}")
    return hits[0]


def extract_members(zip_path: str, members: list[str], dest: str) -> list[str]:
    """Extract selected members of a (possibly .zip.bin) archive; returns local paths."""
    out = []
    with zipfile.ZipFile(zip_path) as z:
        for m in members:
            p = os.path.join(dest, m)
            if not os.path.exists(p):
                z.extract(m, dest)
            out.append(p)
    return out


def read_frames_cv2(path: str, out_fps: float = 10.0, size: tuple[int, int] | None = None,
                    max_frames: int | None = None):
    """Decode a video and keep frames at out_fps by timestamp (nearest frame).

    Returns (frames uint8 RGB list, times in seconds, native fps, (W, H)).
    Uses grab() for skipped frames and retrieve() only for kept frames.
    """
    import cv2
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    keep = np.unique(np.round(np.arange(0, n / fps, 1.0 / out_fps) * fps).astype(int))
    keep = set(int(k) for k in keep if k < n)
    frames, times = [], []
    i = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i in keep:
            ok, fr = cap.retrieve()
            if ok:
                fr = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
                if size is not None:
                    fr = cv2.resize(fr, size, interpolation=cv2.INTER_AREA)
                frames.append(fr)
                times.append(i / fps)
                if max_frames and len(frames) >= max_frames:
                    break
        i += 1
    cap.release()
    return frames, np.array(times), fps, (W, H)


class FrameSampler:
    """Keep frames closest to the fixed time grid t_start + k / out_fps (streaming decision)."""

    def __init__(self, out_fps: float, t_start: float = 0.0, t_end: float | None = None):
        # accept the first frame no earlier than a quarter period before each target
        self.period, self.tol, self.nxt, self.t_end = 1.0 / out_fps, 0.25 / out_fps, t_start, t_end

    def done(self, t: float) -> bool:
        return self.t_end is not None and t > self.t_end + self.tol

    def keep(self, t: float) -> bool:
        if t < self.nxt - self.tol:
            return False
        self.nxt += self.period
        while self.nxt - self.tol <= t:      # catch up after gaps without drifting
            self.nxt += self.period
        return True


def read_frames_av(path: str, out_fps: float = 10.0, t_start: float = 0.0, t_end: float | None = None,
                   fps_override: float | None = None, size: tuple[int, int] | None = None):
    """Threaded PyAV decoding, keeping frames at out_fps by timestamp within [t_start, t_end].

    fps_override: if set, frame times are frame_index / fps_override instead of container
    timestamps (DAD clips are encoded at 25 fps but the dataset's time base is 20 fps).
    Seeks to the keyframe before t_start when t_start > 0 (container timestamps only).
    Returns (frames RGB uint8 list, times (s), container fps, (W, H)).
    """
    import av
    frames, times = [], []
    with av.open(path) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        fps = float(s.average_rate) if s.average_rate else 30.0
        W, H = s.codec_context.width, s.codec_context.height
        if t_start > 0 and fps_override is None:
            c.seek(int(max(t_start - 1.0, 0) / s.time_base), stream=s, backward=True, any_frame=False)
        smp = FrameSampler(out_fps, t_start, t_end)
        for i, fr in enumerate(c.decode(s)):
            t = i / fps_override if fps_override else float(fr.pts * s.time_base) if fr.pts is not None else i / fps
            if smp.done(t):
                break
            if not smp.keep(t):
                continue
            img = fr.to_ndarray(format="rgb24")
            if size is not None:
                import cv2
                img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
            frames.append(img)
            times.append(t)
    return frames, np.array(times), fps, (W, H)


def dump(obj, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
