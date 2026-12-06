"""Detection + tracking + ego-motion proxies for one video, and conversion to looming features.

run_video() returns a dict with
  times (N,), luma (N,), ego (N, 4) [yaw_rate, pitch_rate, divergence, luma],
  tracks: list of {id, cls_group, frames, boxes, conf}
Detection: Ultralytics YOLO (COCO), batched, then ByteTrack on the CPU, classes person/bicycle/car/motorcycle/bus/truck.
Ego proxies: Lucas-Kanade flow on corners outside detected boxes at 640x360:
  yaw_rate   median horizontal flow of the upper band (far field), image widths per second
  pitch_rate median vertical flow of the upper band, image heights per second
  divergence median radial flow / radius in the lower band, per second (forward-speed proxy)
"""

from __future__ import annotations

import numpy as np

from loomhaz.looming import COCO_ID_GROUP, interpolate_gaps, track_features

COCO_KEEP = [0, 1, 2, 3, 5, 7]


def _ego_flow(prev_g, g, boxes_small, fps):
    import cv2
    h, w = g.shape
    mask = np.full((h, w), 255, np.uint8)
    for x1, y1, x2, y2 in boxes_small:
        mask[max(0, int(y1)):int(y2) + 1, max(0, int(x1)):int(x2) + 1] = 0
    p0 = cv2.goodFeaturesToTrack(prev_g, maxCorners=300, qualityLevel=0.01, minDistance=8, mask=mask)
    if p0 is None or len(p0) < 10:
        return np.array([np.nan, np.nan, np.nan])
    p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_g, g, p0, None, winSize=(15, 15), maxLevel=2)
    ok = st.ravel() == 1
    if ok.sum() < 10:
        return np.array([np.nan, np.nan, np.nan])
    p0, p1 = p0.reshape(-1, 2)[ok], p1.reshape(-1, 2)[ok]
    d = p1 - p0
    upper = p0[:, 1] < 0.45 * h
    lower = p0[:, 1] > 0.55 * h
    yaw = np.median(d[upper, 0]) / w * fps if upper.sum() >= 5 else np.nan
    pitch = np.median(d[upper, 1]) / h * fps if upper.sum() >= 5 else np.nan
    if lower.sum() >= 5:
        r = p0[lower] - np.array([w / 2, 0.45 * h])
        rn = np.linalg.norm(r, axis=1).clip(1)
        div = np.median((d[lower] * r).sum(1) / rn / rn) * fps
    else:
        div = np.nan
    return np.array([yaw, pitch, div])


def make_bytetracker(frame_rate: float = 10.0, lost_s: float = 1.5):
    """Ultralytics BYTETracker with bytetrack.yaml settings and `lost_s` seconds of lost-track tolerance.

    Recent ultralytics versions take only the settings and count track_buffer in frames; older ones
    also take frame_rate and scale the buffer by frame_rate / 30 (passing 30 disables the scaling).
    """
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace
    from ultralytics.utils.checks import check_yaml
    try:
        from ultralytics.utils import YAML
        cfg = YAML.load(check_yaml("bytetrack.yaml"))
    except ImportError:
        from ultralytics.utils import yaml_load
        cfg = yaml_load(check_yaml("bytetrack.yaml"))
    cfg["track_buffer"] = int(round(lost_s * frame_rate))
    args = IterableSimpleNamespace(**cfg)
    try:
        return BYTETracker(args)
    except TypeError:
        return BYTETracker(args=args, frame_rate=30)


def run_video(frames, times, model, imgsz=640, conf=0.1, batch=32):
    """frames: RGB uint8 full-resolution frames at a fixed rate; times in seconds; model: ultralytics YOLO.

    Detection runs batched on the GPU; ByteTrack and Lucas-Kanade ego flow run on the CPU.
    """
    import cv2
    H, W = frames[0].shape[:2]
    fps = 1.0 / np.median(np.diff(times)) if len(times) > 1 else 10.0
    sx, sy = 640 / W, 360 / H
    tracker = make_bytetracker(fps)
    tracks, ego, luma = {}, [], []
    prev = None
    for b0 in range(0, len(frames), batch):
        chunk = [np.ascontiguousarray(f[:, :, ::-1]) for f in frames[b0:b0 + batch]]
        results = model.predict(chunk, imgsz=imgsz, conf=conf, classes=COCO_KEEP, half=True, verbose=False)
        for j, res in enumerate(results):
            fi = b0 + j
            det = res.boxes.cpu().numpy()
            out = tracker.update(det, chunk[j])
            out = np.asarray(out) if len(out) else np.zeros((0, 8))
            for row in out:
                x1, y1, x2, y2, tid, score, cls = row[:7]
                tr = tracks.setdefault(int(tid), {"id": int(tid), "cls": [], "frames": [], "boxes": [], "conf": []})
                tr["cls"].append(int(cls))
                tr["frames"].append(fi)
                tr["boxes"].append(np.array([x1, y1, x2, y2], float))
                tr["conf"].append(float(score))
            g = cv2.cvtColor(cv2.resize(frames[fi], (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
            luma.append(float(g.mean()))
            xyxy = det.xyxy if len(det) else np.zeros((0, 4))
            ego.append(_ego_flow(prev, g, xyxy * [sx, sy, sx, sy], fps) if prev is not None else np.full(3, np.nan))
            prev = g
    out = []
    for tr in tracks.values():
        fr = np.array(tr["frames"])
        keep = np.r_[True, np.diff(fr) > 0]                 # one row per frame
        grp = COCO_ID_GROUP.get(int(np.bincount(tr["cls"]).argmax()), 2)
        out.append({"id": tr["id"], "cls_group": grp, "frames": fr[keep],
                    "boxes": np.array(tr["boxes"])[keep], "conf": np.array(tr["conf"])[keep]})
    ego = np.column_stack([np.array(ego), np.array(luma) / 255.0])
    return {"times": np.asarray(times), "W": W, "H": H, "fps": fps, "tracks": out, "ego": ego}


def agent_feature_table(video: dict, max_gap: int = 5):
    """Per-frame looming features for every track: list of (frames, feats (n, 23)) per track."""
    times, W, H = video["times"], video["W"], video["H"]
    yaw = np.nan_to_num(video["ego"][:, 0])
    out = []
    for tr in video["tracks"]:
        if len(tr["frames"]) < 2:
            continue
        f, b, c, it = interpolate_gaps(tr["frames"], tr["boxes"], tr["conf"], max_gap)
        feats = track_features(times[f], b, c, tr["cls_group"], it, W, H, yaw_rate=yaw[f])
        out.append({"id": tr["id"], "cls_group": tr["cls_group"], "frames": f, "feats": feats})
    return out
