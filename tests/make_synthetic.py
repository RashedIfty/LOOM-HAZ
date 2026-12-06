"""Write synthetic preprocess.py outputs (DAD-like, CCD-like and Nexar-like) for local pipeline tests.

Positive clips contain one agent whose box expands towards the camera before the event, and their
video tokens carry a weak signal; negatives have agents at constant size.
usage: python tests/make_synthetic.py <out_dir>
"""

import json
import math
import os
import sys

import numpy as np

D_TOK = 32


def clip(rng, label, t_event, dur, fps=10.0, stride=0.2, segs=None, cv_crops=None):
    segs = segs or [(0.0, dur)]
    times, seg, ego = [], [], []
    trk = {k: [] for k in ("trk_id", "trk_frame", "trk_box", "trk_conf", "trk_cls")}
    dec_t, dec_frame, dec_seg, tok = [], [], [], []
    off = 0
    for s, (s0, s1) in enumerate(segs):
        tt = np.arange(max(0, s0 - 1.5), s1 + 1e-6, 1 / fps)
        n = len(tt)
        times.append(tt)
        seg.append(np.full(n, s))
        ego.append(np.column_stack([rng.normal(0, 0.01, n), rng.normal(0, 0.01, n), rng.normal(0.2, 0.05, n),
                                    np.full(n, 0.4)]))
        for a_ in range(4):
            w0 = rng.uniform(40, 120)
            for i, t in enumerate(tt):
                if label and a_ == 0:
                    Z = max(1.0, 8.0 * max(t_event - t, 0.1))          # approaching agent
                    w = 1000 * 1.8 / Z
                    xc = 640 + rng.normal(0, 2)
                else:
                    w = w0 * (1 + rng.normal(0, 0.01))
                    xc = 200 + 300 * a_
                h = 0.8 * w
                trk["trk_id"].append(a_ + 100000 * s)
                trk["trk_frame"].append(off + i)
                trk["trk_box"].append([xc - w / 2, 400 - h / 2, xc + w / 2, 400 + h / 2])
                trk["trk_conf"].append(0.8)
                trk["trk_cls"].append(2)
        lo = tt[0] + 1.5 if s0 > 0 or True else tt[0]
        d = np.arange(max(lo, s0), s1 + 1e-6, stride)
        if cv_crops:
            d = np.unique(np.round(np.r_[d, [c for c, _ in cv_crops if max(lo, s0) <= c <= s1]], 4))
        d = d[d < t_event - 1e-6] if label else d
        for t in d:
            dec_t.append(t)
            dec_frame.append(off + int(np.searchsorted(tt, t + 1e-6) - 1))
            dec_seg.append(s)
            sig = (1.0 / (1 + max(t_event - t, 0))) if label else 0.0
            tok.append(rng.normal(0, 1, (48, D_TOK)) + sig)
        off += n
    z = dict(times=np.concatenate(times), seg=np.concatenate(seg), ego=np.concatenate(ego),
             dec_t=np.array(dec_t), dec_frame=np.array(dec_frame), dec_seg=np.array(dec_seg),
             tok=np.array(tok, np.float16), W=1280, H=720,
             **{k: np.array(v) for k, v in trk.items()})
    return z


def write(out, dataset, recs):
    od = os.path.join(out, dataset, "shard0")
    os.makedirs(od, exist_ok=True)
    with open(os.path.join(od, "index.jsonl"), "w") as f:
        for meta, z in recs:
            np.savez(os.path.join(od, meta["clip"] + ".npz"), **z)
            f.write(json.dumps(meta) + "\n")


def main(out):
    rng = np.random.default_rng(0)
    for ds, n, dur, te in (("dad", 60, 4.95, 4.5), ("ccd", 60, 5.0, 3.6)):
        recs = []
        for i in range(n):
            lab = int(i % 3 == 0)
            sp = "test" if i % 5 == 0 else "train"
            z = clip(rng, lab, te if lab else math.inf, dur)
            meta = {"clip": f"{sp}_{i:04d}", "dataset": ds, "split": sp, "label": lab,
                    "t_event": te if lab else None, "censor": dur, "duration": dur}
            recs.append((meta, z))
        write(out, ds, recs)
    recs = []
    for i in range(80):
        lab = int(i % 2 == 0)
        dur = 40.0
        if lab:
            te, ta = float(rng.uniform(20, 38)), None
            ta = te - float(rng.uniform(0.8, 3.0))
            segs = [(te - 10, te)]
            crops = [(round(te - o, 4), o) for o in (0.5, 1.0, 1.5) if te - ta > o]
        else:
            te = ta = None
            segs = [(15.0, 25.0), (30.0, 40.0)]
            crops = [(round(float(rng.uniform(31.5, 39.9)), 4), o) for o in (0.5, 1.0, 1.5)]
        z = clip(rng, lab, te if lab else math.inf, dur, segs=segs, cv_crops=crops)
        recs.append(({"clip": f"{i:05d}", "dataset": "nexar_train", "label": lab, "t_event": te, "t_alert": ta,
                      "censor": dur, "duration": dur, "cv_crops": crops}, z))
    write(out, "nexar_train", recs)
    print("wrote synthetic data to", out)


if __name__ == "__main__":
    main(sys.argv[1])
