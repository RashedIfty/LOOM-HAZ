"""Job lists for multi-source training (Nexar + DAD train + CCD train), official Nexar test protocol."""
import json
import sys

sys.argv, _argv = [sys.argv[0], "_import"], sys.argv     # make_tre_jobs writes job files unless given an unknown round name
from make_tre_jobs import COMMON, CFG                    # noqa: E402
sys.argv = _argv

MS = dict(extra_sets="dad_x:train,ccd:train", extra_frac=0.33, extra_neg_ratio=1.0)
CFG_MS = {
    "ms_badas": CFG["badas"] | MS,                       # A + extra sets
    "ms_top":   CFG["top"] | MS,                         # TOP + extra sets
    # per-source timing alignment (finetune.py --src_align): Nexar-time curve read at a_s h + b_s for extra set s
    "ms_top_warp":  CFG["top"] | MS | {"src_align": "warp"},
    "ms_top_shift": CFG["top"] | MS | {"src_align": "shift"},
    "ms_top_bias":  CFG["top"] | MS | {"src_align": "bias"},  # unstructured control: free logit offset per horizon
}


def job(cfg, seed, hours=5.0, tta=""):
    run = f"ft_nexar_full_{cfg}_s{seed}"
    return {"name": run, "script": "finetune.py", "hours": hours,
            "args": COMMON | {"tta_speeds": tta} | CFG_MS[cfg] | {"seed": seed, "run": run}}


PLANS = {
    # multi-source training without alignment (BCE probe and multi-horizon BCE probe)
    "ms_a2a": (5.4, {"gpu0": [job("ms_badas", 0)], "gpu1": [job("ms_top", 0)]}),
    # multi-source training with per-source timing alignment
    "ms_a2b": (5.4, {"gpu0": [job("ms_top_warp", 0)], "gpu1": [job("ms_top_warp", 1)]}),
}
if __name__ == "__main__":
    for name in (sys.argv[1:] or PLANS):
        sh, lanes = PLANS[name]
        js = {"session_hours": sh, "resume_glob": "runs/**", "pip": ["av"]} | lanes
        json.dump(js, open(f"jobs/{name}.json", "w"), indent=1)
        print(name, {k: [(j["name"], j["args"].get("extra_sets"), j["args"]["tta_speeds"]) for j in v] for k, v in lanes.items()})
