"""Generate head-experiment job lists (jobs/heads_<name>.json) for the Kaggle runner.

  python src/make_jobs.py ccd     # account 2: CCD main table, ablations, robustness, CCD->DAD transfer
  python src/make_jobs.py dad     # account 4: same for DAD, DAD->CCD transfer
  python src/make_jobs.py nexar   # account 1: Nexar CV main table + ablations, full-train test predictions,
                                  #            Nexar->DAD and Nexar->CCD transfer
Runs are split greedily over the two GPU lanes by estimated cost. train_head.py skips runs whose
metrics.json already exists, so a session can be re-pushed to resume.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = ["loomhaz", "b1_probe", "b2_dsa", "b3_top", "b4_riskprop", "b5_preact", "b6_flara", "b7_dsta"]
TRANSFER = ["loomhaz", "b1_probe", "b3_top", "b4_riskprop"]
ABLATIONS = {                       # name -> extra args (all on the LOOM-HAZ preset)
    "pooled": {"no_decomposed": True},
    "no_td": {"td": 0},
    "td_monotone_riskprop": {"loss": "riskprop", "inputs": "video,agents,ego"},
    "raw_boxes": {"agent_feats": "raw"},
    "no_tau": {"agent_feats": "looming-minus:rho+log_tau+rho_1s+log_tau_1s"},
    "no_offset": {"agent_feats": "looming-minus:m+m_dot+m_star+c"},
    "no_bearing": {"agent_feats": "looming-minus:bearing_rate"},
    "no_agents": {"inputs": "video,ego"},
    "no_video": {"inputs": "agents,ego"},
    "no_ego": {"inputs": "video,agents"},
    "drop_censored": {"drop_censored": True},
    "bce_same_net": {"loss": "bce", "inputs": "video,agents,ego"},
    "multi_same_net": {"loss": "multi", "inputs": "video,agents,ego"},
    "td_j1": {"td_js": "1"},
    "td_j5": {"td_js": "5"},
    "with_age": {"agent_feats": "looming+age"},        # track age leaks clip position (DAD shortcut)
    "no_agent_drop": {"agent_drop": 0},
    "k24": {"max_agents": 24},
    "no_norm": {"no_norm": True},
}
ROBUST = [("drop30", {"dropout_tracks": 0.3}), ("drop50", {"dropout_tracks": 0.5}), ("jit5", {"jitter": 0.05})]


def job(name, args, cost=1.0, hours=1.5):
    return {"name": name, "script": "train_head.py", "args": {"data": "/kaggle/input", **args, "run": name},
            "hours": hours, "_cost": cost}


def dataset_jobs(ds, other):
    J = []
    for m in METHODS:
        for s in range(5):
            J.append(job(f"{ds}_{m}_s{s}", {"protocol": ds, "method": m, "seed": s}))
    for name, extra in ABLATIONS.items():
        for s in range(3):
            J.append(job(f"{ds}_abl_{name}_s{s}", {"protocol": ds, "method": "loomhaz", "seed": s, **extra}))
    for rname, extra in ROBUST:
        for m in ("loomhaz", "b2_dsa", "b7_dsta"):
            J.append(job(f"{ds}_rob_{rname}_{m}", {"protocol": ds, "method": m, "seed": 0, **extra}, cost=1.5))
    for m in TRANSFER:
        for s in range(3):
            J.append(job(f"x_{ds}_to_{other}_{m}_s{s}", {"protocol": "cross", "train_set": ds, "eval_set": other,
                                                        "method": m, "seed": s}))
    return J


KEY_ABL = ["no_agents", "no_td", "pooled", "with_age", "raw_boxes", "no_tau", "bce_same_net", "multi_same_net"]


def nexar_jobs():
    """Priority order (lanes run in order): main CV table, official-test predictions, extra seeds of ours,
    key ablations, remaining ablations. If the session runs out of time only the least important runs are cut."""
    J = []
    for m in METHODS:
        for f in range(5):
            J.append(job(f"ncv_{m}_f{f}_s0", {"protocol": "nexar_cv", "method": m, "fold": f, "seed": 0}, cost=2))
    for m in METHODS:
        for s in range(3):
            J.append(job(f"nfull_{m}_s{s}", {"protocol": "nexar_full", "method": m, "seed": s}, cost=2.5))
    for f in range(5):
        for s in (1, 2):
            J.append(job(f"ncv_loomhaz_f{f}_s{s}", {"protocol": "nexar_cv", "method": "loomhaz", "fold": f, "seed": s}, cost=2))
    rest = [n for n in ABLATIONS if n not in KEY_ABL]
    for name in KEY_ABL + rest:
        for f in range(3):
            J.append(job(f"ncv_abl_{name}_f{f}", {"protocol": "nexar_cv", "method": "loomhaz", "fold": f, "seed": 0,
                                                  **ABLATIONS[name]}, cost=2))
    J.append(job("ncv_abl_censor_alert_f0", {"protocol": "nexar_cv", "method": "loomhaz", "fold": 0, "censor_alert": True}, cost=2))
    return J


def nexar_transfer_head():
    """Account 1 processes the DAD / CCD test splits itself (Nexar data cannot leave the account), then runs
    Nexar -> DAD / CCD transfer. Placed at the start of lane gpu1, in order."""
    H = [{"name": f"pre_{d}_test", "script": "preprocess.py", "hours": 1.5,
          "args": {"dataset": d, "split": "test", "precision": "autocast"}} for d in ("dad", "ccd")]
    for other in ("dad", "ccd"):
        for m in TRANSFER:
            for s in range(3):
                H.append({"name": f"x_nexar_to_{other}_{m}_s{s}", "script": "train_head.py", "hours": 1.5,
                          "args": {"data": "/kaggle/input,{OUT}", "protocol": "cross", "train_set": "nexar_train",
                                   "eval_set": other, "method": m, "seed": s, "run": f"x_nexar_to_{other}_{m}_s{s}"}})
    return H


def vmae_jobs():
    """Backbone ablation on DAD: the same heads on VideoMAE-B tokens (dataset dad_vmae)."""
    J = []
    for m in ("loomhaz", "b1_probe", "b2_dsa", "b3_top", "b4_riskprop"):
        for s in range(3):
            J.append(job(f"dadvmae_{m}_s{s}", {"protocol": "dad", "method": m, "seed": s, "set_tag": "_vmae"}))
    for name in ("no_agents", "no_td", "pooled"):
        for s in range(3):
            J.append(job(f"dadvmae_abl_{name}_s{s}", {"protocol": "dad", "method": "loomhaz", "seed": s,
                                                      "set_tag": "_vmae", **ABLATIONS[name]}))
    return J


def detector_tail():
    """DAD test split re-tracked with YOLO11n / YOLO11m (same backbone), then models trained on YOLO11s tracks
    are evaluated on them (test-time detector swap). Runs at the end of one lane, in order."""
    T = []
    for w in ("yolo11n", "yolo11m"):
        T.append({"name": f"pre_dad_{w}", "script": "preprocess.py", "hours": 1.2,
                  "args": {"dataset": "dad", "split": "test", "precision": "autocast", "weights": f"{w}.pt",
                           "out_name": f"dad_y{w[-3:]}"}})
    for w in ("11n", "11m"):
        for m in ("loomhaz", "b2_dsa", "b7_dsta", "b1_probe"):
            T.append({"name": f"dad_det_y{w}_{m}", "script": "train_head.py", "hours": 1.0,
                      "args": {"data": "/kaggle/input,{OUT}", "protocol": "dad", "method": m, "seed": 0,
                               "set_tag": f"_y{w}", "tag_eval_only": True, "run": f"dad_det_y{w}_{m}"}})
    return T


def balance(J, init=None):
    lanes = {"gpu0": [], "gpu1": []}
    load = dict(init or {"gpu0": 0.0, "gpu1": 0.0})
    for j in J:                                   # keep the given priority order, assign to the lighter lane
        k = min(load, key=load.get)
        lanes[k].append({x: y for x, y in j.items() if x != "_cost"})
        load[k] += j["_cost"]
    return lanes, load


def main():
    which = sys.argv[1]
    J = {"ccd": lambda: dataset_jobs("ccd", "dad"), "dad": lambda: dataset_jobs("dad", "ccd"),
         "nexar": nexar_jobs, "dad_vmae": vmae_jobs}[which]()
    head_cost = 2 * 5.0 + 24 * 2.5 if which == "nexar" else 0.0     # transfer block placed on gpu1
    lanes, load = balance(J, {"gpu0": 0.0, "gpu1": head_cost})
    if which == "dad":
        lanes["gpu1"] += detector_tail()
    if which == "nexar":
        lanes["gpu1"] = nexar_transfer_head() + lanes["gpu1"]
    pip = ["ultralytics", "lap>=0.5.12", "av"] if which in ("dad", "nexar") else []
    out = {"session_hours": 11.5, "resume_glob": "runs/**", "pip": pip, **lanes}
    p = ROOT / "jobs" / f"heads_{which}.json"
    p.write_text(json.dumps(out, indent=1))
    print(f"{p}: {len(J)} runs, lane loads {load}")


if __name__ == "__main__":
    main()
