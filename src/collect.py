"""Collect metrics.json of all head runs into one table, and summarise mean +- std over seeds/folds.

usage: python src/collect.py <results_dir> [<results_dir> ...]   (directories containing out/runs/*/metrics.json)
Writes results/tables/runs.csv and results/tables/summary.csv.
"""

import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["mAP", "AP@0.5", "AP@1.0", "AP@1.5", "AUC_crops", "ustring_AP", "ustring_mTTA", "ustring_TTA_R80",
        "video_AP", "top_mAUC^0.1", "top_mTTA^0.1", "top_mAUC", "top_AUC^0.1@0.5s", "top_AUC^0.1@1.0s", "top_AUC^0.1@1.5s"]


def group_of(run):
    """Experiment group = run name without its seed / fold suffix."""
    return re.sub(r"_(f\d+_)?s\d+$|_f\d+$", "", run)


def main(dirs):
    rows = []
    for d in dirs:
        for p in glob.glob(f"{d}/**/runs/*/metrics.json", recursive=True):
            m = json.load(open(p))
            if "test_at_h_star" not in m:
                continue
            r = {"run": m["run"], "group": group_of(m["run"]), "method": m["method"], "h_star": m.get("h_star"),
                 "protocol": m["args"]["protocol"], "seed": m["args"].get("seed"), "fold": m["args"].get("fold"),
                 "n_params": m.get("n_params"), "train_min": m.get("train_minutes"), "source": d}
            r.update({k: m["test_at_h_star"].get(k) for k in KEYS})
            sv = m.get("test", {}).get("survival")
            if sv:
                r.update(cindex=sv["cindex_td"], ibs=sv["ibs"], ece_1s=sv["ece_1s"]["ece"], ece_2s=sv["ece_2s"]["ece"],
                         brier_1s=sv["ece_1s"]["brier"], mono_viol=sv["monotone_violation"])
            rows.append(r)
    df = pd.DataFrame(rows).drop_duplicates("run", keep="last")
    out = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "runs.csv", index=False)
    num = [c for c in df.columns if c not in ("run", "group", "method", "protocol", "source") and df[c].dtype != object]
    agg = df.groupby("group")[num].agg(["mean", "std", "count"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.to_csv(out / "summary.csv")
    show = [c for c in ("mAP_mean", "mAP_std", "AUC_crops_mean", "ustring_AP_mean", "ustring_AP_std", "ustring_mTTA_mean",
                        "top_mAUC^0.1_mean", "top_mTTA^0.1_mean", "cindex_mean", "ece_1s_mean", "seed_count") if c in agg]
    pd.set_option("display.width", 250)
    print(agg[show].round(4).to_string())
    print(f"\n{len(df)} runs -> {out}/runs.csv, summary.csv")


if __name__ == "__main__":
    main(sys.argv[1:] or [str(ROOT / "results")])
