"""Score Nexar test predictions with the official metric (re-implementation of Nexar's evaluate_submission.py:
mean over offset groups of sklearn average precision, separately for the Public and Private halves).

usage: python src/score_nexar_test.py <solution.csv> <runs_dir> [<runs_dir> ...]
A run's clip score is its prediction at the last decision of each test clip, at the run's h* (from metrics.json).
Also writes a Kaggle-format submission per run (id,score) into results/nexar_test/.
"""

import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]


def official_score(solution, submission):
    merged = solution.merge(submission, on="id", how="left").fillna(0)
    return float(np.mean([average_precision_score(merged.loc[merged["group"] == g, "target"],
                                                  merged.loc[merged["group"] == g, "score"])
                          for g in merged["group"].unique()]))


def per_group(solution, submission):
    merged = solution.merge(submission, on="id", how="left").fillna(0)
    return {int(g): float(average_precision_score(merged.loc[merged.group == g, "target"], merged.loc[merged.group == g, "score"]))
            for g in sorted(merged.group.unique())}


def clip_scores(run_dir):
    z = np.load(os.path.join(run_dir, "preds.npz"))
    m = json.load(open(os.path.join(run_dir, "metrics.json")))
    key = f"s{m['h_star']}" if "h_star" in m and f"s{m['h_star']}" in z.files else None
    if key is None:                                   # fine-tuning runs: curves only (K bins of 0.2 s)
        h = m.get("h_star", 1.5)
        s = z["curves"][:, int(round(h / 0.2)) - 1]
    else:
        s = z[key]
    t, clip, ids = z["t"], z["clip"], z["clip_ids"]
    out = {}
    for c in np.unique(clip):
        mk = clip == c
        out[str(ids[c])] = float(s[mk][np.argmax(t[mk])])
    return pd.DataFrame({"id": list(out), "score": list(out.values())}), m


def main(sol_path, dirs):
    sol = pd.read_csv(sol_path, dtype={"id": str})
    rows = []
    out_dir = ROOT / "results" / "nexar_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    for d in dirs:
        for rd in sorted(glob.glob(f"{d}/**/runs/*nfull*", recursive=True) + glob.glob(f"{d}/**/runs/ft_nexar_full*", recursive=True)):
            if not (os.path.exists(os.path.join(rd, "preds.npz")) and os.path.exists(os.path.join(rd, "metrics.json"))):
                continue
            sub, m = clip_scores(rd)
            run = os.path.basename(rd)
            sub.to_csv(out_dir / f"{run}.csv", index=False)
            r = {"run": run, "group": re.sub(r"_s\d+$", "", run), "n_clips": len(sub)}
            for usage in ("Public", "Private"):
                sset = sol[sol.Usage == usage][["id", "target", "group"]]
                r[f"mAP_{usage}"] = official_score(sset, sub)
            r["mAP_all"] = official_score(sol[["id", "target", "group"]], sub)
            for g, v in per_group(sol[["id", "target", "group"]], sub).items():
                r[f"AP_group{g}"] = v
            rows.append(r)
    df = pd.DataFrame(rows)
    # SCORES_OUT lets partial rescoring (a subset of run folders) write elsewhere without replacing the full table
    df.to_csv(os.environ.get("SCORES_OUT", out_dir / "scores_by_run.csv"), index=False)
    g = df.drop(columns=["run"]).groupby("group").agg(["mean", "std"]).round(4)
    g.columns = [f"{a}{'' if b == 'mean' else '±'}" for a, b in g.columns]
    pd.set_option("display.width", 220)
    print(g.drop(columns=[c for c in g.columns if c.startswith("n_clips")]).to_string())
    print(f"\n{len(df)} runs scored; submissions in {out_dir}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
