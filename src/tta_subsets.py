"""Offline TTA analysis on stored per-speed predictions (no GPU): official Nexar mAP for each single speed
and each speed subset. usage: python src/tta_subsets.py <solution.csv> <tta_run_dir> [...]"""
import itertools, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from score_nexar_test import official_score

def main(sol_path, dirs):
    sol = pd.read_csv(sol_path, dtype={"id": str})
    rows = []
    for rd in dirs:
        z = np.load(os.path.join(rd, "preds.npz"))
        m = json.load(open(os.path.join(rd, "metrics.json")))
        sp = m["tta_speeds"]
        h = m.get("h_star", 1.5)
        col = lambda c: c[:, int(round(h / 0.2)) - 1] if c.ndim == 2 and c.shape[1] > 1 else c.reshape(len(c), -1)[:, 0]
        cs = {s: col(z[f"curves_s{s}"]) for s in sp}
        ids = z["clip_ids"][z["clip"]]
        r = {"run": os.path.basename(rd)}
        for k in range(1, len(sp) + 1):
            for sub in itertools.combinations(sp, k):
                sc = np.mean([cs[s] for s in sub], 0)
                r["+".join(f"{s:g}" for s in sub)] = official_score(sol, pd.DataFrame({"id": ids.astype(str), "score": sc}))
        rows.append(r)
    df = pd.DataFrame(rows).set_index("run")
    print(df.round(4).to_string())
    return df

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
