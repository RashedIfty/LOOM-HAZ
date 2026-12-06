"""Summarise a diagnostic grid: per variant mean (std) over seeds at h* and at every horizon."""
import glob, json, sys
import numpy as np, pandas as pd
rows = []
for p in glob.glob(f"{sys.argv[1]}/**/runs/*/metrics.json", recursive=True):
    m = json.load(open(p)); g = m["run"].rsplit("_s", 1)[0]
    for h in ["star", "1.0", "1.5", "2.0", "2.5"]:
        t = m["test_at_h_star"] if h == "star" else m["test"][f"h{h}"]
        sv = m.get("test", {}).get("survival", {})
        rows.append(dict(group=g, h=h, AP=t["ustring_AP"], mTTA=t["ustring_mTTA"], R80=t["ustring_TTA_R80"],
                         mAUC=t["top_mAUC"], mAUC01=t["top_mAUC^0.1"], mTTA01=t["top_mTTA^0.1"],
                         cidx=sv.get("cindex_td", np.nan), ece1=(sv.get("ece_1s") or {}).get("ece", np.nan)))
df = pd.DataFrame(rows)
pd.set_option("display.width", 220)
star = df[df.h == "star"].drop(columns="h").groupby("group").agg(["mean", "std"]).round(3)
star.columns = [f"{a}{'' if b == 'mean' else '±'}" for a, b in star.columns]
print(star.to_string())
if len(sys.argv) > 2:
    print(df[df.h != "star"].groupby(["group", "h"]).mean(numeric_only=True).round(3).to_string())
