"""Nexar cross-validation summary: per group mean (std) over folds/seeds at h*."""
import glob, json, re, sys
import numpy as np, pandas as pd
rows = []
for p in glob.glob(f"{sys.argv[1]}/**/runs/*/metrics.json", recursive=True):
    m = json.load(open(p))
    if "test_at_h_star" not in m: continue
    g = re.sub(r"_(f\d+_)?s\d+$|_f\d+$", "", m["run"]); t = m["test_at_h_star"]; sv = m.get("test", {}).get("survival", {})
    rows.append(dict(group=g, mAP=t.get("mAP"), AP05=t.get("AP@0.5"), AP10=t.get("AP@1.0"), AP15=t.get("AP@1.5"),
                     AUC=t.get("AUC_crops"), mAUC01=t.get("top_mAUC^0.1"), mTTA01=t.get("top_mTTA^0.1"), mAUC=t.get("top_mAUC"),
                     uAP=t.get("ustring_AP"), umTTA=t.get("ustring_mTTA"),
                     cidx=sv.get("cindex_td", np.nan), ece1=(sv.get("ece_1s") or {}).get("ece", np.nan), h=m["h_star"]))
df = pd.DataFrame(rows)
for c in df.columns:
    if c != "group": df[c] = pd.to_numeric(df[c], errors="coerce")
pd.set_option("display.width", 250)
g = df.drop(columns="h").groupby("group").agg(["mean", "std"]).round(3)
g.columns = [f"{a}{'' if b == 'mean' else '±'}" for a, b in g.columns]
keep = [c for c in g.columns if not g[c].isna().all()]
print(g[keep].to_string())
print("\nn per group:", df.groupby("group").size().to_dict())
