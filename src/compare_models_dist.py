import numpy as np
import pandas as pd

from config import FEATURES

dev = pd.read_parquet("data/processed/dev.parquet")
ext = pd.read_parquet("data/processed/ext_ST8000NM0055.parquet")
dev0 = dev[dev["label"] == 0]
ext0 = ext[ext["label"] == 0]

rows = []
for c in FEATURES:
    a = np.log1p(dev0[c].dropna())
    b = np.log1p(ext0[c].dropna())
    rows.append({
        "feature": c,
        "dev_median_log": a.median(),
        "ext_median_log": b.median(),
        "shift_in_dev_sd": (b.median() - a.median()) / (a.std() or 1.0),
        "dev_nonzero_pct": 100 * (dev0[c] > 0).mean(),
        "ext_nonzero_pct": 100 * (ext0[c] > 0).mean(),
        "ext_nonzero_pct_pos": 100 * (ext.loc[ext["label"] == 1, c] > 0).mean(),
    })
res = pd.DataFrame(rows)
print("healthy rows only; log1p scale")
print(res.round(2).to_string(index=False))
res.to_csv("report/outputs/dist_dev_vs_ext.csv", index=False)
