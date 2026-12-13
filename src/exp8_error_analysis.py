from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from config import SEED
from cv_oof import oof_scores
from cv_utils import best_threshold

OUT = Path("report/outputs")
dev = pd.read_parquet("data/processed/dev.parquet")

need = {"serial_number", "date", "label", "days_to_failure"}
absent = need - set(dev.columns)
if absent:
    print("missing columns:", absent)
    print(list(dev.columns))
    raise SystemExit(1)

y, scores = oof_scores(
    dev, lambda: LogisticRegression(C=0.001, max_iter=2000, random_state=SEED), seed=SEED)
r = best_threshold(y, scores, c_fn=10, c_fp=1)
thr = r["threshold"]
print("row level:", r)
dev = dev.assign(score=scores, alert=(scores >= thr))

SIGNALS = ["smart_5_raw", "smart_187_raw", "smart_188_raw", "smart_197_raw"]

pos = dev[dev["label"] == 1]
g = pos.groupby("serial_number")
drives = pd.DataFrame({"positive_rows": g.size(), "alerted_rows": g["alert"].sum()})
drives["caught"] = drives["alerted_rows"] > 0
drives["first_alert_days_before"] = (
    pos[pos["alert"]].groupby("serial_number")["days_to_failure"].max())
for c in SIGNALS:
    drives[c + "_any_nonzero"] = g[c].max().fillna(0) > 0
drives.to_csv(OUT / "exp8_failing_drives.csv")

n = len(drives)
caught = int(drives["caught"].sum())
print("\nfailing drives:", n, "| alerted at least once in the 30-day window:", caught,
      "(%.1f%%)" % (100 * caught / n))
lead = drives.loc[drives["caught"], "first_alert_days_before"]
print("days before failure of the FIRST alert (caught drives):")
print(lead.describe().round(1).to_string())
print("caught with at least 7 days notice:", int((lead >= 7).sum()),
      "| at least 14 days:", int((lead >= 14).sum()))

print("\ncaught vs missed drives:")
cols = [c + "_any_nonzero" for c in SIGNALS]
print(drives.groupby("caught")[cols].mean().round(2).to_string())
print(drives.groupby("caught")["positive_rows"].median().to_string())

fail_ids = set(drives.index)
healthy = dev[~dev["serial_number"].isin(fail_ids)]
h = healthy.groupby("serial_number")["alert"].any()
print("\nhealthy drives:", len(h), "| alerted at least once:", int(h.sum()),
      "(%.1f%%)" % (100 * h.mean()))
early = dev[dev["serial_number"].isin(fail_ids) & (dev["label"] == 0)]
print("rows of failing drives older than 30 days before failure:", len(early),
      "| alerted:", int(early["alert"].sum()))
