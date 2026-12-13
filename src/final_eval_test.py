import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

art = joblib.load("artifacts/final_logreg.joblib")
test = pd.read_parquet("data/processed/test.parquet")
X = test[art["features"]].to_numpy(dtype=np.float64)
y = test["label"].to_numpy(dtype=np.int64)
Z = art["scaler"].transform(np.log1p(art["imputer"].transform(X)))
s = art["model"].predict_proba(Z)[:, 1]
pred = s >= art["threshold"]

pos = int(y.sum())
tp = int((pred & (y == 1)).sum())
fp = int((pred & (y == 0)).sum())
fn = pos - tp
cost, never = fp + 10 * fn, 10 * pos
print("threshold:", art["threshold"])
print("ROC-AUC: %.4f | PR-AUC: %.4f" % (roc_auc_score(y, s), average_precision_score(y, s)))
print("cost:", cost, "| never-alert:", never, "| saving: %.1f%%" % (100 * (never - cost) / never))
print("alerts:", tp + fp, "| tp:", tp, "| fp:", fp, "| fn:", fn)
print("precision: %.3f | recall: %.3f" % (tp / (tp + fp) if tp + fp else 0.0, tp / pos))

t = test.assign(alert=pred)
fail_ids = set(t.loc[t["label"] == 1, "serial_number"])
caught = t[t["label"] == 1].groupby("serial_number")["alert"].any()
healthy = t[~t["serial_number"].isin(fail_ids)].groupby("serial_number")["alert"].any()
print("failing drives alerted:", int(caught.sum()), "of", len(caught))
print("healthy drives alerted:", int(healthy.sum()), "of", len(healthy))
