from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from config import FEATURES, SEED
from cv_oof import oof_scores, undersample
from cv_utils import best_threshold

C_FN, C_FP = 10, 1
EXT = "data/processed/ext_ST8000NM0055.parquet"
OUT = Path("report/outputs")


def make():
    return LogisticRegression(C=0.001, max_iter=2000, random_state=SEED)


dev = pd.read_parquet("data/processed/dev.parquet")

# 1) threshold from out-of-fold scores on dev only
y_oof, s_oof = oof_scores(dev, make, seed=SEED)
thr = best_threshold(y_oof, s_oof, C_FN, C_FP)
threshold = thr["threshold"]
print("dev OOF:", thr)
print("dev OOF ROC-AUC:", round(roc_auc_score(y_oof, s_oof), 4))

# 2) final model fitted on ALL dev (undersampled 20:1)
X = dev[FEATURES].to_numpy(dtype=np.float64)
y = dev["label"].to_numpy(dtype=np.int64)
keep = undersample(y, 20, np.random.default_rng(SEED))
imp = SimpleImputer(strategy="median").fit(X[keep])
sc = StandardScaler().fit(np.log1p(imp.transform(X[keep])))
model = make().fit(sc.transform(np.log1p(imp.transform(X[keep]))), y[keep])

Path("artifacts").mkdir(exist_ok=True)
joblib.dump({"imputer": imp, "scaler": sc, "model": model,
             "threshold": threshold, "features": FEATURES},
            "artifacts/final_logreg.joblib")
print("saved artifacts/final_logreg.joblib | threshold:", threshold)

# 3) ONE evaluation on the external drive model (never used for any choice)
ext = pd.read_parquet(EXT)
Xe = ext[FEATURES].to_numpy(dtype=np.float64)
ye = ext["label"].to_numpy(dtype=np.int64)
Ze = sc.transform(np.log1p(imp.transform(Xe)))
print("NaN after preparation:", int(np.isnan(Ze).sum()))
se = model.predict_proba(Ze)[:, 1]

pred = se >= threshold
pos = int(ye.sum())
tp = int((pred & (ye == 1)).sum())
fp = int((pred & (ye == 0)).sum())
fn = pos - tp
cost = C_FP * fp + C_FN * fn
never = C_FN * pos
print("\n== external: ST8000NM0055, fixed dev threshold ==")
print("ROC-AUC: %.4f | PR-AUC: %.4f" % (roc_auc_score(ye, se), average_precision_score(ye, se)))
print("cost:", cost, "| never-alert cost:", never, "| saving: %.1f%%" % (100 * (never - cost) / never))
print("alerts:", tp + fp, "| tp:", tp, "| fp:", fp, "| fn:", fn)
print("precision: %.3f | recall: %.3f" % (tp / (tp + fp) if tp + fp else 0.0, tp / pos))

ext = ext.assign(alert=pred)
fail_ids = set(ext.loc[ext["label"] == 1, "serial_number"])
caught = ext[(ext["label"] == 1)].groupby("serial_number")["alert"].any()
healthy = ext[~ext["serial_number"].isin(fail_ids)].groupby("serial_number")["alert"].any()
print("failing drives alerted at least once: %d of %d" % (int(caught.sum()), len(caught)))
print("healthy drives alerted at least once: %d of %d" % (int(healthy.sum()), len(healthy)))

orc = best_threshold(ye, se, C_FN, C_FP)
print("\nfor reference only (threshold chosen ON the external data, optimistic):", orc)

pd.DataFrame([{
    "set": "ST8000NM0055", "threshold": threshold,
    "roc_auc": roc_auc_score(ye, se), "pr_auc": average_precision_score(ye, se),
    "cost": cost, "never_alert_cost": never, "alerts": tp + fp,
    "tp": tp, "fp": fp, "fn": fn, "failing_drives": len(caught),
    "failing_drives_alerted": int(caught.sum()), "healthy_drives": len(healthy),
    "healthy_drives_alerted": int(healthy.sum()),
    "oracle_threshold_cost": orc["cost"],
}]).to_csv(OUT / "final_external_results.csv", index=False)
print("saved report/outputs/final_external_results.csv")
