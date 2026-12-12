import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier

from config import SEED
from cv_oof import oof_scores
from cv_utils import best_threshold

C_FN, C_FP = 10, 1
OUT = Path("report/outputs")
OUT.mkdir(parents=True, exist_ok=True)

which = sys.argv[1]            # "logistic" or "knn"
makers = {
    "logistic": lambda: LogisticRegression(max_iter=1000, random_state=SEED),
    "knn": lambda: KNeighborsClassifier(n_neighbors=15, algorithm="brute", n_jobs=-1),
}
configs = {
    "raw": dict(log=False, scale=False),
    "scaled": dict(log=False, scale=True),
    "log1p_scaled": dict(log=True, scale=True),
}

dev = pd.read_parquet("data/processed/dev.parquet")
rows = []
for name, cfg in configs.items():
    t = time.time()
    y, s = oof_scores(dev, makers[which], **cfg)
    r = best_threshold(y, s, C_FN, C_FP)
    alerts = r["tp"] + r["fp"]
    rows.append({
        "model": which, "config": name,
        "roc_auc": roc_auc_score(y, s), "pr_auc": average_precision_score(y, s),
        "cost": r["cost"], "threshold": r["threshold"],
        "precision": r["tp"] / alerts if alerts else 0.0,
        "recall": r["tp"] / (r["tp"] + r["fn"]),
        "alerts": alerts, "seconds": round(time.time() - t),
    })
    print(rows[-1], flush=True)

res = pd.DataFrame(rows)
print(res.round(4).to_string(index=False))
res.to_csv(OUT / f"exp1_{which}.csv", index=False)
print("never-alert cost:", C_FN * int(dev["label"].sum()))
