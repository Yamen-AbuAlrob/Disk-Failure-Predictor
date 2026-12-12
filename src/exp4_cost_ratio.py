from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from config import SEED
from cv_oof import oof_scores
from cv_utils import best_threshold

RATIOS = [5, 10, 20, 50]
SEEDS = [SEED, SEED + 1, SEED + 2]
OUT = Path("report/outputs")

dev = pd.read_parquet("data/processed/dev.parquet")
n_pos = int(dev["label"].sum())

models = {
    "logistic_C0.001": lambda s: LogisticRegression(C=0.001, max_iter=2000, random_state=s),
    "tree_depth4": lambda s: DecisionTreeClassifier(max_depth=4, random_state=s),
    "knn_K61": lambda s: KNeighborsClassifier(n_neighbors=61, algorithm="brute", n_jobs=-1),
}

rows = []
for mname, make in models.items():
    for seed in SEEDS:
        y, scores = oof_scores(dev, lambda: make(seed), seed=seed)
        for ratio in RATIOS:
            r = best_threshold(y, scores, c_fn=ratio, c_fp=1)
            alerts = r["tp"] + r["fp"]
            never = ratio * n_pos
            rows.append({
                "model": mname, "seed": seed, "ratio": ratio,
                "cost": r["cost"], "never_alert_cost": never,
                "saving_pct": 100 * (never - r["cost"]) / never,
                "alerts": alerts, "tp": r["tp"], "fn": r["fn"],
                "precision": r["tp"] / alerts if alerts else 0.0,
                "recall": r["tp"] / n_pos,
            })
    print("done", mname, flush=True)

raw = pd.DataFrame(rows)
raw.to_csv(OUT / "exp4_cost_ratio_raw.csv", index=False)
cols = ["cost", "never_alert_cost", "saving_pct", "alerts", "precision", "recall"]
agg = raw.groupby(["model", "ratio"], sort=False)[cols].mean().reset_index()
agg.to_csv(OUT / "exp4_cost_ratio_summary.csv", index=False)
print(agg.round(3).to_string(index=False))
