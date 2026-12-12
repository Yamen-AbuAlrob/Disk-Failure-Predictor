from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

from config import SEED
from cv_oof import oof_scores
from cv_utils import best_threshold

C_FN, C_FP = 10, 1
OUT = Path("report/outputs")
OUT.mkdir(parents=True, exist_ok=True)

dev = pd.read_parquet("data/processed/dev.parquet")

models = {
    "logistic_regression": lambda: LogisticRegression(max_iter=1000, random_state=SEED),
    "gaussian_nb": lambda: GaussianNB(),
    "decision_tree_d5": lambda: DecisionTreeClassifier(max_depth=5, random_state=SEED),
    "random_forest": lambda: RandomForestClassifier(
        n_estimators=100, max_depth=8, n_jobs=-1, random_state=SEED),
}

rows = []
y_ref = dev["label"].to_numpy()
rows.append({"model": "baseline_never_alert", "roc_auc": 0.5, "pr_auc": y_ref.mean(),
             "threshold": float("inf"), "cost": C_FN * int(y_ref.sum()),
             "precision": 0.0, "recall": 0.0, "alerts": 0})

for name, make in models.items():
    print("running", name, "...", flush=True)
    y, s = oof_scores(dev, make)
    r = best_threshold(y, s, C_FN, C_FP)
    alerts = r["tp"] + r["fp"]
    rows.append({
        "model": name,
        "roc_auc": roc_auc_score(y, s),
        "pr_auc": average_precision_score(y, s),
        "threshold": r["threshold"],
        "cost": r["cost"],
        "precision": r["tp"] / alerts if alerts else 0.0,
        "recall": r["tp"] / (r["tp"] + r["fn"]),
        "alerts": alerts,
    })

res = pd.DataFrame(rows)
print(res.round(4).to_string(index=False))
res.to_csv(OUT / "model_comparison.csv", index=False)
print("saved:", OUT / "model_comparison.csv")
