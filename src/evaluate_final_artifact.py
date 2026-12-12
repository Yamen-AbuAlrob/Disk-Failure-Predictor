from pathlib import Path

import numpy as np
import pandas as pd

ARTIFACT = Path("artifacts/disk_failure_model.npz")
OUT = Path("report/outputs/final_artifact_test_results.csv")

model = np.load(ARTIFACT, allow_pickle=True)
features = model["features"].tolist()
test = pd.read_parquet("data/processed/test.parquet")

X = test[features].to_numpy(dtype=np.float64).copy()
missing = np.where(np.isnan(X))
X[missing] = np.take(model["medians"], missing[1])
X_scaled = (X - model["mean"]) / model["std"]
Xb = np.column_stack([np.ones(len(X_scaled)), X_scaled])
z = np.clip(Xb @ model["weights"], -500, 500)
scores = 1.0 / (1.0 + np.exp(-z))
y = test["label"].to_numpy(dtype=np.int8)
threshold = float(model["threshold"])
pred = (scores >= threshold).astype(int)

tn = int(np.sum((y == 0) & (pred == 0)))
fp = int(np.sum((y == 0) & (pred == 1)))
fn = int(np.sum((y == 1) & (pred == 0)))
tp = int(np.sum((y == 1) & (pred == 1)))
precision = tp / (tp + fp) if tp + fp else 0
recall = tp / (tp + fn) if tp + fn else 0
f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0

# NumPy ROC-AUC; this is rank-based and requires no scikit-learn import.
pos = scores[y == 1]
neg = scores[y == 0]
order = np.argsort(scores)
rank = np.empty(len(scores), dtype=float)
i = 0
while i < len(scores):
    j = i + 1
    while j < len(scores) and scores[order[j]] == scores[order[i]]:
        j += 1
    rank[order[i:j]] = (i + j + 1) / 2
    i = j
auc = (rank[y == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))

result = pd.DataFrame([{
    "threshold": threshold,
    "cost_fn10": fp + 10 * fn,
    "roc_auc": auc,
    "precision": precision,
    "recall": recall,
    "f1": f1,
    "tn": tn,
    "fp": fp,
    "fn": fn,
    "tp": tp,
}])
OUT.parent.mkdir(parents=True, exist_ok=True)
result.to_csv(OUT, index=False)
print(result.to_string(index=False))
print("saved:", OUT)
