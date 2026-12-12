from pathlib import Path

import numpy as np
import pandas as pd

from config import FEATURES, SEED

DATA = Path("data/processed/dev.parquet")
OUT = Path("report/outputs")
FN_COST = 10
FP_COST = 1


def prepare(df):
    X = df[FEATURES].to_numpy(dtype=np.float64).copy()
    medians = np.nanmedian(X, axis=0)
    indices = np.where(np.isnan(X))
    X[indices] = np.take(medians, indices[1])
    y = df["label"].to_numpy(dtype=np.int8)
    return X, y, medians


def scale_train(X):
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1
    return mean, std, (X - mean) / std


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


def balanced_sample(X, y, positive_limit=30000, seed=SEED):
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    pos_n = min(len(pos), positive_limit)
    neg_n = min(len(neg), pos_n * 20)
    pos_ids = rng.choice(pos, pos_n, replace=False)
    neg_ids = rng.choice(neg, neg_n, replace=False)
    ids = np.concatenate([pos_ids, neg_ids])
    rng.shuffle(ids)
    return X[ids], y[ids]


def fit_logistic(X, y, epochs=80, lr=0.05):
    Xb = np.column_stack([np.ones(len(X)), X])
    w = np.zeros(Xb.shape[1])
    weights = np.where(y == 1, 10.0, 1.0)
    for _ in range(epochs):
        pred = sigmoid(Xb @ w)
        grad = Xb.T @ (weights * (pred - y)) / weights.sum()
        w -= lr * grad
    return w


def fit_linear_svm(X, y, epochs=40, lr=0.01, c=0.01):
    Xb = np.column_stack([np.ones(len(X)), X])
    yy = np.where(y == 1, 1.0, -1.0)
    w = np.zeros(Xb.shape[1])
    for epoch in range(epochs):
        step = lr / (1 + epoch / 10)
        margins = yy * (Xb @ w)
        active = margins < 1
        grad = w.copy()
        grad[0] = 0
        grad -= c * (Xb[active].T @ yy[active]) / len(X)
        w -= step * grad
    return w


def roc_auc(y, scores):
    pos = scores[y == 1]
    neg = scores[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=np.float64)
    i = 0
    while i < len(scores):
        j = i + 1
        while j < len(scores) and scores[order[j]] == scores[order[i]]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2
        i = j
    return (ranks[y == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def metrics(y, pred):
    tn = int(np.sum((y == 0) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    tp = int(np.sum((y == 1) & (pred == 1)))
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    cost = fp * FP_COST + fn * FN_COST
    return cost, tn, fp, fn, tp, precision, recall, f1


def find_threshold(y, scores):
    thresholds = np.unique(scores)
    if len(thresholds) > 500:
        thresholds = np.quantile(scores, np.linspace(0.01, 0.99, 99))
    best = None
    for threshold in thresholds:
        pred = (scores >= threshold).astype(int)
        result = metrics(y, pred)
        candidate = (result[0], -threshold, threshold, *result[1:],)
        if best is None or candidate[:2] < best[:2]:
            best = candidate
    return best[2], best[0], best[3], best[4], best[5], best[6], best[7], best[8], best[9]


df = pd.read_parquet(DATA)
train_ids = set(pd.read_csv("data/splits/train_drives.csv")["serial_number"])
val_ids = set(pd.read_csv("data/splits/val_drives.csv")["serial_number"])
train = df[df["serial_number"].isin(train_ids)].copy()
val = df[df["serial_number"].isin(val_ids)].copy()

X_train, y_train, medians = prepare(train)
X_val_raw = val[FEATURES].to_numpy(dtype=np.float64).copy()
X_val_raw[np.isnan(X_val_raw)] = np.take(medians, np.where(np.isnan(X_val_raw))[1])
y_val = val["label"].to_numpy(dtype=np.int8)

mean, std, X_train_scaled = scale_train(X_train)
X_val = (X_val_raw - mean) / std
X_train_bal, y_train_bal = balanced_sample(X_train_scaled, y_train)

logistic_w = fit_logistic(X_train_bal, y_train_bal)
svm_w = fit_linear_svm(X_train_bal, y_train_bal)

logistic_scores = sigmoid(np.column_stack([np.ones(len(X_val)), X_val]) @ logistic_w)
svm_scores = np.column_stack([np.ones(len(X_val)), X_val]) @ svm_w

results = []
for name, scores in {
    "baseline_most_frequent": np.zeros(len(y_val), dtype=np.float64),
    "logistic_regression_numpy": logistic_scores,
    "linear_svm_numpy": svm_scores,
}.items():
    threshold, cost, tn, fp, fn, tp, precision, recall, f1 = find_threshold(y_val, scores)
    results.append({
        "model": name,
        "threshold": threshold,
        "expected_cost": cost,
        "roc_auc": roc_auc(y_val, scores),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    })

result_df = pd.DataFrame(results)
print(result_df.to_string(index=False))
OUT.mkdir(parents=True, exist_ok=True)
result_df.to_csv(OUT / "initial_experiment_results.csv", index=False)
print("\nsaved:", OUT / "initial_experiment_results.csv")
