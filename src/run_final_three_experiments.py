from pathlib import Path

import numpy as np
import pandas as pd

from config import FEATURES, SEED

DEV = Path("data/processed/dev.parquet")
OUT = Path("report/outputs")


def prepare(df):
    X = df[FEATURES].to_numpy(dtype=np.float64).copy()
    medians = np.nanmedian(X, axis=0)
    missing = np.where(np.isnan(X))
    X[missing] = np.take(medians, missing[1])
    y = df["label"].to_numpy(dtype=np.int8)
    return X, y, medians


def balanced(X, y, per_positive=20, limit=30000, seed=SEED):
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    pn = min(len(pos), limit)
    nn = min(len(neg), pn * per_positive)
    ids = np.concatenate([
        rng.choice(pos, pn, replace=False),
        rng.choice(neg, nn, replace=False),
    ])
    rng.shuffle(ids)
    return X[ids], y[ids]


def scale(X, mean=None, std=None):
    if mean is None:
        mean = X.mean(axis=0)
    if std is None:
        std = X.std(axis=0)
        std[std == 0] = 1
    return (X - mean) / std, mean, std


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def fit_logistic(X, y, strength=0.01, epochs=35, lr=0.05):
    Xb = np.column_stack([np.ones(len(X)), X])
    w = np.zeros(Xb.shape[1])
    weights = np.where(y == 1, 10.0, 1.0)
    for _ in range(epochs):
        p = sigmoid(Xb @ w)
        grad = Xb.T @ (weights * (p - y)) / weights.sum()
        grad[1:] += strength * w[1:]
        w -= lr * grad
    return w


def predict(X, w):
    return sigmoid(np.column_stack([np.ones(len(X)), X]) @ w)


def metrics(y, scores, threshold=0.5):
    pred = (scores >= threshold).astype(int)
    tn = int(np.sum((y == 0) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    tp = int(np.sum((y == 1) & (pred == 1)))
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    cost = fp + 10 * fn
    return cost, precision, recall, f1


def roc_auc(y, scores):
    pos = scores[y == 1]
    neg = scores[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(scores)
    rank = np.empty(len(scores), dtype=float)
    i = 0
    while i < len(scores):
        j = i + 1
        while j < len(scores) and scores[order[j]] == scores[order[i]]:
            j += 1
        rank[order[i:j]] = (i + j + 1) / 2
        i = j
    return (rank[y == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


df = pd.read_parquet(DEV)
train_ids = set(pd.read_csv("data/splits/train_drives.csv")["serial_number"])
val_ids = set(pd.read_csv("data/splits/val_drives.csv")["serial_number"])
train = df[df["serial_number"].isin(train_ids)].copy()
val = df[df["serial_number"].isin(val_ids)].copy()
X_raw, y, medians = prepare(train)
X_val_raw = val[FEATURES].to_numpy(dtype=np.float64).copy()
missing = np.where(np.isnan(X_val_raw))
X_val_raw[missing] = np.take(medians, missing[1])
y_val = val["label"].to_numpy(dtype=np.int8)

X_scaled, mean, std = scale(X_raw)
X_val_scaled, _, _ = scale(X_val_raw, mean, std)
X_train_b, y_train_b = balanced(X_scaled, y)
X_val_b = X_val_scaled

# Experiment 1: All features vs selected features vs PCA.
correlations = np.array([
    abs(np.corrcoef(X_raw[:, i], y)[0, 1]) if np.std(X_raw[:, i]) > 0 else 0
    for i in range(X_raw.shape[1])
])
selected_idx = np.argsort(correlations)[-8:]

centered = X_scaled - X_scaled.mean(axis=0)
_, _, vh = np.linalg.svd(centered, full_matrices=False)
components = vh[:8]
X_pca = centered @ components.T
X_val_centered = X_val_scaled - X_scaled.mean(axis=0)
X_val_pca = X_val_centered @ components.T
X_pca_b, y_pca_b = balanced(X_pca, y)

feature_results = []
for name, x_train, x_val in [
    ("all_features", X_train_b, X_val_b),
    ("selected_8_features", X_train_b[:, selected_idx], X_val_b[:, selected_idx]),
    ("pca_8_components", X_pca_b, X_val_pca),
]:
    w = fit_logistic(x_train, y_train_b if name != "pca_8_components" else y_pca_b)
    scores = predict(x_val, w)
    cost, precision, recall, f1 = metrics(y_val, scores)
    feature_results.append({
        "experiment": name,
        "cost_threshold_0.5": cost,
        "roc_auc": roc_auc(y_val, scores),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    })

# Experiment 2: Grouped cross-validation on drives (regularization strength).
dev_fold = df.copy()
cv_results = []
for strength in [0.001, 0.01, 0.1, 1.0]:
    fold_costs = []
    fold_aucs = []
    for fold in range(5):
        tr = dev_fold[dev_fold["fold"] != fold]
        va = dev_fold[dev_fold["fold"] == fold]
        xt, yt, med = prepare(tr)
        xv = va[FEATURES].to_numpy(dtype=np.float64).copy()
        missing = np.where(np.isnan(xv))
        xv[missing] = np.take(med, missing[1])
        yv = va["label"].to_numpy(dtype=np.int8)
        xt, train_mean, train_std = scale(xt)
        xv, _, _ = scale(xv, train_mean, train_std)
        xt, yt = balanced(xt, yt, seed=SEED + fold)
        w = fit_logistic(xt, yt, strength=strength)
        scores = predict(xv, w)
        fold_costs.append(metrics(yv, scores)[0])
        fold_aucs.append(roc_auc(yv, scores))
    cv_results.append({
        "experiment": "grouped_cv_strength",
        "strength": strength,
        "mean_cost": np.mean(fold_costs),
        "mean_roc_auc": np.mean(fold_aucs),
    })

# Experiment 3: Robustness to missing values and noise.
robust_w = fit_logistic(X_train_b, y_train_b)
robust_results = []
for name, x_test in [("clean", X_val_scaled.copy())]:
    scores = predict(x_test, robust_w)
    cost, precision, recall, f1 = metrics(y_val, scores)
    robust_results.append({"experiment": name, "cost": cost, "roc_auc": roc_auc(y_val, scores),
                           "precision": precision, "recall": recall, "f1": f1})

missing_test = X_val_scaled.copy()
rng = np.random.default_rng(SEED)
missing_mask = rng.random(missing_test.shape) < 0.05
column_medians = np.nanmedian(missing_test, axis=0)
missing_test[missing_mask] = np.take(column_medians, np.where(missing_mask)[1])
scores = predict(missing_test, robust_w)
cost, precision, recall, f1 = metrics(y_val, scores)
robust_results.append({"experiment": "5_percent_missing_imputed", "cost": cost,
                       "roc_auc": roc_auc(y_val, scores), "precision": precision,
                       "recall": recall, "f1": f1})

noise_test = X_val_scaled + rng.normal(0, 0.2, X_val_scaled.shape)
scores = predict(noise_test, robust_w)
cost, precision, recall, f1 = metrics(y_val, scores)
robust_results.append({"experiment": "gaussian_noise_0.2", "cost": cost,
                       "roc_auc": roc_auc(y_val, scores), "precision": precision,
                       "recall": recall, "f1": f1})

OUT.mkdir(parents=True, exist_ok=True)
pd.DataFrame(feature_results).to_csv(OUT / "feature_pca_results.csv", index=False)
pd.DataFrame(cv_results).to_csv(OUT / "grouped_cv_results.csv", index=False)
pd.DataFrame(robust_results).to_csv(OUT / "robustness_results.csv", index=False)

print("FEATURE/PCA:")
print(pd.DataFrame(feature_results).to_string(index=False))
print("\nGROUPED CV:")
print(pd.DataFrame(cv_results).to_string(index=False))
print("\nROBUSTNESS:")
print(pd.DataFrame(robust_results).to_string(index=False))
