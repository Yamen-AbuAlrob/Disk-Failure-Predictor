from pathlib import Path

import numpy as np
import pandas as pd

from config import FEATURES, SEED

OUT = Path("report/outputs")
OUT.mkdir(parents=True, exist_ok=True)


def prepare(df):
    X = df[FEATURES].to_numpy(dtype=np.float64).copy()
    medians = np.nanmedian(X, axis=0)
    missing = np.where(np.isnan(X))
    X[missing] = np.take(medians, missing[1])
    y = df["label"].to_numpy(dtype=np.int8)
    return X, y, medians


def balanced_sample(X, y, positive_limit=5000, negative_multiplier=20):
    rng = np.random.default_rng(SEED)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    pn = min(len(pos), positive_limit)
    nn = min(len(neg), pn * negative_multiplier)
    ids = np.concatenate([
        rng.choice(pos, pn, replace=False),
        rng.choice(neg, nn, replace=False),
    ])
    rng.shuffle(ids)
    return X[ids], y[ids]


def scale_fit(X):
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1
    return mean, std, (X - mean) / std


def knn_scores(X_train, y_train, X_query, k=31, chunk_size=250):
    scores = np.empty(len(X_query), dtype=np.float64)
    for start in range(0, len(X_query), chunk_size):
        end = min(start + chunk_size, len(X_query))
        distances = np.sum((X_query[start:end, None, :] - X_train[None, :, :]) ** 2, axis=2)
        nearest = np.argpartition(distances, k - 1, axis=1)[:, :k]
        scores[start:end] = y_train[nearest].mean(axis=1)
    return scores


def confusion_metrics(y, scores, threshold):
    pred = (scores >= threshold).astype(int)
    tn = int(np.sum((y == 0) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    tp = int(np.sum((y == 1) & (pred == 1)))
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    return tn, fp, fn, tp, precision, recall, f1


def find_cost_threshold(y, scores, fn_cost=10):
    thresholds = np.unique(np.quantile(scores, np.linspace(0.01, 0.99, 99)))
    best = None
    for threshold in thresholds:
        tn, fp, fn, tp, precision, recall, f1 = confusion_metrics(y, scores, threshold)
        cost = fp + fn_cost * fn
        candidate = (cost, -threshold, threshold, tn, fp, fn, tp, precision, recall, f1)
        if best is None or candidate[:2] < best[:2]:
            best = candidate
    return best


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


dev = pd.read_parquet("data/processed/dev.parquet")
test = pd.read_parquet("data/processed/test.parquet")
train_ids = set(pd.read_csv("data/splits/train_drives.csv")["serial_number"])
val_ids = set(pd.read_csv("data/splits/val_drives.csv")["serial_number"])
train = dev[dev["serial_number"].isin(train_ids)].copy()
val = dev[dev["serial_number"].isin(val_ids)].copy()

X_train_raw, y_train, medians = prepare(train)
X_train, y_train = balanced_sample(X_train_raw, y_train)
mean, std, X_train_scaled = scale_fit(X_train)

X_val_raw = val[FEATURES].to_numpy(dtype=np.float64).copy()
missing = np.where(np.isnan(X_val_raw))
X_val_raw[missing] = np.take(medians, missing[1])
y_val = val["label"].to_numpy(dtype=np.int8)
X_val_scaled = (X_val_raw - mean) / std

# Experiment 1: NumPy scratch KNN, raw and scaled features.
X_val_raw_scaled_shape = X_val_raw
raw_knn_scores = knn_scores(X_train, y_train, X_val_raw_scaled_shape, k=31)
scaled_knn_scores = knn_scores(X_train_scaled, y_train, X_val_scaled, k=31)

knn_results = []
for name, scores in [("knn_raw", raw_knn_scores), ("knn_scaled", scaled_knn_scores)]:
    best = find_cost_threshold(y_val, scores)
    cost, _, threshold, tn, fp, fn, tp, precision, recall, f1 = best
    knn_results.append({"experiment": name, "threshold": threshold,
                        "cost": cost, "roc_auc": roc_auc(y_val, scores),
                        "precision": precision, "recall": recall, "f1": f1,
                        "tn": tn, "fp": fp, "fn": fn, "tp": tp})

# Experiment 2: cost-ratio sensitivity.
sensitivity = []
for fn_cost in [5, 10, 20, 50]:
    best = find_cost_threshold(y_val, scaled_knn_scores, fn_cost=fn_cost)
    cost, _, threshold, tn, fp, fn, tp, precision, recall, f1 = best
    sensitivity.append({"fn_to_fp_cost_ratio": fn_cost, "threshold": threshold,
                        "cost_at_ratio": cost, "precision": precision,
                        "recall": recall, "f1": f1,
                        "tn": tn, "fp": fp, "fn": fn, "tp": tp})

# Experiment 3: final test set (run once).
X_test_raw = test[FEATURES].to_numpy(dtype=np.float64).copy()
missing = np.where(np.isnan(X_test_raw))
X_test_raw[missing] = np.take(medians, missing[1])
y_test = test["label"].to_numpy(dtype=np.int8)
X_test_scaled = (X_test_raw - mean) / std
final_threshold = find_cost_threshold(y_val, scaled_knn_scores, fn_cost=10)[2]
final_scores = knn_scores(X_train_scaled, y_train, X_test_scaled, k=31)
tn, fp, fn, tp, precision, recall, f1 = confusion_metrics(y_test, final_scores, final_threshold)
final_test = [{"threshold": final_threshold,
               "cost_fn10": fp + 10 * fn,
               "roc_auc": roc_auc(y_test, final_scores),
               "precision": precision, "recall": recall, "f1": f1,
               "tn": tn, "fp": fp, "fn": fn, "tp": tp}]

pd.DataFrame(knn_results).to_csv(OUT / "knn_results.csv", index=False)
pd.DataFrame(sensitivity).to_csv(OUT / "cost_sensitivity_results.csv", index=False)
pd.DataFrame(final_test).to_csv(OUT / "final_test_results.csv", index=False)

print("KNN:")
print(pd.DataFrame(knn_results).to_string(index=False))
print("\nCOST SENSITIVITY:")
print(pd.DataFrame(sensitivity).to_string(index=False))
print("\nFINAL TEST (used once):")
print(pd.DataFrame(final_test).to_string(index=False))
