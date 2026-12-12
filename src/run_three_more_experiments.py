from pathlib import Path

import numpy as np
import pandas as pd

from config import FEATURES, SEED

DATA = Path("data/processed/dev.parquet")
OUT = Path("report/outputs")
OUT.mkdir(parents=True, exist_ok=True)


def prepare(df):
    X = df[FEATURES].to_numpy(dtype=np.float64).copy()
    medians = np.nanmedian(X, axis=0)
    missing = np.where(np.isnan(X))
    X[missing] = np.take(medians, missing[1])
    y = df["label"].to_numpy(dtype=np.int8)
    return X, y, medians


def balanced_sample(X, y, positive_limit=20000, negative_multiplier=20, seed=SEED):
    rng = np.random.default_rng(seed)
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


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def fit_logistic(X, y, epochs=50, lr=0.05):
    Xb = np.column_stack([np.ones(len(X)), X])
    w = np.zeros(Xb.shape[1])
    weights = np.where(y == 1, 10.0, 1.0)
    for _ in range(epochs):
        p = sigmoid(Xb @ w)
        grad = Xb.T @ (weights * (p - y)) / weights.sum()
        w -= lr * grad
    return w


def predict_logistic(X, w):
    Xb = np.column_stack([np.ones(len(X)), X])
    return sigmoid(Xb @ w)


def fit_gaussian_nb(X, y):
    classes = np.array([0, 1])
    priors = np.array([np.mean(y == c) for c in classes])
    means = np.array([X[y == c].mean(axis=0) for c in classes])
    vars_ = np.array([X[y == c].var(axis=0) + 1e-6 for c in classes])
    return priors, means, vars_


def gaussian_nb_scores(X, priors, means, vars_):
    log_scores = []
    for c in range(2):
        log_prob = -0.5 * np.sum(np.log(2 * np.pi * vars_[c]))
        log_prob -= 0.5 * np.sum(((X - means[c]) ** 2) / vars_[c], axis=1)
        log_scores.append(np.log(priors[c]) + log_prob)
    log_scores = np.column_stack(log_scores)
    shifted = log_scores - log_scores.max(axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    return exp_scores[:, 1] / exp_scores.sum(axis=1)


class ScratchDecisionNode:
    def __init__(self, depth=0, prediction=0):
        self.depth = depth
        self.prediction = prediction
        self.feature = None
        self.threshold = None
        self.left = None
        self.right = None


class ScratchDecisionTree:
    def __init__(self, max_depth=5, min_samples_leaf=100):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf

    def gini(self, y):
        if len(y) == 0:
            return 0.0
        p = np.mean(y)
        return 2 * p * (1 - p)

    def build(self, X, y, depth):
        positive_rate = np.mean(y)
        node = ScratchDecisionNode(depth, int(positive_rate >= 0.5))
        if depth >= self.max_depth or len(y) < 2 * self.min_samples_leaf:
            return node

        impurity = self.gini(y)
        best_gain = 0.0
        best_feature = None
        best_threshold = None

        for feature in range(X.shape[1]):
            order = np.argsort(X[:, feature])
            sorted_x = X[order, feature]
            sorted_y = y[order]
            for i in range(self.min_samples_leaf,
                           len(y) - self.min_samples_leaf + 1):
                if sorted_x[i - 1] == sorted_x[i]:
                    continue
                left_y = sorted_y[:i]
                right_y = sorted_y[i:]
                gain = impurity - (
                    len(left_y) / len(y) * self.gini(left_y)
                    + len(right_y) / len(y) * self.gini(right_y)
                )
                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature
                    best_threshold = (sorted_x[i - 1] + sorted_x[i]) / 2

        if best_feature is None:
            return node

        left = X[:, best_feature] <= best_threshold
        node.feature = best_feature
        node.threshold = best_threshold
        node.left = self.build(X[left], y[left], depth + 1)
        node.right = self.build(X[~left], y[~left], depth + 1)
        node.prediction = int(np.mean(y) >= 0.5)
        return node

    def fit(self, X, y):
        self.root = self.build(X, y, 0)
        return self

    def predict_node(self, node, row):
        if node.feature is None:
            return node.prediction
        if row[node.feature] <= node.threshold:
            return self.predict_node(node.left, row)
        return self.predict_node(node.right, row)

    def predict_positive_rate(self, X):
        # Use a fallback leaf probability for a smoother display: run each row
        # through the learned hard classifications.
        return np.array([self.predict_node(self.root, row) for row in X], dtype=float)


def metrics(y, pred):
    tn = int(np.sum((y == 0) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    tp = int(np.sum((y == 1) & (pred == 1)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    cost = fp + 10 * fn
    return cost, tn, fp, fn, tp, precision, recall, f1


def evaluate(y, scores):
    thresholds = np.unique(np.append(
        np.quantile(scores, np.linspace(0.01, 0.99, 99)),
        [0.5, 1.0],
    ))
    best = None
    for threshold in thresholds:
        pred = (scores >= threshold).astype(int)
        result = metrics(y, pred)
        candidate = (result[0], -threshold, threshold, *result[1:])
        if best is None or candidate[:2] < best[:2]:
            best = candidate
    return {
        "threshold": best[2], "expected_cost": best[0],
        "tn": best[3], "fp": best[4], "fn": best[5], "tp": best[6],
        "precision": best[7], "recall": best[8], "f1": best[9],
    }


def roc_auc(y, scores):
    pos = scores[y == 1]
    neg = scores[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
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


df = pd.read_parquet(DATA)
train_ids = set(pd.read_csv("data/splits/train_drives.csv")["serial_number"])
val_ids = set(pd.read_csv("data/splits/val_drives.csv")["serial_number"])
train = df[df["serial_number"].isin(train_ids)].copy()
val = df[df["serial_number"].isin(val_ids)].copy()

X_train_raw, y_train, medians = prepare(train)
X_val_raw = val[FEATURES].to_numpy(dtype=np.float64).copy()
missing = np.where(np.isnan(X_val_raw))
X_val_raw[missing] = np.take(medians, missing[1])
y_val = val["label"].to_numpy(dtype=np.int8)
X_train, y_train_small = balanced_sample(X_train_raw, y_train)

# Experiment 1: Gaussian Naive Bayes.
scaler_mean = X_train.mean(axis=0)
scaler_std = X_train.std(axis=0)
scaler_std[scaler_std == 0] = 1
X_nb_train = (X_train - scaler_mean) / scaler_std
X_nb_val = (X_val_raw - scaler_mean) / scaler_std
priors, means, vars_ = fit_gaussian_nb(X_nb_train, y_train_small)
bayes_scores = gaussian_nb_scores(X_nb_val, priors, means, vars_)
bayes_result = evaluate(y_val, bayes_scores)
bayes_result["experiment"] = "Gaussian Naive Bayes"
bayes_result["roc_auc"] = roc_auc(y_val, bayes_scores)

# Experiment 2: Gini-based decision tree from scratch.
tree_train = X_train.copy()
tree = ScratchDecisionTree(max_depth=5, min_samples_leaf=100).fit(tree_train, y_train_small)
tree_scores = tree.predict_positive_rate(X_val_raw)
tree_result = evaluate(y_val, tree_scores)
tree_result["experiment"] = "Gini decision tree from scratch"
tree_result["roc_auc"] = roc_auc(y_val, tree_scores)

# Experiment 3: Raw vs scaled logistic regression.
raw_mean = X_train_raw.mean(axis=0)
raw_std = X_train_raw.std(axis=0)
raw_std[raw_std == 0] = 1
raw_train, raw_y = balanced_sample(X_train_raw, y_train)
scaled_train = (raw_train - raw_mean) / raw_std
scaled_val = (X_val_raw - raw_mean) / raw_std
raw_w = fit_logistic(raw_train, raw_y)
scaled_w = fit_logistic(scaled_train, raw_y)
raw_scores = predict_logistic(X_val_raw, raw_w)
scaled_scores = predict_logistic(scaled_val, scaled_w)
raw_result = evaluate(y_val, raw_scores)
raw_result["experiment"] = "Raw logistic features"
raw_result["roc_auc"] = roc_auc(y_val, raw_scores)
scaled_result = evaluate(y_val, scaled_scores)
scaled_result["experiment"] = "Scaled logistic features"
scaled_result["roc_auc"] = roc_auc(y_val, scaled_scores)

results = pd.DataFrame([bayes_result, tree_result, raw_result, scaled_result])
print(results.to_string(index=False))
results.to_csv(OUT / "three_more_experiment_results.csv", index=False)
print("\nsaved:", OUT / "three_more_experiment_results.csv")
