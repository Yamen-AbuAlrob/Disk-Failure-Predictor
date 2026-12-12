from pathlib import Path

import numpy as np
import pandas as pd

from config import FEATURES, SEED

OUT = Path("artifacts")
OUT.mkdir(exist_ok=True)


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


dev = pd.read_parquet("data/processed/dev.parquet")
train_ids = set(pd.read_csv("data/splits/train_drives.csv")["serial_number"])
train = dev[dev["serial_number"].isin(train_ids)].copy()

X = train[FEATURES].to_numpy(dtype=np.float64).copy()
medians = np.nanmedian(X, axis=0)
missing = np.where(np.isnan(X))
X[missing] = np.take(medians, missing[1])
y = train["label"].to_numpy(dtype=np.int8)

mean = X.mean(axis=0)
std = X.std(axis=0)
std[std == 0] = 1
X_scaled = (X - mean) / std

rng = np.random.default_rng(SEED)
pos = np.flatnonzero(y == 1)
neg = np.flatnonzero(y == 0)
pos_n = min(len(pos), 30000)
neg_n = min(len(neg), pos_n * 20)
ids = np.concatenate([
    rng.choice(pos, pos_n, replace=False),
    rng.choice(neg, neg_n, replace=False),
])
rng.shuffle(ids)
X_fit = X_scaled[ids]
y_fit = y[ids]

Xb = np.column_stack([np.ones(len(X_fit)), X_fit])
w = np.zeros(Xb.shape[1])
weights = np.where(y_fit == 1, 10.0, 1.0)
for _ in range(80):
    p = sigmoid(Xb @ w)
    grad = Xb.T @ (weights * (p - y_fit)) / weights.sum()
    w -= 0.05 * grad

np.savez(
    OUT / "disk_failure_model.npz",
    weights=w,
    medians=medians,
    mean=mean,
    std=std,
    threshold=np.array(0.727021),
    features=np.array(FEATURES),
)
print("saved:", OUT / "disk_failure_model.npz")
