from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from config import FEATURES, SEED
from cv_oof import get_scores, undersample
from cv_utils import best_threshold

C_FN, C_FP = 10, 1
SEEDS = [SEED, SEED + 1, SEED + 2]
OUT = Path("report/outputs")

dev = pd.read_parquet("data/processed/dev.parquet")
X = dev[FEATURES].to_numpy(dtype=np.float64)
y = dev["label"].to_numpy(dtype=np.int64)
fold = dev["fold"].to_numpy()
date = pd.to_datetime(dev["date"]).to_numpy()
n_pos = int(y.sum())

models = {
    "logistic_C0.001": lambda s: LogisticRegression(C=0.001, max_iter=2000, random_state=s),
    "tree_depth4": lambda s: DecisionTreeClassifier(max_depth=4, random_state=s),
}

SCENARIOS = {
    "clean": ("none", 0.0),
    "missing_5pct": ("missing", 0.05),
    "missing_20pct": ("missing", 0.20),
    "missing_40pct": ("missing", 0.40),
    "noise_0.1sd": ("noise", 0.1),
    "noise_0.5sd": ("noise", 0.5),
    "noise_1.0sd": ("noise", 1.0),
}


def fit_prep(X_tr):
    imp = SimpleImputer(strategy="median").fit(X_tr)
    Z = np.log1p(imp.transform(X_tr))
    sc = StandardScaler().fit(Z)
    return imp, sc, sc.transform(Z)


def apply_prep(imp, sc, Xr):
    return sc.transform(np.log1p(imp.transform(Xr)))


def add_missing(Xr, frac, rng):
    Xr = Xr.copy()
    Xr[rng.random(Xr.shape) < frac] = np.nan
    return Xr


def evaluate(yy, s, thr):
    pred = s >= thr
    tp = int((pred & (yy == 1)).sum())
    fp = int((pred & (yy == 0)).sum())
    pos = int(yy.sum())
    fn = pos - tp
    cost = C_FP * fp + C_FN * fn
    never = C_FN * pos
    return {"roc_auc": roc_auc_score(yy, s), "cost": cost,
            "never_alert_cost": never, "saving_pct": 100 * (never - cost) / never,
            "alerts": tp + fp, "recall": tp / pos,
            "precision": tp / (tp + fp) if tp + fp else 0.0}

rows = []
for mname, make in models.items():
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        scores = {name: np.full(len(dev), np.nan) for name in SCENARIOS}
        for k in sorted(np.unique(fold)):
            tr = np.flatnonzero(fold != k)
            va = np.flatnonzero(fold == k)
            keep = tr[undersample(y[tr], 20, rng)]
            imp, sc, Z_tr = fit_prep(X[keep])
            model = make(seed).fit(Z_tr, y[keep])
            for name, (kind, p) in SCENARIOS.items():
                Xv = X[va]
                if kind == "missing":
                    Xv = add_missing(Xv, p, rng)
                Zv = apply_prep(imp, sc, Xv)
                if kind == "noise":
                    Zv = Zv + rng.normal(0.0, p, Zv.shape)
                scores[name][va] = get_scores(model, Zv)
        thr = best_threshold(y, scores["clean"], C_FN, C_FP)["threshold"]
        for name in SCENARIOS:
            rows.append({"model": mname, "scenario": name, "seed": seed,
                         **evaluate(y, scores[name], thr)})
        print("done", mname, seed, flush=True)

raw = pd.DataFrame(rows)
raw.to_csv(OUT / "exp5_robustness_raw.csv", index=False)
cols = ["roc_auc", "cost", "never_alert_cost", "saving_pct", "alerts", "recall", "precision"]
agg = raw.groupby(["model", "scenario"], sort=False)[cols].mean().reset_index()
agg.to_csv(OUT / "exp5_robustness_summary.csv", index=False)
print(agg.round(3).to_string(index=False))

early = date < np.datetime64("2026-05-01")
rows_t = []
for mname, make in models.items():
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        s_all = np.full(len(dev), np.nan)
        for k in sorted(np.unique(fold)):
            tr = np.flatnonzero((fold != k) & early)
            va = np.flatnonzero(fold == k)
            keep = tr[undersample(y[tr], 20, rng)]
            imp, sc, Z_tr = fit_prep(X[keep])
            model = make(seed).fit(Z_tr, y[keep])
            s_all[va] = get_scores(model, apply_prep(imp, sc, X[va]))
        thr = best_threshold(y[early], s_all[early], C_FN, C_FP)["threshold"]
        for name, mask in [("in_time_april", early), ("shifted_may", ~early)]:
            rows_t.append({"model": mname, "scenario": name, "seed": seed,
                           "positives": int(y[mask].sum()),
                           **evaluate(y[mask], s_all[mask], thr)})
        print("done shift", mname, seed, flush=True)

raw_t = pd.DataFrame(rows_t)
raw_t.to_csv(OUT / "exp5_shift_raw.csv", index=False)
agg_t = raw_t.groupby(["model", "scenario"], sort=False)[["positives"] + cols].mean().reset_index()
agg_t.to_csv(OUT / "exp5_shift_summary.csv", index=False)
print(agg_t.round(3).to_string(index=False))
