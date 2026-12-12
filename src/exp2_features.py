from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from config import FEATURES, SEED
from cv_oof import get_scores, undersample
from cv_utils import best_threshold

C_FN, C_FP = 10, 1
K_FEAT = 8
SEEDS = [SEED, SEED + 1, SEED + 2]
OUT = Path("report/outputs")

dev = pd.read_parquet("data/processed/dev.parquet")
X = dev[FEATURES].to_numpy(dtype=np.float64)
y = dev["label"].to_numpy(dtype=np.int64)
fold = dev["fold"].to_numpy()


def transform(mode, X_tr, y_tr, X_va):
    imp = SimpleImputer(strategy="median").fit(X_tr)
    X_tr, X_va = np.log1p(imp.transform(X_tr)), np.log1p(imp.transform(X_va))
    sc = StandardScaler().fit(X_tr)
    X_tr, X_va = sc.transform(X_tr), sc.transform(X_va)
    chosen = None
    if mode == "top8":
        sel = SelectKBest(f_classif, k=K_FEAT).fit(X_tr, y_tr)
        X_tr, X_va = sel.transform(X_tr), sel.transform(X_va)
        chosen = [FEATURES[i] for i in sel.get_support(indices=True)]
    elif mode == "pca8":
        pca = PCA(n_components=K_FEAT, random_state=SEED).fit(X_tr)
        X_tr, X_va = pca.transform(X_tr), pca.transform(X_va)
    return X_tr, X_va, chosen


models = {
    "logistic_C0.001": lambda s: LogisticRegression(C=0.001, max_iter=2000, random_state=s),
    "tree_depth4": lambda s: DecisionTreeClassifier(max_depth=4, random_state=s),
}

rows, picked = [], {}
for mname, make in models.items():
    for mode in ["all16", "top8", "pca8"]:
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            scores = np.full(len(dev), np.nan)
            for k in sorted(np.unique(fold)):
                tr = np.flatnonzero(fold != k)
                va = np.flatnonzero(fold == k)
                keep = tr[undersample(y[tr], 20, rng)]
                X_tr, X_va, chosen = transform(mode, X[keep], y[keep], X[va])
                if chosen is not None:
                    picked.setdefault((mname, seed, k), chosen)
                model = make(seed).fit(X_tr, y[keep])
                scores[va] = get_scores(model, X_va)
            r = best_threshold(y, scores, C_FN, C_FP)
            rows.append({"model": mname, "features": mode, "seed": seed,
                         "roc_auc": roc_auc_score(y, scores),
                         "pr_auc": average_precision_score(y, scores),
                         "cost": r["cost"], "alerts": r["tp"] + r["fp"]})
        print("done", mname, mode, flush=True)

raw = pd.DataFrame(rows)
raw.to_csv(OUT / "exp2_features_raw.csv", index=False)
agg = raw.groupby(["model", "features"], sort=False)[["roc_auc", "pr_auc", "cost", "alerts"]].agg(["mean", "std"])
agg.columns = [f"{a}_{b}" for a, b in agg.columns]
agg = agg.reset_index()
agg.to_csv(OUT / "exp2_features_summary.csv", index=False)
print(agg.round(4).to_string(index=False))
print("never-alert cost:", C_FN * int(y.sum()))

print("\nselected features per fold (logistic, seed 42):")
for k in range(5):
    print(" fold", k, picked[("logistic_C0.001", SEED, k)])
