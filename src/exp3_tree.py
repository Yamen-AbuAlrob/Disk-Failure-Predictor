from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier

from config import SEED
from cv_tuning import run_cv
from cv_utils import best_threshold

C_FN, C_FP = 10, 1
DEPTHS = [1, 2, 3, 4, 5, 6, 8, 10, 15, None]
SEEDS = [SEED, SEED + 1, SEED + 2]
OUT = Path("report/outputs")
FIG = Path("report/figures")

dev = pd.read_parquet("data/processed/dev.parquet")

rows = []
for depth in DEPTHS:
    for seed in SEEDS:
        make = lambda s, d=depth: DecisionTreeClassifier(max_depth=d, random_state=s)
        y, sc, tr_auc, va_auc = run_cv(dev, make, seed=seed)
        r = best_threshold(y, sc, C_FN, C_FP)
        rows.append({
            "depth": str(depth), "seed": seed,
            "train_auc": np.mean(tr_auc), "val_auc": np.mean(va_auc),
            "pooled_auc": roc_auc_score(y, sc), "pr_auc": average_precision_score(y, sc),
            "cost": r["cost"], "alerts": r["tp"] + r["fp"],
        })
    print("done depth", depth, flush=True)

raw = pd.DataFrame(rows)
raw.to_csv(OUT / "exp3_tree_raw.csv", index=False)

cols = ["train_auc", "val_auc", "pr_auc", "cost", "alerts"]
agg = raw.groupby("depth", sort=False)[cols].agg(["mean", "std"])
agg.columns = [f"{a}_{b}" for a, b in agg.columns]
agg = agg.reset_index()
agg.to_csv(OUT / "exp3_tree_summary.csv", index=False)
print(agg.round(4).to_string(index=False))
print("never-alert cost:", C_FN * int(dev["label"].sum()))

x = np.arange(len(agg))
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].errorbar(x, agg["train_auc_mean"], agg["train_auc_std"], label="train", marker="o")
ax[0].errorbar(x, agg["val_auc_mean"], agg["val_auc_std"], label="validation (held-out drives)", marker="o")
ax[0].set_xticks(x, agg["depth"]); ax[0].set_xlabel("max_depth"); ax[0].set_ylabel("ROC-AUC")
ax[0].set_title("Decision tree: train vs validation"); ax[0].legend()
ax[1].errorbar(x, agg["cost_mean"], agg["cost_std"], marker="o", color="tab:red")
ax[1].axhline(C_FN * int(dev["label"].sum()), ls="--", color="gray", label="never alert")
ax[1].set_xticks(x, agg["depth"]); ax[1].set_xlabel("max_depth"); ax[1].set_ylabel("cost (FN = 10 x FP)")
ax[1].set_title("Out-of-fold cost"); ax[1].legend()
fig.tight_layout()
fig.savefig(FIG / "exp3_tree_depth.png", dpi=150)
print("saved figure")
