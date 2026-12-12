import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from cv_tuning import run_cv
from cv_utils import best_threshold


def sweep(dev, make, values, seeds, c_fn=10, c_fp=1):
    """For every hyperparameter value and seed: run grouped CV.
    make(value, seed) must return a fresh model."""
    rows = []
    for v in values:
        for seed in seeds:
            y, sc, tr_auc, va_auc = run_cv(dev, lambda s, v=v: make(v, s), seed=seed)
            r = best_threshold(y, sc, c_fn, c_fp)
            rows.append({
                "value": str(v), "seed": seed,
                "train_auc": np.mean(tr_auc), "val_auc": np.mean(va_auc),
                "pr_auc": average_precision_score(y, sc),
                "cost": r["cost"], "alerts": r["tp"] + r["fp"],
            })
        print("done", v, flush=True)
    raw = pd.DataFrame(rows)
    cols = ["train_auc", "val_auc", "pr_auc", "cost", "alerts"]
    agg = raw.groupby("value", sort=False)[cols].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    return raw, agg.reset_index()


def plot_sweep(agg, xlabel, title, never_cost, path):
    x = np.arange(len(agg))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].errorbar(x, agg["train_auc_mean"], agg["train_auc_std"], label="train", marker="o")
    ax[0].errorbar(x, agg["val_auc_mean"], agg["val_auc_std"], label="validation (held-out drives)", marker="o")
    ax[0].set_xticks(x, agg["value"]); ax[0].set_xlabel(xlabel); ax[0].set_ylabel("ROC-AUC")
    ax[0].set_title(title + ": train vs validation"); ax[0].legend()
    ax[1].errorbar(x, agg["cost_mean"], agg["cost_std"], marker="o", color="tab:red")
    ax[1].axhline(never_cost, ls="--", color="gray", label="never alert")
    ax[1].set_xticks(x, agg["value"]); ax[1].set_xlabel(xlabel); ax[1].set_ylabel("cost (FN = 10 x FP)")
    ax[1].set_title("Out-of-fold cost"); ax[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
