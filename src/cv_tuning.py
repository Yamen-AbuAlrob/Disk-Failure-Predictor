import numpy as np
from sklearn.metrics import roc_auc_score

from config import FEATURES, SEED
from cv_oof import get_scores, prepare, undersample


def run_cv(dev, make_model, features=FEATURES, ratio=20,
           log=True, scale=True, seed=SEED):
    """Grouped 5-fold CV. Returns y, out-of-fold scores, and per-fold
    train / validation ROC-AUC (to see over/underfitting).
    make_model(seed) must return a fresh, untrained model."""
    X = dev[features].to_numpy(dtype=np.float64)
    y = dev["label"].to_numpy(dtype=np.int64)
    fold = dev["fold"].to_numpy()

    scores = np.full(len(dev), np.nan)
    train_aucs, val_aucs = [], []
    rng = np.random.default_rng(seed)
    for k in sorted(np.unique(fold)):
        train_idx = np.flatnonzero(fold != k)
        val_idx = np.flatnonzero(fold == k)
        keep = train_idx[undersample(y[train_idx], ratio, rng)]
        X_tr, X_va = prepare(X[keep], X[val_idx], log, scale)
        model = make_model(seed)
        model.fit(X_tr, y[keep])
        train_aucs.append(roc_auc_score(y[keep], get_scores(model, X_tr)))
        s_va = get_scores(model, X_va)
        val_aucs.append(roc_auc_score(y[val_idx], s_va))
        scores[val_idx] = s_va
    assert not np.isnan(scores).any()
    return y, scores, train_aucs, val_aucs
