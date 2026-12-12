import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from config import FEATURES, SEED


def undersample(y, ratio, rng):
    """Indices of ALL positives + ratio x (number of positives) random negatives."""
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    n_neg = min(len(neg), ratio * len(pos))
    neg_keep = rng.choice(neg, n_neg, replace=False)
    ids = np.concatenate([pos, neg_keep])
    rng.shuffle(ids)
    return ids


def prepare(X_train, X_other, log=True, scale=True):
    """Median imputation, optional log1p, optional standard scaling.
    Everything is FITTED ON TRAIN ONLY, then applied to the other part."""
    imputer = SimpleImputer(strategy="median").fit(X_train)
    X_train = imputer.transform(X_train)
    X_other = imputer.transform(X_other)
    if log:
        X_train = np.log1p(X_train)
        X_other = np.log1p(X_other)
    if scale:
        scaler = StandardScaler().fit(X_train)
        X_train = scaler.transform(X_train)
        X_other = scaler.transform(X_other)
    return X_train, X_other


def get_scores(model, X):
    """Score = probability of class 1 if the model has it, else the decision value."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def oof_scores(dev, make_model, features=FEATURES, ratio=20,
               log=True, scale=True, seed=SEED):
    """5-fold CV by drive (the 'fold' column). Returns y and out-of-fold scores."""
    X = dev[features].to_numpy(dtype=np.float64)
    y = dev["label"].to_numpy(dtype=np.int64)
    fold = dev["fold"].to_numpy()

    scores = np.full(len(dev), np.nan)
    rng = np.random.default_rng(seed)
    for k in sorted(np.unique(fold)):
        train_idx = np.flatnonzero(fold != k)       # the other 4 folds
        val_idx = np.flatnonzero(fold == k)         # the held-out fold
        keep = train_idx[undersample(y[train_idx], ratio, rng)]
        X_tr, X_va = prepare(X[keep], X[val_idx], log, scale)
        model = make_model()
        model.fit(X_tr, y[keep])
        scores[val_idx] = get_scores(model, X_va)
    assert not np.isnan(scores).any()
    return y, scores
