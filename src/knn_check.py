import time

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

from config import FEATURES, SEED
from cv_oof import prepare, undersample
from knn_scratch import KNNScratch

K = 5   # odd, so a majority vote never ties

dev = pd.read_parquet("data/processed/dev.parquet")
X = dev[FEATURES].to_numpy(dtype=np.float64)
y = dev["label"].to_numpy(dtype=np.int64)
fold = dev["fold"].to_numpy()
rng = np.random.default_rng(SEED)

# training sample: folds 1-4, undersampled 20:1, then 5000 rows (small, KNN is slow)
tr = np.flatnonzero(fold != 0)
tr = tr[undersample(y[tr], 20, rng)]
tr = rng.choice(tr, 5000, replace=False)

# query sample: 200 positives + 800 negatives from fold 0
va = np.flatnonzero(fold == 0)
va = np.concatenate([rng.choice(va[y[va] == 1], 200, replace=False),
                     rng.choice(va[y[va] == 0], 800, replace=False)])

X_tr, X_va = prepare(X[tr], X[va])      # impute -> log1p -> scale (fit on train only)

t = time.time()
ours = KNNScratch(k=K).fit(X_tr, y[tr])
s_ours = ours.predict_scores(X_va)
p_ours = ours.predict(X_va)
print("scratch time: %.1fs" % (time.time() - t))

sk = KNeighborsClassifier(n_neighbors=K, algorithm="brute").fit(X_tr, y[tr])
s_sk = sk.predict_proba(X_va)[:, 1]
p_sk = sk.predict(X_va)

print("train rows:", len(tr), "| train positives:", int(y[tr].sum()), "| queries:", len(va))
print("max |score difference|:", float(np.abs(s_ours - s_sk).max()))
print("prediction mismatches:", int((p_ours != p_sk).sum()), "of", len(va))
print("score mismatches:", int((~np.isclose(s_ours, s_sk)).sum()))
print("IDENTICAL" if (p_ours == p_sk).all() and np.allclose(s_ours, s_sk) else "DIFFERENT")
