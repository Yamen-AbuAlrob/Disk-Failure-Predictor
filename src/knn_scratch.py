import numpy as np


class KNNScratch:
    """K-Nearest-Neighbors classifier using NumPy only.

    Distance: Euclidean (we compare squared distances, same ordering).
    Score: fraction of positive labels among the k nearest training rows.
    Tie rule: if two training rows have the same distance, the one that
    appears first in the training data is the nearer one (stable sort).
    """

    def __init__(self, k=5, chunk=100):
        self.k = k
        self.chunk = chunk      # how many query rows we process at once (memory)

    def fit(self, X, y):
        self.X = np.asarray(X, dtype=np.float64)
        self.y = np.asarray(y, dtype=np.int64)
        return self

    def predict_scores(self, Xq):
        Xq = np.asarray(Xq, dtype=np.float64)
        out = np.empty(len(Xq))
        for start in range(0, len(Xq), self.chunk):
            q = Xq[start:start + self.chunk]
            diff = q[:, None, :] - self.X[None, :, :]        # (queries, train, features)
            d2 = (diff ** 2).sum(axis=2)                     # squared distances
            nn = np.argsort(d2, axis=1, kind="stable")[:, :self.k]   # k nearest
            out[start:start + len(q)] = self.y[nn].mean(axis=1)      # share of positives
        return out

    def predict_proba(self, Xq):
        s = self.predict_scores(Xq)
        return np.column_stack([1 - s, s])

    def predict(self, Xq, threshold=0.5):
        return (self.predict_scores(Xq) >= threshold).astype(np.int64)
