import numpy as np


def cost_curve(y, scores, c_fn=10.0, c_fp=1.0):
    """Cost of the decision 'alert if score >= threshold' for EVERY possible threshold."""
    y = np.asarray(y).astype(np.int64)
    scores = np.asarray(scores, dtype=np.float64)

    order = np.argsort(-scores, kind="stable")   # highest score first
    s = scores[order]
    ys = y[order]

    tp = np.cumsum(ys)                           # true positives among the top-k alerts
    k = np.arange(1, len(y) + 1)                 # k = number of alerts
    fp = k - tp                                  # the other alerts are false alarms

    # Rows with equal scores must be alerted together, so keep only the
    # last row of each group of equal scores.
    last = np.r_[s[1:] != s[:-1], True]
    thr = s[last]
    tp = tp[last]
    fp = fp[last]

    total_pos = ys.sum()
    fn = total_pos - tp                          # positives we did not alert on

    # Add the option "never alert" (threshold = infinity).
    thr = np.r_[np.inf, thr]
    tp = np.r_[0, tp]
    fp = np.r_[0, fp]
    fn = np.r_[total_pos, fn]

    cost = c_fp * fp + c_fn * fn
    return thr, cost, tp, fp, fn


def best_threshold(y, scores, c_fn=10.0, c_fp=1.0):
    """Threshold with the lowest cost. On ties, the higher threshold (fewer alerts) wins."""
    thr, cost, tp, fp, fn = cost_curve(y, scores, c_fn, c_fp)
    i = int(np.argmin(cost))
    tn = len(y) - tp[i] - fp[i] - fn[i]
    return {"threshold": float(thr[i]), "cost": float(cost[i]),
            "tn": int(tn), "fp": int(fp[i]), "fn": int(fn[i]), "tp": int(tp[i])}
