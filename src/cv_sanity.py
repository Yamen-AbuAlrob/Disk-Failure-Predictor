import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from config import SEED
from cv_oof import oof_scores
from cv_utils import best_threshold

dev = pd.read_parquet("data/processed/dev.parquet")

y, scores = oof_scores(dev, lambda: LogisticRegression(max_iter=1000, random_state=SEED))

r = best_threshold(y, scores, c_fn=10, c_fp=1)
print("ROC-AUC (OOF):", round(roc_auc_score(y, scores), 4))
print("best threshold result:", r)
print("cost of 'never alert':", 10 * int(y.sum()))
print("alerts:", r["tp"] + r["fp"], "of", len(y), "rows")
