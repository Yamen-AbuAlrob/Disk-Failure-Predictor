from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression

from config import SEED
from sweep_utils import plot_sweep, sweep

OUT = Path("report/outputs")
FIG = Path("report/figures")
CS = [0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000]
SEEDS = [SEED, SEED + 1, SEED + 2]

dev = pd.read_parquet("data/processed/dev.parquet")
make = lambda c, seed: LogisticRegression(C=c, max_iter=2000, random_state=seed)

raw, agg = sweep(dev, make, CS, SEEDS)
raw.to_csv(OUT / "exp3_logreg_raw.csv", index=False)
agg.to_csv(OUT / "exp3_logreg_summary.csv", index=False)
print(agg.round(4).to_string(index=False))
never = 10 * int(dev["label"].sum())
print("never-alert cost:", never)
plot_sweep(agg, "C (inverse regularization strength)", "Logistic", never, FIG / "exp3_logreg_c.png")
print("saved figure")
