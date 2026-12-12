from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression

from config import SEED
from sweep_utils import plot_sweep, sweep

OUT = Path("report/outputs")
FIG = Path("report/figures")
CS = [0.000001, 0.00001, 0.00003, 0.0001, 0.0003, 0.001]
SEEDS = [SEED, SEED + 1, SEED + 2]

dev = pd.read_parquet("data/processed/dev.parquet")
make = lambda c, seed: LogisticRegression(C=c, max_iter=2000, random_state=seed)

raw, agg = sweep(dev, make, CS, SEEDS)
raw.to_csv(OUT / "exp3_logreg_ext_raw.csv", index=False)
agg.to_csv(OUT / "exp3_logreg_ext_summary.csv", index=False)
print(agg.round(4).to_string(index=False))
never = 10 * int(dev["label"].sum())
print("never-alert cost:", never)
plot_sweep(agg, "C (inverse regularization strength)", "Logistic (extended)", never, FIG / "exp3_logreg_c_ext.png")
print("saved figure")
