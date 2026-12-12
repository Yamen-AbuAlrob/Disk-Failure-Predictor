from pathlib import Path

import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

from config import SEED
from sweep_utils import plot_sweep, sweep

OUT = Path("report/outputs")
FIG = Path("report/figures")
KS = [1, 3, 5, 9, 15, 31, 61, 121, 251]
SEEDS = [SEED, SEED + 1, SEED + 2]

dev = pd.read_parquet("data/processed/dev.parquet")
make = lambda k, seed: KNeighborsClassifier(n_neighbors=k, algorithm="brute", n_jobs=-1)

raw, agg = sweep(dev, make, KS, SEEDS)
raw.to_csv(OUT / "exp3_knn_raw.csv", index=False)
agg.to_csv(OUT / "exp3_knn_summary.csv", index=False)
print(agg.round(4).to_string(index=False))
never = 10 * int(dev["label"].sum())
print("never-alert cost:", never)
plot_sweep(agg, "K (number of neighbors)", "KNN", never, FIG / "exp3_knn_k.png")
print("saved figure")
