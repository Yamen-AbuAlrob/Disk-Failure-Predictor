import pandas as pd
from config import FEATURES, SEED

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 50)
pd.options.display.float_format = "{:,.4g}".format

dev = pd.read_parquet("data/processed/dev.parquet")
print("dev shape:", dev.shape)

# 1) summary per feature
rows = []
for c in FEATURES:
    s = dev[c]
    rows.append({
        "feature": c,
        "min": s.min(), "median": s.median(),
        "p99": s.quantile(0.99), "max": s.max(),
        "zeros_pct": 100 * (s == 0).mean(),
        "negatives": int((s < 0).sum()),
        "unique": s.nunique(),
    })
print("\n=== 1) Summary ===")
print(pd.DataFrame(rows).set_index("feature").to_string())

# 2) median for healthy rows vs rows within 30 days of failure
print("\n=== 2) Median by label (0 = healthy, 1 = fails within 30 days) ===")
print(dev.groupby("label")[FEATURES].median().T.to_string())

# 3) highly correlated pairs (Spearman, on a sample for speed)
sample = dev[FEATURES].sample(100_000, random_state=SEED)
corr = sample.corr(method="spearman")
print("\n=== 3) Feature pairs with |Spearman| > 0.9 ===")
found = False
for i, a in enumerate(FEATURES):
    for b in FEATURES[i + 1:]:
        if abs(corr.loc[a, b]) > 0.9:
            print(f"{a:15s} {b:15s} {corr.loc[a, b]:.3f}")
            found = True
if not found:
    print("none")
