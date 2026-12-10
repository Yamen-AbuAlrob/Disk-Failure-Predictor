import pandas as pd

dev = pd.read_parquet("data/processed/dev.parquet")

print("=== 1) Equal values in both columns (% of rows) ===")
for a, b in [("smart_1_raw", "smart_195_raw"), ("smart_190_raw", "smart_194_raw"),
             ("smart_197_raw", "smart_198_raw"), ("smart_4_raw", "smart_12_raw"),
             ("smart_9_raw", "smart_240_raw")]:
    print(f"{a:15s} {b:15s} {100 * (dev[a] == dev[b]).mean():6.2f}%")

print("\n=== 2) % of rows with value > 0, by label ===")
sparse = ["smart_5_raw", "smart_187_raw", "smart_188_raw", "smart_192_raw",
          "smart_197_raw", "smart_198_raw", "smart_199_raw"]
print((dev[sparse].gt(0).groupby(dev["label"]).mean().T * 100).round(2).to_string())
