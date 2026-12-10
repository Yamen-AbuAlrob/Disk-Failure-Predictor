from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from config import SEED

IN = "data/processed/st12000nm0008_labeled.parquet"
SPLITS = Path("data/splits")
OUT = Path("data/processed")
N_FOLDS = 5

df = pd.read_parquet(IN)
ids = {n: set(pd.read_csv(SPLITS / f"{n}_drives.csv")["serial_number"])
       for n in ["train", "val", "test"]}
dev_ids = ids["train"] | ids["val"]
assert not (dev_ids & ids["test"])

dev = df[df["serial_number"].isin(dev_ids)].reset_index(drop=True)
test = df[df["serial_number"].isin(ids["test"])].reset_index(drop=True)

# one row per drive, then stratified folds on "ever failed"
drives = (dev.groupby("serial_number")["label"].max()
             .rename("ever_fail").reset_index())
drives["fold"] = -1
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
for k, (_, val_idx) in enumerate(skf.split(drives, drives["ever_fail"])):
    drives.loc[val_idx, "fold"] = k
assert (drives["fold"] >= 0).all()

drives[["serial_number", "fold"]].to_csv(SPLITS / "dev_folds.csv", index=False)
dev = dev.merge(drives[["serial_number", "fold"]], on="serial_number")

dev.to_parquet(OUT / "dev.parquet", index=False)
test.to_parquet(OUT / "test.parquet", index=False)

print(f"dev : rows={len(dev):8d} drives={dev['serial_number'].nunique():6d} "
      f"failing={int(drives['ever_fail'].sum()):4d} positives={int(dev['label'].sum())}")
print(f"test: rows={len(test):8d} drives={test['serial_number'].nunique():6d} "
      f"positives={int(test['label'].sum())}")
print()
for k in range(N_FOLDS):
    f = dev[dev["fold"] == k]
    fd = drives[drives["fold"] == k]
    print(f"fold {k}: drives={len(fd):5d} failing={int(fd['ever_fail'].sum()):3d} "
          f"rows={len(f):7d} positives={int(f['label'].sum()):4d} "
          f"rate={100 * f['label'].mean():.3f}%")
