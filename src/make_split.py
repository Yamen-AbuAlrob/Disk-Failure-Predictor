from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from config import SEED

IN = "data/processed/st12000nm0008_labeled.parquet"
OUT_DIR = Path("data/splits")
OUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(IN, columns=["serial_number", "label"])
drives = (df.groupby("serial_number")["label"].max()
            .rename("ever_fail").reset_index())

trainval, test = train_test_split(
    drives, test_size=0.20, stratify=drives["ever_fail"], random_state=SEED)
train, val = train_test_split(
    trainval, test_size=0.25, stratify=trainval["ever_fail"], random_state=SEED)

sets = {"train": train, "val": val, "test": test}
ids = {k: set(v["serial_number"]) for k, v in sets.items()}
assert not (ids["train"] & ids["val"])
assert not (ids["train"] & ids["test"])
assert not (ids["val"] & ids["test"])
print("no drive appears in two sets: OK\n")

for name, d in sets.items():
    d[["serial_number"]].to_csv(OUT_DIR / f"{name}_drives.csv", index=False)
    sub = df[df["serial_number"].isin(ids[name])]
    print(f"{name:5s} drives={len(d):6d}  failing_drives={int(d['ever_fail'].sum()):4d}"
          f"  rows={len(sub):8d}  positive_rows={int(sub['label'].sum()):5d}"
          f"  rate={100 * sub['label'].mean():.3f}%")
print("\nsaved drive lists in", OUT_DIR)
