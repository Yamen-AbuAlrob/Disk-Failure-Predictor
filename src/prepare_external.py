import sys
import zipfile

import pandas as pd

from config import FEATURES

ZIP_PATH = "data/raw/data_Q2_2026.zip"
MODEL = sys.argv[1]
HORIZON = 30
OUT = f"data/processed/ext_{MODEL}.parquet"
WANTED = set(["date", "serial_number", "model", "failure"] + FEATURES)

parts = []
with zipfile.ZipFile(ZIP_PATH) as z:
    names = sorted(n for n in z.namelist() if n.endswith(".csv"))
    for i, name in enumerate(names, 1):
        with z.open(name) as f:
            day = pd.read_csv(f, usecols=lambda c: c in WANTED)
        parts.append(day[day["model"] == MODEL])
        if i % 10 == 0:
            print("done", i, "of", len(names), flush=True)

df = pd.concat(parts, ignore_index=True)
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values(["serial_number", "date"]).reset_index(drop=True)
absent = [c for c in FEATURES if c not in df.columns]
if absent:
    print("missing feature columns:", absent)
    raise SystemExit(1)

fail_rows = df[df["failure"] == 1]
fail_date = fail_rows.groupby("serial_number")["date"].min()
df["days_to_failure"] = (df["serial_number"].map(fail_date) - df["date"]).dt.days
df["label"] = ((df["days_to_failure"] >= 0) & (df["days_to_failure"] <= HORIZON)).astype("int8")
cutoff = df["date"].max() - pd.Timedelta(days=HORIZON)
ext = df[df["date"] <= cutoff].drop(columns=["failure"]).reset_index(drop=True)
ext.to_parquet(OUT, index=False)

known = set(pd.read_parquet("data/processed/dev.parquet", columns=["serial_number"])["serial_number"])
known |= set(pd.read_parquet("data/processed/test.parquet", columns=["serial_number"])["serial_number"])
print("\nrows:", len(ext), "| drives:", ext["serial_number"].nunique(),
      "| failing drives:", fail_date.shape[0])
n_pos = int(ext["label"].sum())
print("positive rows:", n_pos, "| rate: %.3f%%" % (100 * n_pos / len(ext)),
      "| drives with a positive row:", ext.loc[ext["label"] == 1, "serial_number"].nunique())
print("drives shared with dev/test:", len(known & set(ext["serial_number"])))
print("\nmissing fraction per feature:")
print(ext[FEATURES].isna().mean().round(4).to_string())
print("saved:", OUT)
