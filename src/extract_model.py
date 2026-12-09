import zipfile
import pandas as pd

ZIP_PATH = "data/raw/data_Q2_2026.zip"
MODEL = "ST12000NM0008"
OUT = "data/processed/st12000nm0008_raw.parquet"

BASE = ["date", "serial_number", "model", "failure"]
SMART = ["smart_1_raw", "smart_4_raw", "smart_5_raw", "smart_7_raw",
         "smart_9_raw", "smart_12_raw", "smart_187_raw", "smart_188_raw",
         "smart_190_raw", "smart_192_raw", "smart_193_raw", "smart_194_raw",
         "smart_195_raw", "smart_197_raw", "smart_198_raw", "smart_199_raw",
         "smart_240_raw", "smart_241_raw", "smart_242_raw"]
WANTED = set(BASE + SMART)

parts = []
with zipfile.ZipFile(ZIP_PATH) as z:
    names = sorted(n for n in z.namelist() if n.endswith(".csv"))
    for i, name in enumerate(names, 1):
        with z.open(name) as f:
            day = pd.read_csv(f, usecols=lambda c: c in WANTED)
        parts.append(day[day["model"] == MODEL])
        if i % 10 == 0:
            print("done", i, "of", len(names))

df = pd.concat(parts, ignore_index=True)
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values(["serial_number", "date"]).reset_index(drop=True)
df.to_parquet(OUT, index=False)

print("shape:", df.shape)
print("drives:", df["serial_number"].nunique())
print("failures:", int(df["failure"].sum()))
print("date range:", df["date"].min().date(), "->", df["date"].max().date())
print("\nmissing fraction per column:")
print(df[SMART].isna().mean().round(4).to_string())
