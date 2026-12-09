import zipfile
import pandas as pd

ZIP_PATH = "data/raw/data_Q2_2026.zip"
COLS = ["model", "failure"]

rows = []
with zipfile.ZipFile(ZIP_PATH) as z:
    names = sorted(n for n in z.namelist() if n.endswith(".csv"))
    for i, name in enumerate(names, 1):
        with z.open(name) as f:
            day = pd.read_csv(f, usecols=COLS)
        g = day.groupby("model").agg(
            drive_days=("failure", "size"),
            failures=("failure", "sum"),
        ).reset_index()
        rows.append(g)
        if i % 10 == 0:
            print("done", i, "of", len(names))

allg = pd.concat(rows, ignore_index=True)
summary = allg.groupby("model").agg(
    drive_days=("drive_days", "sum"),
    failures=("failures", "sum"),
    max_drives_per_day=("drive_days", "max"),
).sort_values("failures", ascending=False)

pd.set_option("display.width", 200)
print(summary.head(15))
print("models:", len(summary))
print("total failures in file:", int(summary["failures"].sum()))
summary.to_csv("data/processed/model_failure_counts.csv")
