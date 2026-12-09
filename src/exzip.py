import zipfile
import pandas as pd

ZIP_PATH = "data/raw/data_Q2_2026.zip"

with zipfile.ZipFile(ZIP_PATH) as z:
    csvs = sorted(n for n in z.namelist() if n.endswith(".csv"))
    print("number of daily files:", len(csvs))
    print("first / last:", csvs[0], csvs[-1])

    with z.open(csvs[0]) as f:
        day = pd.read_csv(f)

print("shape:", day.shape)
# print(day.columns[:12].tolist())
print("failures that day:", int(day["failure"].sum()))
print(day[["date", "serial_number", "model", "capacity_bytes", "failure"]].head(20))