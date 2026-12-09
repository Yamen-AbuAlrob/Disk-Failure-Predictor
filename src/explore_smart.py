import zipfile
import pandas as pd

ZIP_PATH = "data/raw/data_Q2_2026.zip"
DAY = "data_Q2_2026/2026-05-15.csv"
CANDIDATES = ["HGST HUH721212ALN604", "TOSHIBA MG07ACA14TA", "ST12000NM0008"]

with zipfile.ZipFile(ZIP_PATH) as z:
    with z.open(DAY) as f:
        day = pd.read_csv(f)

smart = [c for c in day.columns if c.startswith("smart_")]

for m in CANDIDATES:
    d = day[day["model"] == m]
    frac = d[smart].notna().mean()
    raw = [c for c in frac[frac >= 0.9].index if c.endswith("_raw")]
    raw = sorted(raw, key=lambda c: int(c.split("_")[1]))
    informative = [c for c in raw if d[c].nunique() > 1]
    print("\n==", m, "| drives that day:", len(d))
    print("raw SMART columns >= 90% filled:", len(raw))
    print(raw)
    print("of them, columns that vary between drives:", len(informative))
    print(informative)
