import pandas as pd

IN = "data/processed/st12000nm0008_raw.parquet"
OUT = "data/processed/st12000nm0008_labeled.parquet"
HORIZON = 30  # days

df = pd.read_parquet(IN)

# ---- sanity checks ----
print("duplicate (drive, date) rows:", int(df.duplicated(["serial_number", "date"]).sum()))
fail_rows = df[df["failure"] == 1]
print("failure rows:", len(fail_rows), "| failed drives:", fail_rows["serial_number"].nunique())

fail_date = fail_rows.groupby("serial_number")["date"].min()
last_date = df.groupby("serial_number")["date"].max()
share = (last_date.loc[fail_date.index] == fail_date).mean()
print("failed drives whose last row is the failure day:", round(float(share), 3))

# ---- label ----
df["fail_date"] = df["serial_number"].map(fail_date)
df["days_to_failure"] = (df["fail_date"] - df["date"]).dt.days
df["label"] = ((df["days_to_failure"] >= 0) &
               (df["days_to_failure"] <= HORIZON)).astype("int8")

# ---- observation window: same dates for all drives ----
end = df["date"].max()
cutoff = end - pd.Timedelta(days=HORIZON)
print("data ends:", end.date(), "| observation window ends:", cutoff.date())

labeled = df[df["date"] <= cutoff].drop(columns=["failure", "fail_date"]).reset_index(drop=True)

# ---- summary ----
n_pos = int(labeled["label"].sum())
print("\nrows before window:", len(df), "| rows after window:", len(labeled))
print("drives in window:", labeled["serial_number"].nunique())
print("positive rows:", n_pos, "| rate: %.3f%%" % (100 * n_pos / len(labeled)))
pos_drives = labeled.loc[labeled["label"] == 1, "serial_number"].nunique()
print("drives with at least one positive row:", pos_drives)
print("\npositive rows per failing drive:")
print(labeled[labeled["label"] == 1].groupby("serial_number").size().describe().round(1).to_string())

labeled.to_parquet(OUT, index=False)
print("\nsaved:", OUT)
