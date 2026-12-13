# Data dictionary

Source: Backblaze Drive Stats, Q2 2026 (credit: Backblaze). One row = one drive on one day.
The files in `data/processed/` are not tracked by Git; run the scripts in `src/` to rebuild them.

## Files

| File | Rows | Content | Script |
|---|---:|---|---|
| `data/raw/data_Q2_2026.zip` | - | original: 91 daily CSV files, 197 columns each | download |
| `st12000nm0008_raw.parquet` | 1,671,057 | all rows of ST12000NM0008 (4 base + 19 SMART columns) | `extract_model.py` |
| `st12000nm0008_labeled.parquet` | 1,121,653 | rows up to 2026-05-31 with label | `build_labels.py` |
| `dev.parquet` | 897,347 | 14,816 drives (116 failing), with `fold` | `make_dev_folds.py` |
| `test.parquet` | 224,306 | 3,705 drives (29 failing) | `make_dev_folds.py` |
| `ext_ST8000NM0055.parquet` | 791,217 | external drive model, 13,112 drives (112 failing) | `prepare_external.py` |
| `data/splits/*.csv` | - | drive lists (train, val, test) and fold of each dev drive | `make_split.py`, `make_dev_folds.py` |

## Columns that are not features

| Column | Meaning | Why it is not a feature |
|---|---|---|
| `date` | day of the reading | identifies the row; would let a model learn the calendar |
| `serial_number` | drive identifier | identifies the drive; used for the split by drive |
| `model` | drive model | constant inside one model |
| `failure` | 1 on the day the drive failed (raw file only) | it is the outcome |
| `days_to_failure` | failure date minus reading date | built from the outcome (leakage); used only for analysis |
| `label` | target: 1 if the drive fails 0 to 30 days after `date` | target |
| `fold` | 0 to 4, cross-validation fold of the drive (dev only) | bookkeeping |
| `datacenter`, `cluster_id`, `vault_id`, `pod_id`, `pod_slot_num` | where the drive is | describe the place, not the health; not extracted |

Only `smart_N_raw` columns are used; the normalized `smart_N_normalized` columns are not.

## The 16 features

Values are raw SMART counters of the daily reading (dev set, all rows). Names are the standard
SMART names; Seagate encodes some raw values in a vendor-specific way (for example 1, 7 and 188
can pack several counters), so the meaning of the numbers was not verified for this model.

| Feature | Standard SMART name | Median | Max | Zeros |
|---|---|---:|---:|---:|
| `smart_1_raw` | Raw read error rate | 1.2e8 | 2.4e8 | 0% |
| `smart_4_raw` | Start/stop count | 14 | 3,872 | 0% |
| `smart_5_raw` | Reallocated sectors count | 0 | 6.5e4 | 92.8% |
| `smart_7_raw` | Seek error rate | 5.3e8 | 6.4e11 | 0% |
| `smart_9_raw` | Power-on hours | 5.3e4 | 5.8e4 | 0% |
| `smart_12_raw` | Power cycle count | 14 | 3,870 | 0.04% |
| `smart_187_raw` | Reported uncorrectable errors | 0 | 6.6e4 | 95.7% |
| `smart_188_raw` | Command timeout | 0 | 1.3e12 | 89.7% |
| `smart_192_raw` | Power-off retract count | 4 | 1.1e6 | 5.2% |
| `smart_193_raw` | Load cycle count | 2,802 | 1.1e6 | 0% |
| `smart_194_raw` | Temperature (Celsius) | 32 | 60 | 0% |
| `smart_197_raw` | Current pending sector count | 0 | 3.1e4 | 99.1% |
| `smart_199_raw` | UDMA CRC error count | 0 | 1.6e4 | 98.3% |
| `smart_240_raw` | Head flying hours | 5.3e4 | 5.8e4 | 0% |
| `smart_241_raw` | Total LBAs written | 1.5e11 | 2.2e11 | 0% |
| `smart_242_raw` | Total LBAs read | 6.8e11 | 1.2e12 | 0% |

## Columns removed before modelling

Identical to another column in 100% of the rows: `smart_195_raw` (equal to `smart_1_raw`),
`smart_190_raw` (equal to `smart_194_raw`), `smart_198_raw` (equal to `smart_197_raw`).

Kept although strongly correlated (tested in EXP-03): `smart_4`/`smart_12` (correlation 0.988),
`smart_9`/`smart_240` (0.989).

## Notes

- Many columns are huge counters (up to 1e12) and mostly zero for healthy drives, so the
  pipeline applies `log1p` before scaling (EXP-02).
- `smart_188_raw` has values equal to 2^32 (hypothesis: combined counters, not verified).
- No missing values except 13 rows (2 drives) where every SMART value is empty.
- Label rate: 0.222% positive rows (dev: 2,055 positives of 897,347 rows).
