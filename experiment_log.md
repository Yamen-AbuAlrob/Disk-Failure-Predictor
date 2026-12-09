# Experiment Log

How to use this file: add a new entry for every experiment right after running
it. Record failures too. Never rewrite old entries; add a correction below them.

## 0. Problem framing

- **Decision:** should this drive be replaced now?
- **User:** data-center administrator.
- **Positive class:** drive fails within 30 days of the reading date.
- **Cost of errors:**
  - FN (missed failure): data loss, downtime (costly).
  - FP (false alarm): early replacement of a healthy drive.
  - Assumed ratio FN = 10 x FP. Justification: TODO
  - Sensitivity check planned for ratios: 5, 10, 20, 50.
- **Primary metric:** expected cost on validation data. Also report recall,
  precision, F1, ROC-AUC. Accuracy is not used for model selection.

## 1. Design decisions (and why)

| # | Date | Decision | Reason |
|---|------|----------|--------|
| D1 | TODO | Split by drive (serial_number), not by row | Rows of one drive are almost identical, a row split leaks information |
| D2 | TODO | Label = fails within next 30 days | TODO (justify the 30-day horizon: enough time to replace a drive) |
| D3 | TODO | Drop rows whose label is unknown (last 30 days of the window, drive not failed) | Right-censoring: we cannot know their outcome |
| D4 | TODO | One quarter only: Q2 2026 | Enough failures, fits our hardware (8-16 GB RAM, limited disk) |
| D5 | TODO | Fixed seed 42 in src/config.py | Reproducibility |
| D6 | TODO | Location columns (datacenter, cluster_id, vault_id, pod_id, pod_slot_num) are NOT features | They describe where a drive is, not its health; the model could learn location instead of health and would not generalize to other data centers |
| D7 | TODO | Drive model = ST12000NM0008 | 145 failures, ~18k drives, 19 informative raw SMART columns including SMART 5, 187, 188, 197, 198, realistic failure rate. Another model will be used for the distribution-shift test |
| D8 | TODO | Use raw SMART values (smart_N_raw) only, not normalized | Raw values are easier to interpret and explain. Normalized values may be tested later as an experiment |

## 2. Data log

| Date | What I did | What I found | Action taken |
|------|------------|--------------|--------------|
| 2026-12-05 | Downloaded `data_Q2_2026.zip` from Backblaze | 2.0 GB, 91 daily CSV files (2026-04-01 to 2026-06-30) | Placed in data/raw/, not tracked by Git |
| TODO | Looked at one daily file (`explore_zip.py`) | 345,738 rows (drives) and 197 columns on 2026-04-01; 14 failures that day. First 11 columns are not SMART: date, serial_number, model, capacity_bytes, failure, datacenter, cluster_id, vault_id, pod_id, pod_slot_num, is_legacy_format | Decided not to use location columns (D6) |
| TODO | Counted failures per model over the whole quarter (`count_failures.py`) | 81 models, 1,522 failures in the file (Backblaze reports 1,498 for the quarter; small gap, probably drives outside their report). Top models: HGST HUH721212ALN604 (180), TOSHIBA MG07ACA14TA (179), ST12000NM0008 (145) | Shortlisted 3 candidates |
| TODO | Checked raw SMART coverage on 2026-05-15 for the 3 candidates (`explore_smart.py`) | Columns >= 90% filled and varying between drives: HGST 16, Toshiba 16, ST12000NM0008 19 | Chose ST12000NM0008 (D7) |
| TODO | Extract chosen model from all days (`extract_model.py`) | TODO: shape, drives, failures, missing fraction per column | TODO |
| TODO | Missing values check | TODO | TODO |
| TODO | Outliers check (Seagate SMART 1, 7, 195 are huge noisy counters; check 188) | TODO | TODO (maybe log1p transform) |
| TODO | Class balance after labeling | positive rate: TODO | TODO |
| TODO | Duplicates check | TODO | TODO |
| TODO | Leakage check | TODO | TODO |

## 3. Experiment entry template

Copy this block for each new experiment.

```
### EXP-XX: short title
- Date / author:
- Goal: what question am I answering?
- Hypothesis: what do I expect, and why? (write BEFORE running)
- Setup: data split, features, model, hyperparameters, seed
- Result: numbers (table or plot file name)
- Interpretation: why did this happen?
- Decision: what do I do next? Keep / drop / retry
- Status: success / failed / inconclusive
```

## 4. Planned experiments (from the project brief)

| ID | Experiment | Status |
|----|------------|--------|
| EXP-01 | Baseline (majority class) | TODO |
| EXP-02 | Raw vs scaled features (KNN, SVM) | TODO |
| EXP-03 | All features vs selected subset vs PCA | TODO |
| EXP-04 | Hyperparameter tuning with grouped CV, under/overfitting curves | TODO |
| EXP-05 | Metrics comparison and threshold selection by cost | TODO |
| EXP-06 | Robustness: missing values, noise, distribution shift (other drive model) | TODO |
| EXP-07 | From-scratch KNN vs scikit-learn (same predictions) | TODO |

## 5. Experiment entries

(Add entries here, newest at the bottom.)

## 6. Failed or abandoned attempts

Keep a short line for each failure. These are graded as evidence of method.

| Date | What I tried | Why it failed | What I learned |
|------|--------------|---------------|----------------|
| TODO | TODO | TODO | TODO |

## 7. Open questions

- Is the 30-day horizon the right choice? Could compare 14 / 30 / 60 days.
- How should the huge noisy Seagate counters (SMART 1, 7, 195) be handled?
- How many negative rows should we keep per drive (sampling), and how does it change precision?