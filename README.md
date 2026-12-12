# Disk Failure Predictor

A machine learning decision-support system that predicts whether a hard drive
will fail within the next 30 days, so a data-center operator can replace it
before data is lost.

Course: Data Mining & Machine Learning, An-Najah National University
(Computer Engineering).

## 1. Problem definition

- **Task:** binary classification (fails within 30 days: yes / no).
- **Decision:** should this drive be replaced now?
- **Intended user:** data-center administrator.
- **Cost of errors:**
  - False Negative (missed failure): data loss and downtime. This is the costly error.
  - False Positive (false alarm): an unnecessary early replacement of a healthy drive.
  - Assumed cost ratio: FN = 10 x FP (to be justified, with a sensitivity check
    over other ratios).

## 2. Dataset

- **Source:** Backblaze Drive Stats, daily SMART readings of real drives.
  https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data
  Data credit: Backblaze.
- **Quarter used:** Q2 2026 (`data_Q2_2026.zip`, 91 daily CSV files,
  2026-04-01 to 2026-06-30, about 2 GB compressed).
- **Whole quarter:** about 346k drives per day, 81 drive models, 1,522 failures.
- **Drive model used:** `ST12000NM0008` (Seagate 12 TB), chosen because it has
  enough failures (145), about 18k drives, and 19 informative raw SMART
  attributes including the well-known failure indicators (SMART 5, 187, 188,
  197, 198).
- **Features:** 19 raw SMART attributes (see `data/data_dictionary.md`).
  Location columns (`datacenter`, `cluster_id`, `vault_id`, `pod_id`,
  `pod_slot_num`) are deliberately NOT used: they describe where a drive is,
  not its health, and would not generalize to other data centers.
- **Sample size / positive rate after labeling:** TODO
- Raw files are not stored in this repository because of their size.

## 3. Project structure

```
data/
  raw/                      original Backblaze zip (not tracked by Git)
  processed/                extracted and cleaned data
  splits/                   drive IDs of train / validation / test sets
  data_dictionary.md
src/
  config.py                 fixed random seed and shared settings
  explore_zip.py            first look at one daily file
  count_failures.py         failures per drive model
  explore_smart.py          SMART coverage for candidate models
  extract_model.py          extract the chosen model from all days
notebooks/                  exploration
app/                        Streamlit application
report/                     technical report
experiment_log.md           every experiment, including failed ones
requirements.txt
```

## 4. Setup (Windows)

```powershell
git clone <REPO_URL>
cd Disk-Failure-Predictor
py -3.15 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## 5. How to reproduce

1. Download `data_Q2_2026.zip` and place it in `data/raw/`.
2. `python src/count_failures.py`
3. `python src/explore_smart.py`
4. `python src/extract_model.py`
5. `python src/build_labels.py`
6. `python src/make_split.py`
7. `python src/make_dev_folds.py`
8. Run the experiment scripts in `src/`.
9. `python src/save_final_model.py`
10. `streamlit run app/app.py`

All random operations use the seed in `src/config.py` (`SEED = 42`).

## 6. Methodology notes

- **Label:** a drive-day is positive if the drive fails within the next 30 days.
  Rows in the last 30 days of the window, belonging to drives that did not fail,
  have an unknown outcome (right-censoring) and are dropped.
- **Leakage prevention:** rows of the same drive are highly correlated, so the
  train / validation / test split is done by drive (`serial_number`), not by
  row, and cross-validation is grouped by drive. Preprocessing and feature
  selection are fitted on training data only. The test set is used once, at
  the end.
- **Class imbalance:** failures are rare. Accuracy is not used for model
  selection; we use cost, recall, precision, F1 and ROC-AUC.
- **Baseline and models:** majority baseline, Logistic Regression, linear SVM, Gaussian Naive Bayes, Gini Decision Tree and NumPy KNN.
- **From-scratch implementation:** NumPy Logistic Regression, linear SVM, Gini Decision Tree and KNN.

## 7. Results

The saved Logistic Regression artifact was evaluated once on the untouched test set:

| Metric | Result |
|---|---:|
| ROC-AUC | 0.79071 |
| Precision | 0.03970 |
| Recall | 0.20501 |
| F1 | 0.06652 |
| Cost (FN = 10 x FP) | 5,667 |

Detailed results are in `report/outputs/final_artifact_test_results.csv`. The Streamlit
confidence score is a model score, not a calibrated probability.

## 8. Limitations

TODO. Points to include:
- One drive model and one quarter only.
- Right-censoring and sampling choices.
- The app's confidence score is not a calibrated probability.

## 9. Team and contributions

| Member | Contribution |
|---|---|
| Student A (Yamen) | TODO (write what was actually done) |
| Student B | TODO |

## 10. AI-assistance disclosure

AI tools (Claude) were used for: project planning, explanation of concepts,
and drafting helper scripts (TODO: list exactly what else). All results were
run, verified and are understood by the team members.