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
| Yamen | TODO (write what was actually done) |
| Student B | TODO |

## 10. AI-assistance disclosure

Qasim's own use of AI tools, if any, is to be stated here by him.

AI tools (Claude) were used for: project planning, explanation of concepts,
and drafting helper scripts (TODO: list exactly what else). All results were
run, verified and are understood by the team members.
## 4. Setup (Linux, Python 3.12)

```bash
git clone https://github.com/Yamen-AbuAlrob/Disk-Failure-Predictor.git
cd Disk-Failure-Predictor
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

All random operations use `SEED = 42` from `src/config.py`. Run every script from the
project root, for example `python src/make_split.py`.

## 5. How to reproduce

1. Put `data_Q2_2026.zip` in `data/raw/`.
2. Data: `count_failures.py`, `explore_smart.py`, `extract_model.py`, `build_labels.py`,
   `make_split.py`, `make_dev_folds.py`, `inspect_features.py`, `check_duplicates.py`.
3. Shared tools: `cv_utils.py` (cost curve and threshold), `cv_oof.py` (grouped
   out-of-fold scores), `cv_tuning.py`, `sweep_utils.py`, `knn_scratch.py` (KNN in NumPy).
4. Experiments (table below), then `prepare_external.py ST8000NM0055`,
   `final_eval_external.py`, `final_eval_test.py`.
5. App: `streamlit run app/app.py`.

| Log entry | What | Script |
|---|---|---|
| EXP-01, EXP-05a | baseline and model comparison | `compare_models.py` |
| EXP-02 | raw vs scaled vs log1p + scaled | `exp1_scaling.py logistic` and `knn` |
| EXP-03 | all features vs 8 selected vs PCA | `exp2_features.py` |
| EXP-04 | hyperparameter tuning, train vs validation curves | `exp3_tree.py`, `exp3_knn.py`, `exp3_logreg.py`, `exp3_logreg_ext.py` |
| EXP-05b | cost-ratio sensitivity | `exp4_cost_ratio.py` |
| EXP-06 | missing values, noise, time shift | `exp5_robustness.py` |
| EXP-07 | KNN from scratch equals scikit-learn | `knn_check.py` |
| EXP-08 | drive-level error analysis | `exp8_error_analysis.py` |
| EXP-09, EXP-09b | external drive model and feature shift | `final_eval_external.py`, `compare_models_dist.py` |
| EXP-10 | final model on the test set | `final_eval_test.py` |

Older scripts by Qasim (`run_*.py`, `save_final_model.py`,
`evaluate_final_artifact.py`, `smoke_test.py`) and their result files
(`initial_experiment_results.csv`, `three_more_experiment_results.csv`, `knn_results.csv`,
`cost_sensitivity_results.csv`, `feature_pca_results.csv`, `grouped_cv_results.csv`,
`robustness_results.csv`, `final_test_results.csv`, `final_artifact_test_results.csv`) are
kept for history. They are superseded: their threshold search only tried the quantiles
1% to 99% and did not include "never alert", and their test results are discussed in
the experiment log. The model file `artifacts/disk_failure_model.npz` is also superseded.

## 6. Methodology notes

- **Leakage:** rows of the same drive are almost identical, so every split is by drive
  (`serial_number`) and cross-validation is grouped by drive. Imputation, log1p, scaling,
  feature selection, PCA and undersampling are fitted on the training part of each fold only.
- **Imbalance:** positives are 0.2% of rows. Training uses undersampling (20 healthy rows per
  failing row) inside each fold; evaluation parts keep the natural rate. Scores are therefore
  not calibrated probabilities.
- **Threshold:** chosen on the full cost curve of out-of-fold scores (every possible threshold
  plus "never alert"), not on a fixed grid.
- **Metrics:** cost (FP + 10 x FN), precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix.
  Accuracy is not used. The reference is "never alert" (cost 20,550 on the development set).
- **Test set:** the test set (29 failing drives) was opened three times: twice by Qasim
  before the final selection (a KNN model and a saved Logistic model), and once more by the
  final model (EXP-10). It is therefore not a selection-free estimate. All final choices were
  made by cross-validation on the development set; the main result on unseen data is the
  external drive model (EXP-09).
- **From scratch:** KNN in NumPy (`src/knn_scratch.py`), identical to scikit-learn's
  `KNeighborsClassifier` on 1,000 queries (EXP-07). Ties: the earlier training row is nearer.

## 7. Results

Final model: Logistic Regression (C = 0.001), 16 features, median imputation, log1p, scaling,
threshold 0.477 (FN = 10 x FP).

| Set | ROC-AUC | Cost | Never-alert cost | Saving | Failing drives alerted |
|---|---:|---:|---:|---:|---:|
| Development (5-fold CV) | 0.896 | 16,805 (mean of 3 seeds) | 20,550 | 18% | 78 of 116 |
| Test (29 failing drives) | 0.839 | 4,152 | 4,390 | 5.4% | 17 of 29 |
| External model ST8000NM0055 | 0.863 | 116,119 | 13,960 | -732% | 95 of 112 |

Development cost of the tuned models (mean of 3 seeds): decision tree depth 4: 16,304;
Logistic: 16,805; KNN K = 61: 16,848. The differences are within noise.
On the external model the ranking transfers (AUC 0.863) but the same threshold flags 29% of
healthy drives, so it must be recalibrated for another drive model.
Details: `experiment_log.md` and `report/outputs/`.

## 8. Limitations

- One drive model and one quarter; the model does not transfer to other models as is.
- Only 116 failing drives in development and 29 in test: all numbers are uncertain, and the
  standard deviations over seeds understate this because the folds are fixed.
- About a third of failing drives (38 of 116) never get an alert; some show no SMART warning.
- Precision per row is about 14%; the gain over "never alert" is small on test.
- Scores are not calibrated probabilities (undersampling during training).
- A drive that stops reporting can fail silently (13 rows).

## 9. Team and contributions

| Member | Contribution |
|---|---|
| Yamen | Data pipeline (extraction, labels, drive-level split, folds), feature checks, cost-curve threshold search, grouped CV, KNN from scratch and its test, experiments EXP-01 to EXP-10, Streamlit app, README and experiment log |
| Qasim | First experiment scripts (NumPy Logistic Regression and linear SVM, Gaussian Naive Bayes, Gini decision tree from scratch, NumPy KNN), first saved model and app, first result files (superseded) |

Git history: 19 commits by yamen, 2 by qasem (the second member added his work in single large commits).

## 10. AI-assistance disclosure

Qasim's own use of AI tools, if any, is to be stated here by him.

Claude (Anthropic) was used for project planning, explanations, code review, and writing most
of the code of Yamen's part (`src/cv_*.py`, `exp*.py`, `final_*.py`, `prepare_external.py`,
`app/app.py`) and drafts of `experiment_log.md` and this README. Yamen ran every command
and checked every output. Claude also found errors in the first experiment scripts (threshold
search, baseline, test-set use); these are listed in the experiment log.
