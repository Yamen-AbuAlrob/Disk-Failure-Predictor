# Disk Failure Predictor

A decision-support system that estimates whether a hard drive will fail within the
next 30 days, so a data-center operator can decide whether to replace it.

Course: Data Mining & Machine Learning, An-Najah National University (Computer Engineering).
Repository: https://github.com/Yamen-AbuAlrob/Disk-Failure-Predictor

## 1. Problem definition

- **Task:** binary classification (fails within 30 days: yes / no), one prediction per daily reading.
- **Decision:** should this drive be replaced now? **User:** data-center administrator.
- **Cost of errors:** a missed failure (FN) means data loss and downtime; a false alarm (FP) means
  replacing a healthy drive early. We assume FN = 10 x FP. This ratio is an assumption, not a
  measured value, so it was tested at 5, 10, 20 and 50 (EXP-05b). At ratio 10 an alert pays off
  only if the failure risk is above about 9.1% (break-even precision 1/(1+10)).

## 2. Dataset

- **Source:** Backblaze Drive Stats, Q2 2026 (`data_Q2_2026.zip`, 91 daily CSV files,
  2026-04-01 to 2026-06-30, about 2 GB). https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data
  Data credit: Backblaze. The raw zip is not stored in this repository.
- **Whole quarter:** about 346k drives per day, 81 drive models, 1,522 failures.
- **Drive model:** `ST12000NM0008` (Seagate 12 TB): 18,521 drives, 145 failures, 19 raw SMART
  columns that vary between drives.
- **Label:** 1 if the drive fails 0 to 30 days after the reading date. Rows after 2026-05-31 are
  dropped (their outcome is unknown). Sample size: 1,121,653 rows, 2,494 positive rows (0.222%),
  from 145 failing drives. The real sample size of failures is 145 drives, not 2,494 rows.
- **Features (16):** raw SMART values `smart_N_raw`. Three duplicated columns (195, 190, 198) were
  removed. Location columns (`datacenter`, `cluster_id`, `vault_id`, `pod_id`, `pod_slot_num`) are
  deliberately NOT used: they describe where a drive is, not its health. See `data/data_dictionary.md`.
- **Splits (by drive, seed 42):** development set 14,816 drives (116 failing) used for all tuning with
  5-fold cross-validation grouped by drive; test set 3,705 drives (29 failing).
- **External set:** `ST8000NM0055` from the same quarter: 13,112 drives, 112 failing, no drive shared
  with the development or test sets.
- **Missing values:** 13 rows (2 drives, all positive) have every SMART value missing.

## 3. Project structure

    data/raw/            Backblaze zip (not tracked by Git)
    data/processed/      parquet files (not tracked by Git)
    data/splits/         drive lists and fold assignment
    data/data_dictionary.md
    src/                 all scripts (see sections 5 and 6)
    app/app.py           Streamlit application
    artifacts/           saved final model (final_logreg.joblib)
    report/outputs/      result tables and logs
    report/figures/      plots
    experiment_log.md    every experiment, including failed or corrected ones
    requirements.txt     pinned versions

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
