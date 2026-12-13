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
  - Assumed ratio FN = 10 x FP. Justification: an assumption, not a measured value: a missed failure means data loss and downtime, a false alarm means replacing a healthy drive early. Tested at 5, 10, 20 and 50 (EXP-05b).
  - Sensitivity check planned for ratios: 5, 10, 20, 50.
- **Primary metric:** cost (FP + 10 x FN) of out-of-fold scores on the development set (5-fold CV by drive; one validation set was rejected, see section 9). Also report recall,
  precision, F1, ROC-AUC. Accuracy is not used for model selection.

## 1. Design decisions (and why)

| # | Date | Decision | Reason |
|---|------|----------|--------|
| D1 | 2026-12 | Split by drive (serial_number), not by row | Rows of one drive are almost identical, a row split leaks information |
| D2 | 2026-12 | Label = fails within next 30 days | Enough time to replace a drive (assumed; 14 and 60 days were not compared) |
| D3 | 2026-12 | Drop rows whose label is unknown (last 30 days of the window, drive not failed) | Right-censoring: we cannot know their outcome |
| D4 | 2026-12 | One quarter only: Q2 2026 | Enough failures, fits our hardware (8-16 GB RAM, limited disk) |
| D5 | 2026-12 | Fixed seed 42 in src/config.py | Reproducibility |
| D6 | 2026-12 | Location columns (datacenter, cluster_id, vault_id, pod_id, pod_slot_num) are NOT features | They describe where a drive is, not its health; the model could learn location instead of health and would not generalize to other data centers |
| D7 | 2026-12 | Drive model = ST12000NM0008 | 145 failures, ~18k drives, 19 informative raw SMART columns including SMART 5, 187, 188, 197, 198, realistic failure rate. Another model will be used for the distribution-shift test |
| D8 | 2026-12 | Use raw SMART values (smart_N_raw) only, not normalized | Raw values are easier to interpret and explain. Normalized values may be tested later as an experiment |
| D3b | 2026-12 | Correction of D3: one observation window for ALL drives, 2026-04-01 to 2026-05-31 (end of data minus 30 days) | Dropping only the healthy rows after the cutoff would make June almost all positive and the model could learn the date |
| D9 | 2026-12 | Never used as features: failure, days_to_failure, fail_date, serial_number, date, label | They identify the row or contain the outcome (leakage) |
| D10 | 2026-12 | First split 60/20/20 by drive (failing drives 87/29/29), seed 42; train and validation later merged into dev | Keeps the test set fixed; see D13 |
| D11 | 2026-12 | Undersampling for training only: 20 healthy rows per positive row, inside each fold on the training parts; evaluation parts keep the natural rate (0.2%) | Scores are not calibrated, so the threshold is chosen on natural-rate out-of-fold scores; 5:1 and 50:1 not tried |
| D12 | 2026-12 | (number not used) | - |
| D13 | 2026-12 | Evaluation, tuning and threshold choice with 5-fold CV grouped by drive on dev (116 failing drives out-of-fold), not one validation set | The validation set had only 29 failing drives; make_datasets.py (one fixed 20:1 sample) was abandoned |
| D14 | 2026-12 | Removed duplicated columns smart_195, smart_190, smart_198 (identical in 100% of rows): 16 features | Same information twice |
| D15 | 2026-12 | log1p before scaling for all models | Counters range up to 1e12 (EXP-02) |
| D16 | 2026-12 | Kept the near-duplicate pairs smart_4/smart_12 (0.988) and smart_9/smart_240 (0.989) | Not identical; not tested separately (EXP-03 compares all 16 features with 8 selected and PCA) |
| D17 | 2026-12 | Final model: Logistic Regression C = 0.001, 16 features, threshold 0.477 from dev out-of-fold scores at FN = 10 x FP | Among the cheapest in EXP-04 and EXP-05b, best at ratio 50, least fragile in EXP-06; differences to the tree and KNN are within noise |
| D18 | 2026-12 | Main unseen-data result = external drive model ST8000NM0055 (EXP-09); test set reported with disclosure (EXP-10) | The test set was opened twice before the final selection |

## 2. Data log

| Date | What I did | What I found | Action taken |
|------|------------|--------------|--------------|
| 2026-12-05 | Downloaded `data_Q2_2026.zip` from Backblaze | 2.0 GB, 91 daily CSV files (2026-04-01 to 2026-06-30) | Placed in data/raw/, not tracked by Git |
| 2026-12 | Looked at one daily file (`explore_zip.py`) | 345,738 rows (drives) and 197 columns on 2026-04-01; 14 failures that day. First 11 columns are not SMART: date, serial_number, model, capacity_bytes, failure, datacenter, cluster_id, vault_id, pod_id, pod_slot_num, is_legacy_format | Decided not to use location columns (D6) |
| 2026-12 | Counted failures per model over the whole quarter (`count_failures.py`) | 81 models, 1,522 failures in the file (Backblaze reports 1,498 for the quarter; small gap, probably drives outside their report). Top models: HGST HUH721212ALN604 (180), TOSHIBA MG07ACA14TA (179), ST12000NM0008 (145) | Shortlisted 3 candidates |
| 2026-12 | Checked raw SMART coverage on 2026-05-15 for the 3 candidates (`explore_smart.py`) | Columns >= 90% filled and varying between drives: HGST 16, Toshiba 16, ST12000NM0008 19 | Chose ST12000NM0008 (D7) |
| 2026-12 | Extract chosen model from all days (`extract_model.py`) | shape (1,671,057 x 23), 18,521 drives, 145 failures, 2026-04-01 to 2026-06-30; the printed missing fraction is 0.0 (rounded) | 19 SMART columns kept; real missing rows were found later (next rows) |
| 2026-12 | Missing values check | 13 rows (2 drives, all positive) have every SMART value missing (e.g. drive ZL00565K, 12 days in a row); found when the first model failed with NaN | Median imputation fitted on training parts (EXP-02 onward); limitation: a drive that stops reporting can fail silently |
| 2026-12 | Outliers check (Seagate SMART 1, 7, 195 are huge noisy counters; check 188) | Counters up to 1e12 (smart_7, 188, 241, 242); smart_5, 187, 188, 197 are 0 in most healthy rows; smart_188 has values equal to 2^32 (hypothesis: combined counters) | log1p then scaling (D15, EXP-02) |
| 2026-12 | Class balance after labeling | 2,494 positive rows of 1,121,653 (0.222%) from 145 failing drives (mean 17.2 positive rows per failing drive) | Undersampling in training only (D11); cost and PR-AUC instead of accuracy |
| 2026-12 | Duplicates check | No duplicate (drive, date) rows; smart_195 = smart_1, smart_190 = smart_194, smart_198 = smart_197 in 100% of rows | Removed 195, 190, 198 (D14) |
| 2026-12 | Leakage check | Rows of one drive are almost identical; no drive appears in two splits (checked in make_split.py); preprocessing fitted on training parts only | Split and CV by drive (D1) |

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
| EXP-01 | Baseline (majority class) | done |
| EXP-02 | Raw vs scaled features (KNN, SVM) | done (Logistic and KNN; SVM not run) |
| EXP-03 | All features vs selected subset vs PCA | done |
| EXP-04 | Hyperparameter tuning with grouped CV, under/overfitting curves | done (tree, KNN, Logistic; Random Forest and SVM not tuned) |
| EXP-05 | Metrics comparison and threshold selection by cost | done (EXP-05a, EXP-05b) |
| EXP-06 | Robustness: missing values, noise, distribution shift (other drive model) | done (EXP-06, EXP-09, EXP-09b) |
| EXP-07 | From-scratch KNN vs scikit-learn (same predictions) | done |

## 5. Experiment entries

The experiment entries are in section 8 (grouped 5-fold CV on the development set, EXP-01 to EXP-10); failed or corrected attempts are in section 9.

## 6. Failed or abandoned attempts

Keep a short line for each failure. These are graded as evidence of method.

| Date | What I tried | Why it failed | What I learned |
|------|--------------|---------------|----------------|
| 2026-12 | See the table in section 9 (entries added later) | - | - |

## 7. Open questions

- Is the 30-day horizon the right choice? Could compare 14 / 30 / 60 days.
- How should the huge noisy Seagate counters (SMART 1, 7, 195) be handled?
- How many negative rows should we keep per drive (sampling), and how does it change precision?

Status at the end of the project: the 30-day horizon was not compared with 14 or 60 days; the huge counters are handled with log1p (EXP-02); the 20:1 undersampling ratio was fixed (5:1 and 50:1 not tried); Random Forest and SVM were not tuned.

## 8. Experiment entries (grouped 5-fold CV on dev, by drive)

Setup common to all entries below: dev set, 5 folds by drive (`fold` column),
train undersampled 20:1 inside each fold, median imputation + log1p + scaling
fitted on the training part of each fold only, out-of-fold scores for all
897,347 rows (116 failing drives), cost = FP + 10 x FN, threshold chosen on the
full cost curve (`src/cv_utils.py`), seed 42. Test set not used.
"Never alert" cost on dev = 10 x 2055 = 20,550.

### EXP-01: baseline (never alert)
- Result: cost 20,550, recall 0, ROC-AUC 0.5.
- Interpretation: any model must beat 20,550 to be worth using at FN = 10 x FP.
  Break-even precision = 1/(1+10) = 9.1%.
- Status: success.

### EXP-02: raw vs scaled vs log1p+scaled
- Hypothesis (stated before the run): raw features fail because SMART scales
  range from ~1e1 to ~1e12; log1p + scaling is best.
- Setup: Logistic Regression and KNN (K=15, unweighted), `src/exp1_scaling.py`.
- Result (cost / ROC-AUC): 
  - Logistic: raw 20,530 / 0.603; scaled 18,779 / 0.780; log1p+scaled 17,100 / 0.881.
  - KNN: raw 20,550 / 0.622 (best threshold = never alert); scaled 18,948 / 0.706; log1p+scaled 18,398 / 0.821.
- Interpretation: same ordering for both models. For KNN the huge columns
  (smart_241/242) probably dominate the distance (hypothesis, not tested).
- Caveat: one run, one seed. K=15 not tuned.
- Status: success.

### EXP-05a (preliminary): model comparison
- Result (cost / ROC-AUC / PR-AUC): Random Forest (depth 8) 16,720 / 0.902 / 0.167;
  Logistic 17,100 / 0.881 / 0.149; Decision Tree (depth 5) 17,317 / 0.880 / 0.078;
  Gaussian NB 20,550 / 0.878 / 0.062 (no profitable threshold).
- Interpretation: differences among the top three are small relative to 116
  failing drives. Hyperparameters not tuned yet (EXP-04).
- Status: inconclusive (needs repeated CV).

### EXP-07: KNN from scratch vs scikit-learn
- Setup: K=5, 5,000 training rows, 1,000 queries, `src/knn_check.py`.
- Result: max score difference 0.0, 0 prediction mismatches of 1,000.
- Tie rule: equal distances -> earlier training row is nearer (stable sort).
- Status: success.

### EXP-04: hyperparameter tuning with grouped CV (under/overfitting curves)
- Setup: same CV setup as section 8; each value run with 3 seeds (42, 43, 44),
  mean and std reported. The seeds change only the negative sample and the
  model randomness; the 5 folds (116 failing drives) are fixed, so the std
  understates the real uncertainty. Scripts: `src/cv_tuning.py`,
  `src/sweep_utils.py`, `src/exp3_tree.py`, `src/exp3_knn.py`,
  `src/exp3_logreg.py`, `src/exp3_logreg_ext.py`. Figures in `report/figures/`.
- Hypothesis (stated before the runs): very shallow trees and very large K underfit;
  very deep trees and K = 1 overfit; weaker regularization (large C) overfits more.
- Result, Decision Tree (cost / validation AUC):
  - depth 1: 20,550 / 0.794 (underfitting: train and validation both low, no profitable threshold).
  - depths 2-4: about 16,300-16,400 / 0.875-0.891 (best region; depth 4 has the best AUC).
  - depth 10: 18,760 / 0.562 with train AUC 0.989; depth None: 20,204 / 0.651 with train AUC 1.0 (overfitting).
- Result, KNN (cost / validation AUC): K=1: 20,550 / 0.695; K=15: 17,911 / 0.825;
  K=61: 16,848 / 0.863 (best cost); K=251: 17,356 / 0.886 (best AUC, still rising,
  the grid did not reach the optimum for AUC).
  Train AUC of KNN is about 1 by construction (the nearest neighbour of a
  training row is itself), so only validation AUC is used.
- Result, Logistic Regression (C): validation AUC peaks at C=0.0001 (0.9115);
  best cost at C=0.001 (16,805 +- 40). For C >= 1 results are flat (about 17,190).
  Between C=0.0003 and 0.001 the number of alerts jumps from about 1,700 to
  6,000, so cost and AUC prefer different values.
- Interpretation: deep trees memorize the near-identical rows of the training
  drives (train AUC 1.0, validation 0.56), which is the reason for the
  split by drive (D1). The best trees, KNN and Logistic are within noise of each other.
- Decision (provisional): tree depth 4, KNN K=61, Logistic C=0.001.
- Caveats: best value chosen on the same out-of-fold scores used to report the
  cost (optimistic); train AUC is on the undersampled 20:1 sample, validation AUC
  on the natural distribution; Random Forest and SVM not tuned yet.
- Status: success.

### EXP-03: all 16 features vs top-8 selected vs PCA-8
- Hypothesis (proposed before the run): top8 and pca8 are about as good as all16, within noise; pca8 maybe slightly worse.
- Setup: Logistic (C=0.001) and Decision Tree (depth 4), 3 seeds, same CV setup as section 8. Imputation, log1p, scaling, SelectKBest(f_classif, k=8) and PCA(8) are all fitted on the training part of each fold only. Script: `src/exp2_features.py`.
- Result (cost / pooled ROC-AUC):
  - Logistic: all16 16,805 / 0.896; top8 17,073 / 0.901; pca8 17,341 / 0.902.
  - Tree: all16 16,304 / 0.878; top8 16,704 / 0.852; pca8 17,698 / 0.855.
- Selected features: smart_5, 7, 187, 188, 197 in all 5 folds; smart_4, 9, 192 in most folds.
- Interpretation: by cost, all16 is best for both models; reducing features did not help. The hypothesis holds for the AUC of Logistic only, not for cost, and not for the tree.
- Decision: keep all 16 features.
- Caveat: the std understates the real uncertainty (folds are fixed).
- Status: success.

### EXP-05b: cost-ratio sensitivity (FN = 5, 10, 20, 50 x FP), new threshold for each ratio
- Setup: Logistic (C=0.001), Tree (depth 4), KNN (K=61); out-of-fold scores, 3 seeds; threshold re-chosen on the full cost curve for each ratio. Script: `src/exp4_cost_ratio.py`.
- Result (cost; never-alert cost in brackets): ratio 5: Logistic 9,211, Tree 9,131, KNN 9,172 (10,275); ratio 10: 16,805 / 16,304 / 16,848 (20,550); ratio 20: 28,380 / 28,720 / 28,860 (41,100); ratio 50: 52,530 / 57,295 / 57,886 (102,750).
- Saving over never-alert: 10-11% at ratio 5, 18-21% at 10, 30-31% at 20, 44-49% at 50.
- Interpretation: all three models beat never-alert at every ratio. Higher ratio means more alerts and higher recall (Logistic recall 17% at ratio 5, 69% at ratio 50). At ratios 5 and 10 the models are within noise of each other; at ratio 50 Logistic is clearly best.
- Correction: the earlier sensitivity file (`cost_sensitivity_results.csv`) used one fixed threshold and the 1%-99% quantile grid, so it wrongly suggested a break-even ratio near 20. Superseded by this experiment.
- Status: success.

### EXP-06: robustness (missing values, noise, time shift)
- Setup: Logistic (C=0.001) and Tree (depth 4) trained on clean training parts of each fold; evaluation parts perturbed; threshold fixed from the clean out-of-fold scores; 3 seeds; script `src/exp5_robustness.py`. Missing values: random cells set to NaN then median-imputed. Noise: Gaussian added in the scaled space (0.1, 0.5, 1.0 sd). Time shift: train only on rows before 2026-05-01, evaluate on April rows (in time) and May rows (shifted), held-out drives in both.
- Result (cost, saving vs never-alert): Logistic clean 16,804 (18.2%), missing 5/20/40% 17,032 / 17,850 / 18,818 (17.1 / 13.1 / 8.4%), noise 0.1/0.5/1.0 sd 17,000 / 17,579 / 18,606 (17.3 / 14.5 / 9.5%). Tree clean 16,129 (21.5%), missing 19,174 at 40% (6.7%), noise 1.0 sd 20,698 (-0.7%, worse than never-alert).
- Time shift: Logistic AUC 0.909 (April) vs 0.908 (May); saving 20.9% vs 12.4%; precision 0.165 vs 0.124. Tree AUC 0.816 for both; saving 14.6% vs 9.0%.
- Interpretation: performance degrades gradually. The tree is more fragile than Logistic. Under time shift the ranking quality stays but the fixed threshold fits May worse.
- Caveats: cell-wise random missingness (real missing values are whole rows); one drive model and only one month of shift; April labels look into May; few failing drives in May. Tree clean cost differs by about 175 from EXP-04 only because of the random stream, which shows the noise level.
- Status: success.

### EXP-08: error analysis at drive level
- Setup: Logistic (C=0.001), out-of-fold scores (seed 42), threshold chosen by cost at FN = 10 x FP (threshold 0.477, row-level cost 16,761, recall 899/2055). Script `src/exp8_error_analysis.py`, per-drive table in `report/outputs/exp8_failing_drives.csv`.
- Result: 78 of 116 failing drives (67.2%) got at least one alert inside their 30-day window (row-level recall is 43.7%). Day of the first alert before failure: median 19; 62 drives with at least 7 days of notice, 48 with at least 14 days. 99 of 14,700 healthy drives (0.7%) got at least one alert.
- Caught vs missed drives (share with a non-zero value in the positive rows): smart_5 100% vs 47%, smart_187 100% vs 50%, smart_188 88% vs 42%, smart_197 77% vs 13%. About half of the missed drives show no clear SMART warning, which is consistent with a recall ceiling below 100%.
- Early rows of failing drives (older than 30 days before failure): 327 of 1,751 rows (18.7%) were alerted, against roughly 0.55% for healthy drives (derived). The 30-day label counts these as false alarms, although the drive does fail later.
- Row-level false alarms are concentrated: about 49 alerted rows per alerted healthy drive (derived), so drive-level precision (about 44% = 78 / (78 + 99), approximate) is much higher than row-level precision (14%).
- Caveats: one seed; threshold chosen on the same scores; only 116 failing drives; "alerted drives" counts any alert, not an operational alert policy.
- Status: success.

### EXP-09: external evaluation on another drive model (ST8000NM0055, same quarter)
- Setup: final model = Logistic (C=0.001), 16 features, median imputation + log1p + scaling, fitted on ALL dev (undersampled 20:1); threshold 0.4773 chosen on dev out-of-fold scores at FN = 10 x FP (dev cost 16,761). Evaluated ONCE on ST8000NM0055 (112 failing drives, 13,112 drives, 791,217 rows, 0 drives shared with dev/test), same labeling code. Scripts `src/prepare_external.py`, `src/final_eval_external.py`. Hypothesis (stated before the run): AUC drops below 0.90 and the threshold transfers badly.
- Result: ROC-AUC 0.863, PR-AUC 0.033. With the fixed dev threshold: 112,675 alerts (14.2% of rows), cost 116,119 against never-alert 13,960 (8 times worse). 95 of 112 failing drives alerted (85%), but also 3,783 of 13,000 healthy drives (29%; 0.7% on dev). For reference only, a threshold chosen on the external data itself (0.997) gives cost 13,671, a 2% saving.
- Interpretation: the ranking transfers (AUC 0.863) but the score scale and the threshold do not; with this model the cost-optimal rule would have to be recalibrated for each drive model, and even then the gain is small. Possible cause (not tested): SMART value scales differ between models.
- Decision: no changes to the model after seeing this result; it is reported as a limitation. The app must say that it was built for ST12000NM0008.
- Status: success (negative result).

### EXP-09b: why the external model differs (feature distributions, healthy rows only)
- Setup: `src/compare_models_dist.py`, healthy rows of dev vs ST8000NM0055, log1p scale, shift measured in dev standard deviations. Output `report/outputs/dist_dev_vs_ext.csv`.
- Result: largest shifts in smart_193 (7.1 sd), smart_240 (2.5), smart_9 (2.1), smart_192 (1.3). Median power-on time is higher in ST8000NM0055 (about 76k vs 54k hours if smart_9 counts hours; derived from the log values). Warning signals fire more on healthy rows of the external model: smart_5 non-zero in 25.4% (dev 7.0%), smart_187 in 13.6% (4.1%), smart_197 in 4.5% (0.84%); in its failing rows they are 83.8%, 83.2%, 28.9%.
- Interpretation (hypothesis, not tested): the external drives are older, so SMART warnings are common on healthy drives too; the same threshold then raises many false alarms (29% of healthy drives). smart_193 is far outside the training range.
- Decision: no change to the model after seeing the external result; reported as a limitation.
- Status: success.

### EXP-10: final model on the test set (third time the test set is opened)
- Disclosure: the test set (29 failing drives) was already evaluated twice by team member B before the final selection (a KNN model and a saved Logistic model), so it is not a selection-free estimate. This run uses the final model chosen from cross-validation on dev only and the dev threshold, with no change after seeing the result. The main unseen-data result is EXP-09.
- Setup: `src/final_eval_test.py`, model `artifacts/final_logreg.joblib` (Logistic C=0.001, 16 features), threshold 0.4773.
- Result: ROC-AUC 0.8393, PR-AUC 0.1211. Cost 4,152 against never-alert 4,390 (saving 5.4%). 1,291 alerts (tp 139, fp 1,152, fn 300); precision 0.108, recall 0.317. Failing drives alerted: 17 of 29; healthy drives alerted: 23 of 3,676.
- Interpretation: still cheaper than never-alert, but by a small margin (238 cost units); precision is close to the break-even 9.1% for FN = 10 x FP. With 29 failing drives one drive moves recall by about 3.4 points, so the gap to dev (saving 18.5%) may be noise; no confidence interval was computed.
- Status: success (small gain).

## 9. Failed, abandoned or corrected attempts (added later)

| Date | What was tried | Why it failed / was corrected | What I learned |
|------|----------------|-------------------------------|----------------|
| 2026-12 | Threshold search of the first experiment scripts used quantiles 1%-99% only | The smallest possible alert rate was 1% of rows (positives are 0.2%), and "never alert" was not an option; models looked worse than doing nothing | Search ALL thresholds and include "never alert" (`cost_curve` in `src/cv_utils.py`) |
| 2026-12 | Single validation set to select thresholds | Only 29 failing drives: unstable | Switched to 5-fold CV by drive on dev (D13) |
| 2026-12 | `baseline_most_frequent` in the first script | It predicted "all positive" (cost 223,968), not the majority class | Correct baseline = never alert (EXP-01) |
| 2026-12 | Test set evaluated twice (KNN, then the saved Logistic artifact) | The brief requires one single use; the test set is no longer a clean selection-free estimate | Report this honestly; all choices from now on use CV on dev only |
| 2026-12 | Assumed there were no missing values | 13 rows (2 drives, all positives) have all SMART values missing, e.g. drive ZL00565K for 12 days | Median imputation inside the pipeline; limitation: a drive that stops reporting can fail silently |
| 2026-12 | Created `exp3_knn.py` by pasting a long command | The file came out EMPTY (0 lines), so the script ended instantly and an earlier run looked like a 46-minute hang; I blamed KNN speed wrongly | Always check `wc -l` after creating a file; KNN itself takes about 50 s per (K, seed) |
