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
| D1 | TODO | Split by drive (serial_number), not by row | Rows of one drive are almost identical, row split leaks information |
| D2 | TODO | Label = fails within next 30 days | TODO |
| D3 | TODO | Drop rows whose label is unknown (last 30 days of the window, drive not failed) | Right-censoring: we cannot know their outcome |
| D4 | TODO | One drive model only: TODO | TODO |
| D5 | 42 | Fixed seed in src/config.py | Reproducibility |

## 2. Data log

| Date | What I did | What I found | Action taken |
|------|------------|--------------|--------------|
| TODO | Downloaded quarter TODO | rows: TODO, failures: TODO | TODO |
| TODO | Missing values check | TODO | TODO |
| TODO | Outliers check | TODO | TODO |
| TODO | Class balance | positive rate: TODO | TODO |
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
| EXP-06 | Robustness: missing values, noise, distribution shift | TODO |
| EXP-07 | From-scratch KNN vs scikit-learn (same predictions) | TODO |

## 5. Experiment entries

(Add entries here, newest at the bottom.)

## 6. Failed or abandoned attempts

Keep a short line for each failure. These are graded as evidence of method.

| Date | What I tried | Why it failed | What I learned |
|------|--------------|---------------|----------------|
| TODO | TODO | TODO | TODO |

## 7. Open questions

- TODO
