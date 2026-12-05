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
  - Assumed cost ratio: FN = 10 x FP (to be justified and tested in the report).

## 2. Dataset

- **Source:** Backblaze Drive Stats, daily SMART readings of real drives.
  https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data
- **Quarter(s) used:** TODO
- **Drive model used:** TODO
- **Sample size / positive rate:** TODO
- Raw files are not stored in this repository because of their size.
  See `data/data_dictionary.md` for the description of each feature.

## 3. Project structure

```
data/
  raw/                      original Backblaze files (not tracked by Git)
  processed/                cleaned sample used in the experiments
  splits/                   drive IDs of train / validation / test sets
  data_dictionary.md
src/
  config.py                 fixed random seed and shared settings
notebooks/                  exploration
app/                        Streamlit application
report/                     technical report
experiment_log.md           every experiment, including failed ones
requirements.txt
```

## 4. Setup (Linux)

```bash
git clone <REPO_URL>
cd disk-failure-predictor
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.12.

## 5. How to reproduce

TODO: fill in as the scripts are written, in this order:

1. Download the data and prepare the sample.
2. Build the split (grouped by drive).
3. Run the experiments.
4. Train and save the final model.
5. Run the app: `streamlit run app/app.py`

All random operations use the seed in `src/config.py` (`SEED = 42`).

## 6. Methodology notes

- **Leakage prevention:** rows of the same drive are highly correlated, so the
  train / validation / test split is done by drive, not by row. Preprocessing
  and feature selection are fitted on training data only. The test set is used
  once, at the end.
- **Baseline and models:** TODO
- **From-scratch implementation:** TODO (verified against scikit-learn)

## 7. Results

TODO

## 8. Limitations

TODO. Note that the app's confidence score is not a calibrated probability.

## 9. Team and contributions

| Member | Contribution |
|---|---|
| TODO | TODO |
| TODO | TODO |

## 10. AI-assistance disclosure

AI tools (Claude) were used for: project planning and explanation of concepts
(TODO: list exactly what else). All results were run, verified and are
understood by the team members.
