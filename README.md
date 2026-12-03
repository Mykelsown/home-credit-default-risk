# Home Credit Default Risk

**Predicting loan default probability with LightGBM: GCI World 2026 in-class competition**
(Matsuo-Iwasawa Lab, The University of Tokyo)

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.x-9ACD32)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikitlearn&logoColor=white)
![CV AUC](https://img.shields.io/badge/OOF%20ROC--AUC-0.7595-1f3a5f)

| | |
|---|---|
| **Task** | Binary classification: will a loan applicant default? |
| **Metric** | ROC-AUC (only 8.07% of applicants default, so accuracy is misleading) |
| **Data** | 171,202 training and 61,500 test applications, 33 features |
| **Model** | LightGBM, stratified 5-fold CV, fold models averaged |
| **Result** | **0.7595 out-of-fold ROC-AUC** (folds 0.7559 to 0.7651) |
| **Competition window** | October 2 to November 20, 2026 |

---

## Highlights

- **Metric-first thinking.** Predicting "nobody defaults" is about 92% accurate and
  worthless, so everything is judged on ROC-AUC and the submission contains
  probabilities, not labels.
- **Domain features.** Loan-to-income, annuity-to-income and loan-term ratios, plus
  combinations of the three external credit scores, the strongest signals in the data.
- **Data cleaning.** The `DAYS_EMPLOYED` placeholder (365243, about 1,000 years) is
  treated as missing instead of being learned as a real value.
- **Trustworthy validation.** Stratified 5-fold CV with early stopping. The fold AUCs
  are within 0.01 of each other, so the local score is a reliable guide.
- **Reproducible.** Fixed seeds everywhere. The packaged pipeline gives the same fold
  scores as the original notebook on the same data, and CI runs it on every push.

## Results

| Fold | 1 | 2 | 3 | 4 | 5 | **OOF** |
|---|---|---|---|---|---|---|
| ROC-AUC | 0.7563 | 0.7601 | 0.7651 | 0.7559 | 0.7603 | **0.7595** |

Details in [`docs/results.md`](docs/results.md). The reasoning behind each decision is
in [`docs/approach.md`](docs/approach.md).

---

## Project structure

```
home-credit-default-risk/
├── data/                      # put train.csv, test.csv, sample_submission.csv here (not committed)
├── docs/
│   ├── approach.md            # metric, model, features and validation choices
│   └── results.md             # cross-validation results
├── notebooks/
│   └── home_credit_solution.ipynb   # the original competition notebook, with outputs
├── scripts/
│   └── make_synthetic_data.py # schema-identical fake data for trying the pipeline
├── src/homecredit/
│   ├── config.py              # seed, paths, LightGBM parameters
│   ├── data.py                # loading and sanity checks
│   ├── features.py            # feature engineering, train/test matrices
│   ├── train.py               # stratified K-fold training
│   ├── submission.py          # aligned, validated submission file
│   └── __main__.py            # command-line entry point
├── tests/                     # pytest unit and end-to-end tests
├── Makefile
└── requirements.txt
```

## Setup

Requires Python 3.11 or newer.

```bash
git clone https://github.com/Mykelsown/home-credit-default-risk.git
cd home-credit-default-risk

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Getting the data

The competition files were distributed to GCI participants and are **not included**.
Put `train.csv`, `test.csv` and `sample_submission.csv` in `data/` (see
[`data/README.md`](data/README.md) for the expected shapes).

No access to the data? Generate a synthetic dataset with the same schema:

```bash
make synthetic            # or: python scripts/make_synthetic_data.py --out data
```

## Usage

### Train and create a submission

```bash
make train
# equivalent to: PYTHONPATH=src python -m homecredit --data-dir data --out-dir output
```

This prints each fold's AUC and writes:

| File | Contents |
|---|---|
| `output/submission.csv` | `SK_ID_CURR`, `TARGET` probability for every test row |
| `output/metrics.json` | OOF AUC, per-fold AUC and best iterations |
| `output/feature_importance.csv` | average gain per feature across folds |

Options: `--data-dir`, `--out-dir`, `--folds` (default 5).

### Run the notebook

```bash
jupyter notebook notebooks/home_credit_solution.ipynb
```

It reads from `../data/` locally, or mounts Google Drive when opened in Colab.

### Run the tests

```bash
make test
```

The tests cover feature correctness (including the placeholder handling and
missing-score behaviour), train/test category alignment, submission alignment and
validation, and a full end-to-end CLI run on synthetic data.

## Possible next steps

- Aggregate features from the other Home Credit tables (bureau, previous applications)
- Out-of-fold target encoding for high-cardinality categoricals
- Blend with CatBoost or a regularised logistic regression
- Bayesian hyperparameter search on the CV score

## Acknowledgements

Built as part of **GCI World 2026**, the global data science program run by the
Matsuo-Iwasawa Laboratory at the University of Tokyo. The dataset derives from Kaggle's
[Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk)
competition (2018). Course materials are not reproduced here.

## Author

**Micheal Samuel** ([@Mykelsown](https://github.com/Mykelsown)) ·
[Portfolio](https://mykelsown.netlify.app) ·
[LinkedIn](https://www.linkedin.com/in/micheal-samuel-ba602b292/)

Released under the [MIT License](LICENSE).
