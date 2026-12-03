# Approach

## 1. Understand the metric

Only about 8 in 100 applicants default, so a model that predicts "nobody defaults" is
about 92% accurate and useless. The competition uses **ROC-AUC**, which scores how well
defaulters are ranked above repayers. That has two consequences:

- submit **probabilities** (`predict_proba`), never hard 0/1 labels, which tie every row
  and collapse AUC to 0.5;
- judge every change by cross-validated AUC, not accuracy.

## 2. Model choice: LightGBM

Gradient-boosted trees are the standard strong baseline for tabular data. LightGBM in
particular handles missing values and categorical columns natively, so preprocessing
stays minimal and nothing is imputed in a way that leaks information.

## 3. Features

| Feature | Why |
|---|---|
| `DAYS_EMPLOYED` placeholder → NaN | 365243 days is a "not employed" code, not a real tenure |
| `AGE_YEARS` | readable version of `DAYS_BIRTH` |
| `CREDIT_INCOME_RATIO`, `ANNUITY_INCOME_RATIO` | lenders care about loan size relative to income |
| `CREDIT_ANNUITY_RATIO` | effectively the loan term |
| `GOODS_CREDIT_RATIO` | how much of the loan finances the goods vs. extras |
| `EMPLOYED_BIRTH_RATIO` | share of adult life in current employment |
| `INCOME_PER_PERSON` | income spread across the household |
| `EXT_MEAN/MIN/MAX/PROD/WEIGHTED` | the external credit scores are the strongest signals; combinations let trees use them together |

## 4. Validation

Stratified 5-fold CV with early stopping (200 rounds) on each fold. The five fold
models are averaged for the test prediction, which is steadier than any single model.

## 5. Reproducibility

Seeds are fixed (`random`, `numpy`, LightGBM `random_state`, fold shuffling), so the
same data produces the same submission.

## Ideas not yet tried

- Aggregates from the other Home Credit tables (bureau, previous applications), which
  were outside this competition's rules
- Target encoding of high-cardinality categoricals inside the CV folds
- Blending with a CatBoost or logistic-regression model
- Hyperparameter search (Optuna) on the CV score
