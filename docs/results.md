# Results

Run on the real competition data (`train.csv`: 171,202 rows, 8.07% default rate;
`test.csv`: 61,500 rows) with seed 42, as recorded in
[`notebooks/home_credit_solution.ipynb`](../notebooks/home_credit_solution.ipynb).

## Cross-validation

| Fold | ROC-AUC | Best iteration |
|---:|---:|---:|
| 1 | 0.7563 | 622 |
| 2 | 0.7601 | 688 |
| 3 | 0.7651 | 912 |
| 4 | 0.7559 | 483 |
| 5 | 0.7603 | 520 |
| **Out-of-fold** | **0.7595** | |

The spread across folds is under 0.01 AUC, so the local estimate is stable enough to
compare ideas against, which matters because the public leaderboard scores only part of
the test set.

## Model inputs

- 44 features: 32 original columns (ID removed) plus 12 engineered
- 8 categorical columns passed to LightGBM as native categoricals
- No external data, no hand labelling (competition rules)

## Leaderboard

The final private-leaderboard ranking is announced at Session 14 (December 17, 2026).
This section will be updated with the final placement.
