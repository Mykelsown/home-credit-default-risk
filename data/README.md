# Data

The competition data is **not** included in this repository. It was distributed to
participants of the GCI World 2026 in-class competition and is a subset of Kaggle's
[Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) application table.

Place these three files here before running the pipeline:

| File | Rows | Columns | Notes |
|---|---|---|---|
| `train.csv` | 171,202 | 34 | 33 features + `TARGET` (1 = client defaulted) |
| `test.csv` | 61,500 | 33 | same features, no `TARGET` |
| `sample_submission.csv` | 61,500 | 2 | `SK_ID_CURR`, `TARGET` |

The default rate in `train.csv` is about 8.1%, which is why the metric is ROC-AUC
rather than accuracy.

No data? Run `python scripts/make_synthetic_data.py` to generate files with the same
schema, so you can check the pipeline end to end.
