"""Loading the competition CSVs with basic sanity checks."""

from __future__ import annotations

import pandas as pd

from .config import ID_COL, TARGET, Paths


def load(paths: Paths) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (train, test, sample_submission)."""
    for p in (paths.train, paths.test, paths.sample_submission):
        if not p.exists():
            raise FileNotFoundError(
                f"{p} not found. Put the competition files in {paths.data_dir}/ "
                "(see data/README.md) or run scripts/make_synthetic_data.py."
            )

    train = pd.read_csv(paths.train)
    test = pd.read_csv(paths.test)
    sample = pd.read_csv(paths.sample_submission)

    if TARGET not in train.columns:
        raise ValueError(f"train.csv has no {TARGET} column")
    if TARGET in test.columns:
        raise ValueError(f"test.csv should not contain {TARGET}")
    missing = set(train.columns) - {TARGET} - set(test.columns)
    if missing:
        raise ValueError(f"test.csv is missing columns present in train.csv: {sorted(missing)}")
    if not train[ID_COL].is_unique or not test[ID_COL].is_unique:
        raise ValueError(f"{ID_COL} must be unique in train and test")

    return train, test, sample
