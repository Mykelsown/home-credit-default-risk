"""Writing the submission file.

A malformed submission scores -1, so rows are aligned on SK_ID_CURR using the
sample file and checked before anything is written. Probabilities are submitted,
not 0/1 labels: AUC scores the ranking, and hard labels collapse it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import ID_COL, TARGET


def make_submission(test_ids: pd.Series, test_pred: np.ndarray, sample: pd.DataFrame) -> pd.DataFrame:
    sub = pd.DataFrame({ID_COL: np.asarray(test_ids), TARGET: test_pred})
    sub = sample[[ID_COL]].merge(sub, on=ID_COL, how="left")
    if len(sub) != len(sample):
        raise ValueError("submission row count does not match sample_submission.csv")
    if sub[TARGET].isna().any():
        raise ValueError("some test IDs have no prediction")
    if not sub[TARGET].between(0, 1).all():
        raise ValueError("predictions must be probabilities in [0, 1]")
    return sub


def write_submission(sub: pd.DataFrame, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "submission.csv"
    sub.to_csv(path, index=False)
    return path
