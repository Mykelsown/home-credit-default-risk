"""Feature engineering.

Lenders reason in ratios (how large the loan is relative to income), not raw amounts,
and the EXT_SOURCE scores are the strongest single signals in this dataset, so most
features below are ratios or combinations of those scores.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DAYS_EMPLOYED_PLACEHOLDER, EXT_SOURCES


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with the engineered columns added."""
    df = df.copy()

    # 365243 means "missing", not "employed for 1,000 years".
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(DAYS_EMPLOYED_PLACEHOLDER, np.nan)

    df["AGE_YEARS"] = -df["DAYS_BIRTH"] / 365
    df["CREDIT_INCOME_RATIO"] = df["AMT_CREDIT"] / (df["AMT_INCOME_TOTAL"] + 1)
    df["ANNUITY_INCOME_RATIO"] = df["AMT_ANNUITY"] / (df["AMT_INCOME_TOTAL"] + 1)
    df["CREDIT_ANNUITY_RATIO"] = df["AMT_CREDIT"] / (df["AMT_ANNUITY"] + 1)
    df["GOODS_CREDIT_RATIO"] = df["AMT_GOODS_PRICE"] / (df["AMT_CREDIT"] + 1)
    df["EMPLOYED_BIRTH_RATIO"] = df["DAYS_EMPLOYED"] / df["DAYS_BIRTH"]
    df["INCOME_PER_PERSON"] = df["AMT_INCOME_TOTAL"] / df["CNT_FAM_MEMBERS"].clip(lower=1)

    ext = df[EXT_SOURCES]
    df["EXT_MEAN"] = ext.mean(axis=1)
    df["EXT_MIN"] = ext.min(axis=1)
    df["EXT_MAX"] = ext.max(axis=1)
    df["EXT_PROD"] = ext.prod(axis=1, min_count=1)
    df["EXT_WEIGHTED"] = df["EXT_SOURCE_1"] * 2 + df["EXT_SOURCE_2"] * 3 + df["EXT_SOURCE_3"] * 4
    return df


ENGINEERED = [
    "AGE_YEARS",
    "CREDIT_INCOME_RATIO",
    "ANNUITY_INCOME_RATIO",
    "CREDIT_ANNUITY_RATIO",
    "GOODS_CREDIT_RATIO",
    "EMPLOYED_BIRTH_RATIO",
    "INCOME_PER_PERSON",
    "EXT_MEAN",
    "EXT_MIN",
    "EXT_MAX",
    "EXT_PROD",
    "EXT_WEIGHTED",
]
