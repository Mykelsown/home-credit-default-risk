"""Generate synthetic CSVs with the competition schema.

The real data cannot be shared, so this script produces files with the same columns
and roughly similar value ranges. Defaults depend on the EXT_SOURCE scores and the
credit/income ratio, so the pipeline has a real (if simple) signal to learn.

    python scripts/make_synthetic_data.py --rows 20000 --out data
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CATEGORIES = {
    "NAME_CONTRACT_TYPE": ["Cash loans", "Revolving loans"],
    "CODE_GENDER": ["F", "M"],
    "NAME_INCOME_TYPE": ["Working", "Commercial associate", "Pensioner", "State servant"],
    "NAME_EDUCATION_TYPE": ["Secondary / secondary special", "Higher education", "Incomplete higher"],
    "NAME_FAMILY_STATUS": ["Married", "Single / not married", "Civil marriage", "Widow"],
    "NAME_HOUSING_TYPE": ["House / apartment", "With parents", "Rented apartment"],
    "OCCUPATION_TYPE": ["Laborers", "Core staff", "Sales staff", "Managers", "Drivers", None],
    "ORGANIZATION_TYPE": ["Business Entity Type 3", "School", "Self-employed", "Government", "XNA"],
}


def make_frame(n: int, start_id: int, rng: np.random.Generator) -> pd.DataFrame:
    income = rng.lognormal(11.9, 0.5, n).round(1)
    credit = (income * rng.uniform(1, 6, n)).round(1)
    annuity = (credit / rng.uniform(10, 30, n)).round(1)
    pensioner = rng.random(n) < 0.18

    df = pd.DataFrame({
        "SK_ID_CURR": np.arange(start_id, start_id + n),
        **{c: rng.choice([v for v in vals], n) for c, vals in CATEGORIES.items()},
        "CNT_CHILDREN": rng.poisson(0.4, n),
        "AMT_INCOME_TOTAL": income,
        "AMT_CREDIT": credit,
        "AMT_ANNUITY": annuity,
        "AMT_GOODS_PRICE": (credit * rng.uniform(0.8, 1.0, n)).round(1),
        "REGION_POPULATION_RELATIVE": rng.uniform(0.001, 0.07, n).round(6),
        "DAYS_BIRTH": -rng.integers(21 * 365, 69 * 365, n),
        "DAYS_EMPLOYED": np.where(pensioner, 365243, -rng.integers(0, 40 * 365, n)),
        "DAYS_REGISTRATION": -rng.integers(0, 20000, n).astype(float),
        "DAYS_ID_PUBLISH": -rng.integers(0, 7000, n),
        "OWN_CAR_AGE": np.where(rng.random(n) < 0.66, np.nan, rng.integers(0, 30, n)),
        "FLAG_MOBIL": 1,
        "FLAG_EMP_PHONE": (~pensioner).astype(int),
        "FLAG_WORK_PHONE": rng.integers(0, 2, n),
        "CNT_FAM_MEMBERS": (rng.poisson(1.2, n) + 1).astype(float),
        "REGION_RATING_CLIENT": rng.choice([1, 2, 3], n, p=[0.1, 0.75, 0.15]),
        "EXT_SOURCE_1": np.where(rng.random(n) < 0.56, np.nan, rng.beta(5, 5, n)),
        "EXT_SOURCE_2": np.where(rng.random(n) < 0.01, np.nan, rng.beta(4, 3, n)),
        "EXT_SOURCE_3": np.where(rng.random(n) < 0.2, np.nan, rng.beta(4, 3, n)),
        "DAYS_LAST_PHONE_CHANGE": -rng.integers(0, 4000, n).astype(float),
        "AMT_REQ_CREDIT_BUREAU_HOUR": np.where(rng.random(n) < 0.13, np.nan, 0.0),
        "AMT_REQ_CREDIT_BUREAU_MON": np.where(rng.random(n) < 0.13, np.nan, rng.poisson(0.3, n)),
        "AMT_REQ_CREDIT_BUREAU_QRT": np.where(rng.random(n) < 0.13, np.nan, rng.poisson(0.3, n)),
        "AMT_REQ_CREDIT_BUREAU_YEAR": np.where(rng.random(n) < 0.13, np.nan, rng.poisson(1.9, n)),
    })
    return df


def add_target(df: pd.DataFrame, rng: np.random.Generator) -> pd.Series:
    ext = df[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]].mean(axis=1).fillna(0.5)
    ratio = df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"]
    logit = -2.4 - 4.0 * (ext - 0.5) + 0.15 * (ratio - 3) + rng.normal(0, 0.8, len(df))
    return (rng.random(len(df)) < 1 / (1 + np.exp(-logit))).astype(int)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=20000, help="training rows; test gets about a third of this")
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    train = make_frame(args.rows, 0, rng)
    train["TARGET"] = add_target(train, rng)
    test = make_frame(args.rows // 3, args.rows, rng)

    args.out.mkdir(parents=True, exist_ok=True)
    train.to_csv(args.out / "train.csv", index=False)
    test.to_csv(args.out / "test.csv", index=False)
    pd.DataFrame({"SK_ID_CURR": test["SK_ID_CURR"], "TARGET": 0.5}).to_csv(args.out / "sample_submission.csv", index=False)
    print(f"wrote {len(train)} train and {len(test)} test rows to {args.out}/ (default rate {train['TARGET'].mean():.3f})")


if __name__ == "__main__":
    main()
