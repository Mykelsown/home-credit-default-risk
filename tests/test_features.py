import numpy as np
import pandas as pd

from homecredit.features import ENGINEERED, add_features, build_matrices


def test_placeholder_days_employed_becomes_nan():
    df = pd.DataFrame({
        "DAYS_EMPLOYED": [365243, -100], "DAYS_BIRTH": [-20000, -10000],
        "AMT_CREDIT": [1.0, 1.0], "AMT_INCOME_TOTAL": [1.0, 1.0], "AMT_ANNUITY": [1.0, 1.0],
        "AMT_GOODS_PRICE": [1.0, 1.0], "CNT_FAM_MEMBERS": [1.0, 1.0],
        "EXT_SOURCE_1": [0.1, np.nan], "EXT_SOURCE_2": [0.2, np.nan], "EXT_SOURCE_3": [0.3, np.nan],
    })
    out = add_features(df)
    assert np.isnan(out.loc[0, "DAYS_EMPLOYED"])
    assert np.isnan(out.loc[0, "EMPLOYED_BIRTH_RATIO"])
    assert out.loc[1, "EMPLOYED_BIRTH_RATIO"] == -100 / -10000


def test_ext_aggregates():
    df = pd.DataFrame({
        "DAYS_EMPLOYED": [-1], "DAYS_BIRTH": [-365 * 30], "AMT_CREDIT": [100.0], "AMT_INCOME_TOTAL": [49.0],
        "AMT_ANNUITY": [9.0], "AMT_GOODS_PRICE": [90.0], "CNT_FAM_MEMBERS": [0.0],
        "EXT_SOURCE_1": [0.2], "EXT_SOURCE_2": [0.4], "EXT_SOURCE_3": [np.nan],
    })
    out = add_features(df).iloc[0]
    assert out["AGE_YEARS"] == 30
    assert out["CREDIT_INCOME_RATIO"] == 100 / 50
    assert out["INCOME_PER_PERSON"] == 49.0  # family size clipped to at least 1
    assert np.isclose(out["EXT_MEAN"], 0.3)
    assert np.isclose(out["EXT_PROD"], 0.08)
    assert out["EXT_MIN"] == 0.2 and out["EXT_MAX"] == 0.4
    assert np.isnan(out["EXT_WEIGHTED"])  # any missing score makes the weighted sum missing


def test_add_features_does_not_mutate_input(frames):
    train, _, _ = frames
    before = train.copy()
    add_features(train)
    pd.testing.assert_frame_equal(train, before)


def test_build_matrices_aligns_columns_and_categories(frames):
    train, test, _ = frames
    X, X_test, y, cat_cols = build_matrices(train, test)
    assert list(X.columns) == list(X_test.columns)
    assert "SK_ID_CURR" not in X.columns and "TARGET" not in X.columns
    assert set(ENGINEERED) <= set(X.columns)
    assert len(cat_cols) == 8
    for c in cat_cols:
        assert X[c].cat.categories.equals(X_test[c].cat.categories)
    assert len(y) == len(train)
