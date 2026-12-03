import json

import numpy as np
import pandas as pd
import pytest

from homecredit.__main__ import main
from homecredit.config import TrainConfig
from homecredit.features import build_matrices
from homecredit.submission import make_submission
from homecredit.train import cross_validate


def fast_config():
    cfg = TrainConfig(n_splits=3, early_stopping_rounds=20)
    cfg.lgbm_params.update(n_estimators=200, learning_rate=0.1)
    return cfg


def test_cross_validate_produces_valid_probabilities(frames):
    train, test, _ = frames
    X, X_test, y, _ = build_matrices(train, test)
    res = cross_validate(X, y, X_test, fast_config(), log=lambda *_: None)
    assert res.oof.shape == (len(X),) and res.test_pred.shape == (len(X_test),)
    assert ((res.test_pred >= 0) & (res.test_pred <= 1)).all()
    assert len(res.fold_auc) == 3
    assert 0.5 < res.oof_auc <= 1.0  # synthetic target has real signal


def test_submission_matches_sample_order(frames):
    _, test, sample = frames
    shuffled = sample.sample(frac=1, random_state=0)
    sub = make_submission(test["SK_ID_CURR"], np.linspace(0, 1, len(test)), shuffled)
    assert list(sub["SK_ID_CURR"]) == list(shuffled["SK_ID_CURR"])


def test_submission_rejects_missing_predictions(frames):
    _, test, sample = frames
    with pytest.raises(ValueError):
        make_submission(test["SK_ID_CURR"].iloc[:-1], np.zeros(len(test) - 1), sample)


def test_cli_end_to_end(frames, tmp_path):
    train, test, sample = frames
    data = tmp_path / "data"
    data.mkdir()
    train.to_csv(data / "train.csv", index=False)
    test.to_csv(data / "test.csv", index=False)
    sample.to_csv(data / "sample_submission.csv", index=False)

    main(["--data-dir", str(data), "--out-dir", str(tmp_path / "out"), "--folds", "3"])

    sub = pd.read_csv(tmp_path / "out" / "submission.csv")
    assert list(sub.columns) == ["SK_ID_CURR", "TARGET"] and len(sub) == len(sample)
    metrics = json.loads((tmp_path / "out" / "metrics.json").read_text())
    assert len(metrics["fold_auc"]) == 3
