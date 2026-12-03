"""Stratified K-fold training with out-of-fold evaluation.

The public leaderboard scores only part of the test set, so a stable local AUC from
cross-validation is the number to trust. Averaging the K fold models on the test set
also gives a steadier prediction than any single model.
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .config import TrainConfig


@dataclass
class CVResult:
    oof: np.ndarray
    test_pred: np.ndarray
    fold_auc: list[float]
    best_iterations: list[int]
    importance: pd.Series
    oof_auc: float


def cross_validate(X: pd.DataFrame, y: np.ndarray, X_test: pd.DataFrame, cfg: TrainConfig = TrainConfig(), log=print) -> CVResult:
    skf = StratifiedKFold(n_splits=cfg.n_splits, shuffle=True, random_state=cfg.seed)
    oof = np.zeros(len(X))
    test_pred = np.zeros(len(X_test))
    fold_auc, best_iters = [], []
    importance = pd.Series(0.0, index=X.columns)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
        model = lgb.LGBMClassifier(**cfg.lgbm_params)
        model.fit(
            X.iloc[tr_idx],
            y[tr_idx],
            eval_set=[(X.iloc[va_idx], y[va_idx])],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(cfg.early_stopping_rounds, verbose=False), lgb.log_evaluation(0)],
        )
        oof[va_idx] = model.predict_proba(X.iloc[va_idx])[:, 1]
        test_pred += model.predict_proba(X_test)[:, 1] / cfg.n_splits
        importance += pd.Series(model.booster_.feature_importance("gain"), index=X.columns) / cfg.n_splits

        auc = roc_auc_score(y[va_idx], oof[va_idx])
        fold_auc.append(float(auc))
        best_iters.append(int(model.best_iteration_ or cfg.lgbm_params["n_estimators"]))
        log(f"fold {fold}: AUC = {auc:.4f}, best_iter = {best_iters[-1]}")

    result = CVResult(
        oof=oof,
        test_pred=test_pred,
        fold_auc=fold_auc,
        best_iterations=best_iters,
        importance=importance.sort_values(ascending=False),
        oof_auc=float(roc_auc_score(y, oof)),
    )
    log(f"OOF AUC: {result.oof_auc:.4f}")
    return result
