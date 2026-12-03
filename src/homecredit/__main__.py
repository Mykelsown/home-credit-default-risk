"""Command-line entry point.

    python -m homecredit --data-dir data --out-dir output
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from .config import ID_COL, Paths, TrainConfig
from .data import load
from .features import build_matrices
from .submission import make_submission, write_submission
from .train import cross_validate


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the Home Credit LightGBM model and write submission.csv")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("output"))
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args(argv)

    cfg = TrainConfig(n_splits=args.folds)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)

    paths = Paths(args.data_dir, args.out_dir)
    train, test, sample = load(paths)
    print(f"train {train.shape}, test {test.shape}, default rate {train['TARGET'].mean():.4f}")

    X, X_test, y, cat_cols = build_matrices(train, test)
    print(f"features: {X.shape[1]} ({len(cat_cols)} categorical)")

    result = cross_validate(X, y, X_test, cfg)

    sub = make_submission(test[ID_COL], result.test_pred, sample)
    path = write_submission(sub, paths.out_dir)
    result.importance.rename("gain").to_csv(paths.out_dir / "feature_importance.csv", header=True)
    metrics = {
        "oof_auc": result.oof_auc,
        "fold_auc": result.fold_auc,
        "best_iterations": result.best_iterations,
        "n_features": int(X.shape[1]),
    }
    (paths.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
