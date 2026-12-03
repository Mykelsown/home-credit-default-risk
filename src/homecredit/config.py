"""Paths, seed and model settings shared across the pipeline."""

from dataclasses import dataclass, field
from pathlib import Path

SEED = 42
TARGET = "TARGET"
ID_COL = "SK_ID_CURR"

# DAYS_EMPLOYED uses 365243 as a placeholder for "not employed / unknown".
DAYS_EMPLOYED_PLACEHOLDER = 365243

EXT_SOURCES = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]


@dataclass(frozen=True)
class Paths:
    data_dir: Path = Path("data")
    out_dir: Path = Path("output")

    @property
    def train(self) -> Path:
        return self.data_dir / "train.csv"

    @property
    def test(self) -> Path:
        return self.data_dir / "test.csv"

    @property
    def sample_submission(self) -> Path:
        return self.data_dir / "sample_submission.csv"


@dataclass(frozen=True)
class TrainConfig:
    n_splits: int = 5
    early_stopping_rounds: int = 200
    seed: int = SEED
    lgbm_params: dict = field(
        default_factory=lambda: dict(
            objective="binary",
            learning_rate=0.03,
            n_estimators=5000,
            num_leaves=31,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.6,
            reg_lambda=1.0,
            random_state=SEED,
            n_jobs=-1,
            verbose=-1,
        )
    )
