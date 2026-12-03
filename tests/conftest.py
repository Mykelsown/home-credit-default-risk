import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture
def frames():
    """Small synthetic train/test frames with the competition schema."""
    from make_synthetic_data import add_target, make_frame

    rng = np.random.default_rng(1)
    train = make_frame(600, 0, rng)
    train["TARGET"] = add_target(train, rng)
    test = make_frame(200, 600, rng)
    sample = pd.DataFrame({"SK_ID_CURR": test["SK_ID_CURR"], "TARGET": 0.5})
    return train, test, sample
