"""Shared fixtures.

SYNTHETIC DATA NOTICE: the frames built here are small, hand-constructed test fixtures used only to
exercise code paths and invariants. They are never used for training, evaluation or any reported
metric; the project's models are trained exclusively on the real Kaggle NYC Taxi Trip Duration data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.utils.config import load_config


@pytest.fixture(scope="session")
def config():
    return load_config()


def synthetic_trips(n: int = 200, seed: int = 0) -> pd.DataFrame:
    """SYNTHETIC test fixture: plausible Manhattan trips with consistent timestamps."""
    rng = np.random.default_rng(seed)
    pickup = pd.Timestamp("2016-03-01") + pd.to_timedelta(rng.integers(0, 30 * 24 * 3600, n), unit="s")
    duration = rng.integers(300, 2400, n)
    return pd.DataFrame(
        {
            "id": [f"id{i}" for i in range(n)],
            "vendor_id": rng.integers(1, 3, n),
            "pickup_datetime": pickup,
            "dropoff_datetime": pickup + pd.to_timedelta(duration, unit="s"),
            "passenger_count": rng.integers(1, 5, n),
            "pickup_longitude": rng.uniform(-74.01, -73.95, n),
            "pickup_latitude": rng.uniform(40.71, 40.80, n),
            "dropoff_longitude": rng.uniform(-74.01, -73.95, n),
            "dropoff_latitude": rng.uniform(40.71, 40.80, n),
            "store_and_fwd_flag": "N",
            "trip_duration": duration,
        }
    )


@pytest.fixture
def trips():
    return synthetic_trips()
