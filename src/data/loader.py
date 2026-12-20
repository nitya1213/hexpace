"""Raw data loading for the Kaggle NYC Taxi Trip Duration dataset."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from src.utils.config import Config
from src.utils.logging import get_logger

logger = get_logger(__name__)

RAW_DTYPES = {
    "id": "string",
    "vendor_id": "int8",
    "passenger_count": "int8",
    "pickup_longitude": "float64",
    "pickup_latitude": "float64",
    "dropoff_longitude": "float64",
    "dropoff_latitude": "float64",
    "store_and_fwd_flag": "category",
    "trip_duration": "int32",
}

EXPECTED_TRAIN_COLUMNS = [
    "id",
    "vendor_id",
    "pickup_datetime",
    "dropoff_datetime",
    "passenger_count",
    "pickup_longitude",
    "pickup_latitude",
    "dropoff_longitude",
    "dropoff_latitude",
    "store_and_fwd_flag",
    "trip_duration",
]

KAGGLE_INSTRUCTIONS = (
    "Raw data not found at {path}.\n"
    "Download the 'NYC Taxi Trip Duration' competition files from\n"
    "  https://www.kaggle.com/competitions/nyc-taxi-trip-duration/data\n"
    "(requires a Kaggle account and accepting the competition rules), then either:\n"
    "  * place train.csv in data/raw/, or\n"
    "  * place nyc-taxi-trip-duration.zip in the project root and run `python run.py setup-data`."
)


class DatasetNotFoundError(FileNotFoundError):
    pass


def file_fingerprint(path: Path, n_bytes: int = 8_000_000) -> str:
    """Cheap content fingerprint (size + head bytes) used for artifact lineage."""
    digest = hashlib.sha256()
    digest.update(str(path.stat().st_size).encode())
    with open(path, "rb") as fh:
        digest.update(fh.read(n_bytes))
    return digest.hexdigest()[:16]


def load_raw_trips(config: Config, split: str = "train") -> pd.DataFrame:
    if split != "train":
        raise ValueError("Only the labelled train split is used; Kaggle's test.csv has no durations.")
    path = config.path("raw_train")
    if not path.exists():
        raise DatasetNotFoundError(KAGGLE_INSTRUCTIONS.format(path=path))

    df = pd.read_csv(path, dtype=RAW_DTYPES, parse_dates=["pickup_datetime", "dropoff_datetime"])
    missing = set(EXPECTED_TRAIN_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Unexpected schema, missing columns: {sorted(missing)}")

    frac = float(config.get("sample_fraction", 1.0))
    if frac < 1.0:
        df = df.sample(frac=frac, random_state=config["project"]["random_seed"])
        logger.warning("Using a %.0f%% development sample (%d rows)", frac * 100, len(df))

    logger.info("Loaded %s split: %d rows from %s", split, len(df), path.name)
    return df.sort_values("pickup_datetime").reset_index(drop=True)
