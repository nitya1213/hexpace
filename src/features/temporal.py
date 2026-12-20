"""Calendar features derived only from the pickup timestamp."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_temporal_features(pickup: pd.Series, config: dict) -> pd.DataFrame:
    f = config["features"]
    ts = pd.to_datetime(pickup)
    out = pd.DataFrame(index=pickup.index)
    hour = ts.dt.hour
    minute_of_day = hour * 60 + ts.dt.minute
    dow = ts.dt.dayofweek

    out["pickup_hour"] = hour.astype(np.int8)
    out["pickup_dow"] = dow.astype(np.int8)
    out["minute_of_day"] = minute_of_day.astype(np.int16)
    out["hour_of_week"] = (dow * 24 + hour).astype(np.int16)
    out["is_weekend"] = (dow >= 5).astype(np.int8)

    holidays = pd.to_datetime(f["holidays"]).normalize()
    out["is_holiday"] = ts.dt.normalize().isin(holidays).astype(np.int8)

    workday = (dow < 5) & (out["is_holiday"] == 0)
    out["is_peak_morning"] = (workday & hour.isin(f["peak_hours_morning"])).astype(np.int8)
    out["is_peak_evening"] = (workday & hour.isin(f["peak_hours_evening"])).astype(np.int8)
    out["is_night"] = hour.isin([0, 1, 2, 3, 4, 5]).astype(np.int8)

    # Cyclical encodings so 23:59 and 00:00 are neighbours.
    out["time_sin"] = np.sin(2 * np.pi * minute_of_day / 1440.0)
    out["time_cos"] = np.cos(2 * np.pi * minute_of_day / 1440.0)
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    return out
