"""!
@file src/features/temporal.py
@brief Calendar features derived only from the pickup timestamp.

@author nitya
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_temporal_features(pickup: pd.Series, config: dict) -> pd.DataFrame:
    """!
    @brief Compute calendar features from pickup timestamps.

    Produces `pickup_hour`, `pickup_dow` (Monday = 0), `minute_of_day`, `hour_of_week`,
    `is_weekend`, `is_holiday` (date in `features.holidays`), `is_peak_morning` and
    `is_peak_evening` (hour in the configured peak hours on a non-holiday weekday),
    `is_night` (hours 0-5) and sin/cos cyclical encodings of time of day and day of week.
    @param pickup Pickup timestamps (anything `pd.to_datetime` accepts).
    @param config Configuration with a `features` section (`holidays`,
           `peak_hours_morning`, `peak_hours_evening`).
    @return Feature frame on the same index as `pickup`.
    @throws KeyError If a required config entry is missing.
    """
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
