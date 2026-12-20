"""!
@file tests/test_temporal.py
@brief Temporal features: cyclical time-of-day encoding and calendar flags.

@author nitya
"""

import numpy as np
import pandas as pd

from src.features.temporal import add_temporal_features


def _features(config, stamps):
    """!
    @brief Compute temporal features for a list of timestamps.
    @param config Project configuration.
    @param stamps Timestamp strings.
    @return Feature frame from `add_temporal_features`, one row per timestamp.
    @throws None.
    """
    return add_temporal_features(pd.Series(pd.to_datetime(stamps)), config)


def test_cyclical_encoding_wraps_midnight(config):
    """!
    @brief The sin/cos time encoding puts 23:59 next to 00:00, noon opposite midnight, on the unit circle.
    @param config Project configuration fixture.
    @return None.
    @throws AssertionError If the distances or the unit-circle check fail.
    """
    f = _features(config, ["2016-03-01 23:59", "2016-03-02 00:00", "2016-03-02 12:00"])
    p_late, p_mid, p_noon = f[["time_sin", "time_cos"]].to_numpy()
    assert np.linalg.norm(p_late - p_mid) < 0.01
    assert np.linalg.norm(p_mid - p_noon) > 1.9
    assert np.allclose(f["time_sin"] ** 2 + f["time_cos"] ** 2, 1.0)


def test_calendar_flags(config):
    """!
    @brief Holiday, weekend, morning-peak, night and hour-of-week values are correct on known dates.

    Uses Memorial Day 2016 (Monday 2016-05-30), the following Tuesday and a Saturday; the morning
    peak flag must be set only on the non-holiday weekday.
    @param config Project configuration fixture.
    @return None.
    @throws AssertionError If any flag or `hour_of_week` value differs.
    """
    # 2016-05-30 = Memorial Day (Mon), 2016-05-31 = Tue, 2016-06-04 = Sat.
    f = _features(config, ["2016-05-30 08:00", "2016-05-31 08:00", "2016-06-04 08:00", "2016-05-31 03:00"])
    assert f["is_holiday"].tolist() == [1, 0, 0, 0]
    assert f["is_weekend"].tolist() == [0, 0, 1, 0]
    # Peak flags only on non-holiday weekdays.
    assert f["is_peak_morning"].tolist() == [0, 1, 0, 0]
    assert f["is_night"].tolist() == [0, 0, 0, 1]
    assert f["hour_of_week"].tolist() == [8, 32, 5 * 24 + 8, 27]
