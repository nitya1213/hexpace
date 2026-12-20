"""!
@file tests/test_leakage.py
@brief Leakage audits: the static feature-list audit and the target-proxy check.

@author nitya
"""

import numpy as np
import pandas as pd

from src.features.leakage import FORBIDDEN_COLUMNS, static_audit, target_proxy_check
from src.features.pipeline import BASE_FEATURES


def test_registered_features_pass():
    """!
    @brief `static_audit` passes the registered base features plus a history feature.
    @return None.
    @throws AssertionError If the audit fails; the violations are shown.
    """
    res = static_audit(BASE_FEATURES + ["hist_route_mean_logdur"])
    assert res["passed"], res["violations"]


def test_forbidden_and_unregistered_features_fail():
    """!
    @brief `static_audit` fails on a forbidden column (`dropoff_datetime`) and an unregistered one.

    Also checks that `trip_duration` is in `FORBIDDEN_COLUMNS`.
    @return None.
    @throws AssertionError If the audit passes or a violation is not reported.
    """
    res = static_audit(["haversine_km", "dropoff_datetime", "mystery_feature"])
    assert not res["passed"]
    assert any("dropoff_datetime" in v for v in res["violations"])
    assert any("mystery_feature" in v for v in res["violations"])
    assert "trip_duration" in FORBIDDEN_COLUMNS


def test_target_proxy_detected():
    """!
    @brief `target_proxy_check` flags a column that is almost `log1p` of the target and passes pure noise.
    @return None.
    @throws AssertionError If the leaky column is not flagged or the noise column is.
    """
    rng = np.random.default_rng(0)
    y = pd.Series(rng.integers(100, 3000, 500))
    frame = pd.DataFrame({"leak": np.log1p(y) + rng.normal(0, 1e-3, 500), "noise": rng.normal(size=500)})
    res = target_proxy_check(frame, ["leak", "noise"], y)
    assert not res["passed"] and "leak" in res["suspicious"]
    assert target_proxy_check(frame, ["noise"], y)["passed"]
