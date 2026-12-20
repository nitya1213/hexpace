"""Point-in-time correctness of historical features (synthetic, labelled test data only)."""

import numpy as np
import pandas as pd
import pytest

from src.features.history import HistorySpec, PointInTimeHistory, lookup_snapshot
from src.features.leakage import point_in_time_test

SPECS = [HistorySpec("zone", ("zone",), ("mean_logdur", "std_logdur", "mean_logspeed"))]


def _events(seed=0, days=40):
    """SYNTHETIC: daily completed trips for two zones with known label availability dates."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in pd.date_range("2016-01-01", periods=days):
        for zone, base in (("A", 6.0), ("B", 7.0)):
            for _ in range(5):
                rows.append(
                    {
                        "zone": zone,
                        "available_date": d,
                        "log_duration": base + rng.normal(0, 0.2),
                        "log_speed": 2.5 + rng.normal(0, 0.1),
                    }
                )
    return pd.DataFrame(rows)


def _queries(dates, zones=("A", "B")):
    return pd.DataFrame([{"zone": z, "query_date": pd.Timestamp(d)} for d in dates for z in zones])


def test_matches_manual_window_computation():
    ev = _events()
    h = PointInTimeHistory(SPECS, window_days=7, lag_days=1, smoothing_m=5).fit(ev)
    day = pd.Timestamp("2016-01-20")
    out = h.transform(_queries([day], ["A"]))
    win = ev[(ev["available_date"] > day - pd.Timedelta(days=8)) & (ev["available_date"] <= day - pd.Timedelta(days=1))]
    prior = win["log_duration"].mean()
    zone = win[win["zone"] == "A"]["log_duration"]
    expected = (zone.sum() + 5 * prior) / (len(zone) + 5)
    assert out["hist_zone_mean_logdur"].iloc[0] == pytest.approx(expected)
    assert out["hist_zone_log_n"].iloc[0] == pytest.approx(np.log1p(len(zone)))


def test_same_day_and_future_labels_are_invisible():
    ev = _events()
    day = pd.Timestamp("2016-01-20")
    base = PointInTimeHistory(SPECS).fit(ev).transform(_queries([day]))
    poisoned = ev.copy()
    poisoned.loc[poisoned["available_date"] >= day, "log_duration"] = 99.0
    after = PointInTimeHistory(SPECS).fit(poisoned).transform(_queries([day]))
    pd.testing.assert_frame_equal(base, after)


def test_no_history_gives_nan_not_future_prior():
    h = PointInTimeHistory(SPECS).fit(_events())
    out = h.transform(_queries(["2016-01-01"]))
    assert out["hist_zone_mean_logdur"].isna().all()


def test_point_in_time_audit_passes_and_detects_leaky_config():
    ev = _events()
    q = _queries(pd.date_range("2016-01-05", "2016-02-05"))
    cutoff = pd.Timestamp("2016-01-25")
    assert point_in_time_test(PointInTimeHistory(SPECS), ev, q, cutoff)["passed"]
    # lag_days=0 lets same-day labels in: the audit must catch it.
    assert not point_in_time_test(PointInTimeHistory(SPECS, lag_days=0), ev, q, cutoff)["passed"]


def test_snapshot_matches_transform_and_falls_back_for_unseen_keys():
    h = PointInTimeHistory(SPECS).fit(_events())
    snap = h.snapshot()
    req = pd.DataFrame({"zone": ["A", "Z"]})
    served = lookup_snapshot(snap, req)
    trained = h.transform(_queries([snap["as_of"]], ["A"]))
    assert served.loc[0, "hist_zone_mean_logdur"] == pytest.approx(trained["hist_zone_mean_logdur"].iloc[0])
    assert served.loc[1, "hist_zone_mean_logdur"] == pytest.approx(snap["prior"]["mean"])
    assert served.loc[1, "hist_zone_log_n"] == 0.0
