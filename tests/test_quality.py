"""!
@file tests/test_quality.py
@brief Data-quality audit: each rule flags its bad rows and label rules stay separate from input validity.

@author nitya
"""

import pandas as pd

from src.data.quality import run_quality_audit


def test_clean_fixture_passes_all_rules(config, trips):
    """!
    @brief The clean synthetic trips pass every rule: all rows are clean and input-valid.
    @param config Project configuration fixture.
    @param trips SYNTHETIC clean trips fixture.
    @return None.
    @throws AssertionError If any row is flagged.
    """
    res = run_quality_audit(trips, config)
    assert res.report["n_clean"] == len(trips)
    assert res.clean_mask.all() and res.input_valid_mask.all()


def test_each_rule_removes_its_bad_row(config, trips):
    """!
    @brief Each rule flags the row broken for it, and only input rules affect input validity.

    Breaks one row each for invalid coordinates, passenger count, zero distance, too-short and
    extreme duration, and adds one duplicate. Six rows must be removed in total, but only four
    from the input-valid set (the two duration rules use the label), and the last waterfall step
    must equal `n_clean`.
    @param config Project configuration fixture.
    @param trips SYNTHETIC clean trips fixture.
    @return None.
    @throws AssertionError If a rule's flag count or a row total differs.
    """
    bad = trips.copy()
    bad.loc[0, "pickup_latitude"] = 0.0  # invalid_coordinates
    bad.loc[1, "passenger_count"] = 0  # invalid_passenger_count
    bad.loc[2, ["dropoff_latitude", "dropoff_longitude"]] = bad.loc[2, ["pickup_latitude", "pickup_longitude"]].values
    bad.loc[3, "trip_duration"] = 20  # too_short + timestamp mismatch
    bad.loc[4, "trip_duration"] = 86_000  # extreme_duration (+ mismatch)
    bad.loc[4, "dropoff_datetime"] = bad.loc[4, "pickup_datetime"] + pd.Timedelta(seconds=86_000)
    bad = pd.concat([bad, bad.iloc[[10]]], ignore_index=True)  # duplicate (same fields)
    bad.loc[len(bad) - 1, "id"] = "dup"

    res = run_quality_audit(bad, config)
    flagged = {r["rule"]: r["flagged"] for r in res.report["rules"]}
    assert flagged["invalid_coordinates"] == 1
    assert flagged["invalid_passenger_count"] == 1
    assert flagged["degenerate_distance"] >= 1
    assert flagged["duplicate_records"] == 1
    assert flagged["extreme_duration"] == 1
    assert flagged["too_short_duration"] == 1
    assert res.report["n_clean"] == len(bad) - 6
    # Label rules must not affect input validity.
    assert res.report["n_input_valid"] == len(bad) - 4
    assert res.report["waterfall"][-1]["remaining"] == res.report["n_clean"]


def test_unlabelled_data_skips_label_rules(config, trips):
    """!
    @brief Without `trip_duration` and `dropoff_datetime`, no rule that uses the target is run.
    @param config Project configuration fixture.
    @param trips SYNTHETIC clean trips fixture.
    @return None.
    @throws AssertionError If a reported rule has `uses_target` set.
    """
    res = run_quality_audit(trips.drop(columns=["trip_duration", "dropoff_datetime"]), config)
    assert not any(r["uses_target"] for r in res.report["rules"])
