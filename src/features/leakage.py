"""!
@file src/features/leakage.py
@brief Leakage audit: static lineage checks plus an empirical point-in-time test.

The audit answers three questions:

1. **Lineage** — is every model feature derived only from columns known at pickup time?
2. **Forbidden inputs** — are post-trip columns (`dropoff_datetime`, `trip_duration`,
   `store_and_fwd_flag`) or anything derived from them used directly?
3. **Point-in-time correctness** — if every label on or after day `d` is scrambled, do
   the history features for trips picked up on day `d` stay exactly the same?

A further check (`target_proxy_check`) flags single features that correlate almost
perfectly with the target.

@author nitya
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.history import PointInTimeHistory

PICKUP_TIME_COLUMNS = {
    "vendor_id",
    "passenger_count",
    "pickup_datetime",
    "pickup_latitude",
    "pickup_longitude",
    "dropoff_latitude",
    "dropoff_longitude",
}

FORBIDDEN_COLUMNS = {
    "dropoff_datetime": "Known only when the trip ends; trip_duration = dropoff - pickup.",
    "trip_duration": "The target itself.",
    "store_and_fwd_flag": "Set when the trip record is transmitted after the trip; "
    "not reliably known at pickup, so excluded conservatively.",
    "id": "Arbitrary identifier; may encode ingestion order.",
}

_GEOMETRY = {"pickup_latitude", "pickup_longitude", "dropoff_latitude", "dropoff_longitude"}

LINEAGE: dict[str, set[str]] = {
    "vendor_id": {"vendor_id"},
    "passenger_count": {"passenger_count"},
    **{c: {c} for c in _GEOMETRY},
    **{
        c: _GEOMETRY
        for c in [
            "haversine_km",
            "log_haversine_km",
            "grid_distance_km",
            "bearing_sin",
            "bearing_cos",
            "delta_lat",
            "delta_lon",
            "center_lat",
            "center_lon",
            "pickup_airport",
            "dropoff_airport",
        ]
    },
    **{
        c: {"pickup_datetime"}
        for c in [
            "pickup_hour",
            "pickup_dow",
            "minute_of_day",
            "hour_of_week",
            "is_weekend",
            "is_holiday",
            "is_peak_morning",
            "is_peak_evening",
            "is_night",
            "time_sin",
            "time_cos",
            "dow_sin",
            "dow_cos",
        ]
    },
}


def static_audit(feature_cols: list[str]) -> dict:
    """!
    @brief Check every feature's registered lineage against the pickup-time columns.

    `hist_*` features are accepted as point-in-time aggregates (their correctness is tested
    empirically by `point_in_time_test`). Any other feature must appear in `LINEAGE` with
    sources that are all in `PICKUP_TIME_COLUMNS`; unregistered features and features in
    `FORBIDDEN_COLUMNS` are reported as violations.
    @param feature_cols Model feature column names.
    @return Dict with `features` (one row per feature: sources, availability, type),
            `forbidden_columns`, `violations` (messages) and `passed`.
    @throws None.
    """
    rows, violations = [], []
    for col in feature_cols:
        if col.startswith("hist_"):
            rows.append(
                {
                    "feature": col,
                    "sources": "past completed trips (drop-off before pickup day)",
                    "available_at_pickup": True,
                    "type": "point-in-time historical aggregate",
                }
            )
            continue
        sources = LINEAGE.get(col)
        if sources is None:
            violations.append(f"{col}: no registered lineage")
            rows.append({"feature": col, "sources": "UNREGISTERED", "available_at_pickup": False, "type": "unknown"})
            continue
        ok = sources <= PICKUP_TIME_COLUMNS
        if not ok:
            violations.append(f"{col}: depends on {sorted(sources - PICKUP_TIME_COLUMNS)}")
        rows.append(
            {"feature": col, "sources": ", ".join(sorted(sources)), "available_at_pickup": ok, "type": "request-time"}
        )
    forbidden_used = [c for c in feature_cols if c in FORBIDDEN_COLUMNS]
    violations += [f"{c}: forbidden column used directly" for c in forbidden_used]
    return {
        "features": rows,
        "forbidden_columns": FORBIDDEN_COLUMNS,
        "violations": violations,
        "passed": not violations,
    }


def point_in_time_test(
    history: PointInTimeHistory,
    events: pd.DataFrame,
    queries: pd.DataFrame,
    cutoff: pd.Timestamp,
    seed: int = 0,
) -> dict:
    """!
    @brief Scramble labels available on/after `cutoff` and verify features before it are unchanged.

    Only queries with `query_date <= cutoff` are compared: with a 1-day lag they may use
    labels up to `cutoff - 1 day`, which are left untouched. `log_duration` and
    `log_speed` of the later events are replaced with random normal values, two fresh
    histories with `history`'s settings are fitted (original and scrambled events) and
    their features are compared, including where NaNs occur.
    @param history Fitted or unfitted history; only its specs and settings are reused.
    @param events Label-bearing events (`available_date`, `log_duration`, `log_speed`
           and the spec keys).
    @param queries Query rows with the spec keys and `query_date`.
    @param cutoff First label date to scramble.
    @param seed Random seed for the scrambled values.
    @return Dict with `cutoff`, `queries_checked`, `labels_scrambled`,
            `max_abs_feature_change`, `nan_pattern_mismatches` and `passed` (no change
            above 1e-9 and identical NaN pattern).
    @throws KeyError If a required column is missing.
    """
    rng = np.random.default_rng(seed)
    cutoff = pd.Timestamp(cutoff).normalize()
    future = pd.to_datetime(events["available_date"]).dt.normalize() >= cutoff
    scrambled = events.copy()
    scrambled.loc[future, "log_duration"] = rng.normal(10, 3, future.sum())
    scrambled.loc[future, "log_speed"] = rng.normal(10, 3, future.sum())

    q = queries[pd.to_datetime(queries["query_date"]) <= cutoff]

    def fresh() -> PointInTimeHistory:
        """!
        @brief Create an unfitted history with the same specs and settings as `history`.
        @return A new `PointInTimeHistory`.
        @throws None.
        """
        return PointInTimeHistory(history.specs, history.window_days, history.lag_days, history.smoothing_m)

    original = fresh().fit(events).transform(q)
    perturbed = fresh().fit(scrambled).transform(q)
    a, b = original.to_numpy(), perturbed.to_numpy()
    nan_mismatch = int(np.sum(np.isnan(a) != np.isnan(b)))
    both = ~np.isnan(a) & ~np.isnan(b)
    max_abs_diff = float(np.max(np.abs(a[both] - b[both]))) if both.any() else 0.0
    return {
        "cutoff": str(cutoff.date()),
        "queries_checked": int(len(q)),
        "labels_scrambled": int(future.sum()),
        "max_abs_feature_change": max_abs_diff,
        "nan_pattern_mismatches": nan_mismatch,
        "passed": max_abs_diff < 1e-9 and nan_mismatch == 0,
    }


def target_proxy_check(
    frame: pd.DataFrame, feature_cols: list[str], target: pd.Series, threshold: float = 0.98
) -> dict:
    """!
    @brief Flag any single feature that is an implausibly perfect proxy for the target.

    Computes the Pearson correlation of each feature (NaN replaced by 0) with
    `log1p(target)`; constant features are skipped.
    @param frame Frame holding the feature columns.
    @param feature_cols Features to check.
    @param target Trip duration in seconds, aligned with `frame`.
    @param threshold Absolute correlation above which a feature is flagged.
    @return Dict with `threshold`, `top_abs_correlations` (the 10 strongest),
            `suspicious` (features above the threshold) and `passed`.
    @throws KeyError If a feature column is missing from `frame`.
    """
    y = np.log1p(target.to_numpy())
    corr = {}
    for col in feature_cols:
        x = frame[col].to_numpy(dtype=float)
        if np.nanstd(x) == 0:
            continue
        corr[col] = float(np.corrcoef(np.nan_to_num(x), y)[0, 1])
    suspicious = {k: v for k, v in corr.items() if abs(v) > threshold}
    top = dict(sorted(corr.items(), key=lambda kv: -abs(kv[1]))[:10])
    return {"threshold": threshold, "top_abs_correlations": top, "suspicious": suspicious, "passed": not suspicious}
