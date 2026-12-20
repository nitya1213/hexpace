"""!
@file src/features/pipeline.py
@brief End-to-end feature construction for training and for single-trip serving.

`BASE_FEATURES` lists the request-time model features; history features are added per
`HistorySpec`. `HOUR_BAND_HOURS` is the width of the time bands used by the
`pickup_zone_hourband` history.

@author nitya
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.features.geo import add_geometric_features, add_h3_cells
from src.features.history import HistorySpec, PointInTimeHistory, lookup_snapshot
from src.features.temporal import add_temporal_features

BASE_FEATURES = [
    # trip request
    "vendor_id",
    "passenger_count",
    "pickup_latitude",
    "pickup_longitude",
    "dropoff_latitude",
    "dropoff_longitude",
    # geometry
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
    # time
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

HOUR_BAND_HOURS = 3


def history_specs(cell_res: int, route_res: int) -> list[HistorySpec]:
    """!
    @brief History feature families used by the model.

    Pickup zone and drop-off zone (mean log duration and log speed), route between
    pickup and drop-off cells at the coarser route resolution (also the std of log
    duration), and pickup zone by 3-hour time band (mean log speed).
    @param cell_res H3 resolution of the zone cells.
    @param route_res H3 resolution of the route endpoints.
    @return The four `HistorySpec` objects.
    @throws None.
    """
    pc, dc = f"pickup_h3_r{cell_res}", f"dropoff_h3_r{cell_res}"
    pr, dr = f"pickup_h3_r{route_res}", f"dropoff_h3_r{route_res}"
    return [
        HistorySpec("pickup_zone", (pc,), ("mean_logdur", "mean_logspeed")),
        HistorySpec("dropoff_zone", (dc,), ("mean_logdur", "mean_logspeed")),
        HistorySpec("route", (pr, dr), ("mean_logdur", "std_logdur", "mean_logspeed")),
        HistorySpec("pickup_zone_hourband", (pc, "hour_band"), ("mean_logspeed",)),
    ]


def feature_columns(cell_res: int, route_res: int) -> list[str]:
    """!
    @brief Full ordered list of model feature columns.
    @param cell_res H3 resolution of the zone cells.
    @param route_res H3 resolution of the route endpoints.
    @return `BASE_FEATURES` followed by every history feature name.
    @throws None.
    """
    cols = list(BASE_FEATURES)
    for spec in history_specs(cell_res, route_res):
        cols += spec.feature_names()
    return cols


def build_base_frame(df: pd.DataFrame, config: dict, resolutions: list[int]) -> pd.DataFrame:
    """!
    @brief Row-level features that depend only on the trip request (pickup-time information).

    Concatenates the request columns, geometric and temporal features and H3 cells, then
    adds `hour_band` (pickup hour in `HOUR_BAND_HOURS`-hour bands) and `query_date`
    (pickup date) for the history lookups.
    @param df Trips or requests with `vendor_id`, `passenger_count`, coordinates and
           `pickup_datetime`.
    @param config Configuration with a `features` section.
    @param resolutions H3 resolutions to materialise.
    @return Feature frame on `df`'s index.
    @throws KeyError If a required column or config entry is missing.
    """
    geo = add_geometric_features(df, config)
    tmp = add_temporal_features(df["pickup_datetime"], config)
    cells = add_h3_cells(df, resolutions)
    keep = [
        "vendor_id",
        "passenger_count",
        "pickup_latitude",
        "pickup_longitude",
        "dropoff_latitude",
        "dropoff_longitude",
        "pickup_datetime",
    ]
    frame = pd.concat([df[keep], geo, tmp, cells], axis=1)
    frame["hour_band"] = (frame["pickup_hour"] // HOUR_BAND_HOURS).astype(np.int8)
    frame["query_date"] = frame["pickup_datetime"].dt.normalize()
    return frame


def history_events(base: pd.DataFrame, trips: pd.DataFrame) -> pd.DataFrame:
    """!
    @brief Label-bearing events for the feature store: one row per completed (clean) trip.

    Adds `available_date` (drop-off date), `log_duration` (`log1p` of the duration in
    seconds) and `log_speed` (log of haversine km per hour) to the base rows.
    @param base Base feature rows of the trips, aligned by index with `trips`.
    @param trips Trips with `trip_duration` and `dropoff_datetime`.
    @return `base` with the three event columns added.
    @throws KeyError If a required column is missing.
    """
    hours = trips["trip_duration"] / 3600.0
    return base.assign(
        available_date=trips["dropoff_datetime"].dt.normalize(),
        log_duration=np.log1p(trips["trip_duration"]),
        log_speed=np.log(base["haversine_km"] / hours),
    )


@dataclass
class FeatureSet:
    """!
    @brief Training features together with the fitted history that produced them.
    @par Fields
    - `frame`: base frame plus history features, one row per input row.
    - `feature_cols`: ordered model feature columns.
    - `history`: fitted `PointInTimeHistory` (used later for the serving snapshot).
    - `cell_res`: H3 resolution of the zone cells.
    - `route_res`: H3 resolution of the route endpoints.
    """

    frame: pd.DataFrame
    feature_cols: list[str]
    history: PointInTimeHistory
    cell_res: int
    route_res: int


def build_training_features(
    base: pd.DataFrame,
    clean_trips: pd.DataFrame,
    clean_mask: pd.Series,
    config: dict,
    cell_res: int,
) -> FeatureSet:
    """!
    @brief Attach point-in-time history features to every row of `base`.

    History is fitted on clean (label-validated) trips only, but queried for all rows,
    so input-valid rows excluded by label rules can still be scored for robustness checks.
    The route resolution is `cell_res - features.h3.route_resolution_offset`; window, lag
    and smoothing come from `features.history`.
    @param base Base frame (see `build_base_frame`) for all rows.
    @param clean_trips Clean trips, in the same order as the rows of `base` selected by
           `clean_mask`.
    @param clean_mask Boolean mask over `base` rows marking the clean trips.
    @param config Configuration with a `features` section.
    @param cell_res H3 resolution of the zone cells.
    @return A `FeatureSet` with the combined frame, feature columns and fitted history.
    @throws KeyError If a required column or config entry is missing.
    """
    route_res = cell_res - config["features"]["h3"]["route_resolution_offset"]
    h = config["features"]["history"]
    specs = history_specs(cell_res, route_res)
    history = PointInTimeHistory(specs, h["window_days"], h["lag_days"], h["smoothing_m"])
    events = history_events(base.loc[clean_mask.values].reset_index(drop=True), clean_trips)
    history.fit(events)
    hist_cols = sorted({k for s in specs for k in s.keys} | {"query_date"})
    hist = history.transform(base[hist_cols])
    frame = pd.concat([base, hist], axis=1)
    return FeatureSet(frame, feature_columns(cell_res, route_res), history, cell_res, route_res)


def all_resolutions(config: dict) -> list[int]:
    """!
    @brief Every H3 resolution materialised in training; coarser cells are parents of the finest.
    @param config Configuration with `features.h3.candidate_resolutions` and
           `features.h3.route_resolution_offset`.
    @return Sorted union of the candidate resolutions and their route resolutions.
    @throws KeyError If a config entry is missing.
    """
    h3cfg = config["features"]["h3"]
    cand = list(h3cfg["candidate_resolutions"])
    return sorted(set(cand) | {r - h3cfg["route_resolution_offset"] for r in cand})


def build_request_features(request: pd.DataFrame, config: dict, snapshot: dict) -> pd.DataFrame:
    """!
    @brief Features for ad-hoc requests (web app) using a frozen history snapshot.

    Uses the same resolution set as training so parent-derived cells match exactly.
    The returned frame also carries the H3 cell columns for zone/route lookups.
    @param request Trip requests with the columns `build_base_frame` needs.
    @param config Configuration with a `features` section.
    @param snapshot Output of `PointInTimeHistory.snapshot`.
    @return Base features plus history features, on `request`'s index.
    @throws KeyError If a required column or config entry is missing.
    """
    base = build_base_frame(request, config, all_resolutions(config))
    return pd.concat([base, lookup_snapshot(snapshot, base)], axis=1)
