"""!
@file src/features/catalog.py
@brief Human-readable names and groups for model features (used in reports and the app).

`FEATURE_LABELS` maps each feature column to a `(label, group)` pair.

@author nitya
"""

from __future__ import annotations

FEATURE_LABELS: dict[str, tuple[str, str]] = {
    "vendor_id": ("Vendor", "Request"),
    "passenger_count": ("Passengers", "Request"),
    "pickup_latitude": ("Pickup latitude", "Location"),
    "pickup_longitude": ("Pickup longitude", "Location"),
    "dropoff_latitude": ("Drop-off latitude", "Location"),
    "dropoff_longitude": ("Drop-off longitude", "Location"),
    "haversine_km": ("Straight-line distance (km)", "Geometry"),
    "log_haversine_km": ("Straight-line distance (log)", "Geometry"),
    "grid_distance_km": ("Street-grid distance (km)", "Geometry"),
    "bearing_sin": ("Bearing (east-west)", "Geometry"),
    "bearing_cos": ("Bearing (north-south)", "Geometry"),
    "delta_lat": ("Latitude delta", "Geometry"),
    "delta_lon": ("Longitude delta", "Geometry"),
    "center_lat": ("Trip midpoint latitude", "Location"),
    "center_lon": ("Trip midpoint longitude", "Location"),
    "pickup_airport": ("Airport pickup", "Location"),
    "dropoff_airport": ("Airport drop-off", "Location"),
    "pickup_hour": ("Pickup hour", "Time"),
    "pickup_dow": ("Day of week", "Time"),
    "minute_of_day": ("Minute of day", "Time"),
    "hour_of_week": ("Hour of week", "Time"),
    "is_weekend": ("Weekend", "Time"),
    "is_holiday": ("Public holiday", "Time"),
    "is_peak_morning": ("Morning peak", "Time"),
    "is_peak_evening": ("Evening peak", "Time"),
    "is_night": ("Night (00-06)", "Time"),
    "time_sin": ("Time of day (sin)", "Time"),
    "time_cos": ("Time of day (cos)", "Time"),
    "dow_sin": ("Day of week (sin)", "Time"),
    "dow_cos": ("Day of week (cos)", "Time"),
    "hist_pickup_zone_mean_logdur": ("Pickup zone: typical duration (28d)", "History"),
    "hist_pickup_zone_mean_logspeed": ("Pickup zone: typical pace (28d)", "History"),
    "hist_pickup_zone_log_n": ("Pickup zone: trip volume (28d)", "History"),
    "hist_dropoff_zone_mean_logdur": ("Drop-off zone: typical duration (28d)", "History"),
    "hist_dropoff_zone_mean_logspeed": ("Drop-off zone: typical pace (28d)", "History"),
    "hist_dropoff_zone_log_n": ("Drop-off zone: trip volume (28d)", "History"),
    "hist_route_mean_logdur": ("Route: typical duration (28d)", "History"),
    "hist_route_std_logdur": ("Route: duration variability (28d)", "History"),
    "hist_route_mean_logspeed": ("Route: typical pace (28d)", "History"),
    "hist_route_log_n": ("Route: trip volume (28d)", "History"),
    "hist_pickup_zone_hourband_mean_logspeed": ("Pickup zone x time band: pace (28d)", "History"),
    "hist_pickup_zone_hourband_log_n": ("Pickup zone x time band: volume (28d)", "History"),
}


def label(feature: str) -> str:
    """!
    @brief Human-readable label of a feature.
    @param feature Feature column name.
    @return The registered label, or `feature` itself if it is not in `FEATURE_LABELS`.
    @throws None.
    """
    return FEATURE_LABELS.get(feature, (feature, "Other"))[0]


def group(feature: str) -> str:
    """!
    @brief Display group of a feature (e.g. `Geometry`, `Time`, `History`).
    @param feature Feature column name.
    @return The registered group, or `"Other"` if the feature is not in `FEATURE_LABELS`.
    @throws None.
    """
    return FEATURE_LABELS.get(feature, (feature, "Other"))[1]
