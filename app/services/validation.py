"""!
@file app/services/validation.py
@brief Strict validation of trip requests. Invalid input never reaches the model.

All fields are checked and every problem is reported at once, keyed by field name.

@author nitya
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from src.features.geo import haversine_km


@dataclass
class TripRequest:
    """!
    @brief A validated trip request.
    @par Fields
    - `pickup_lat`, `pickup_lon`: pickup coordinates (degrees, inside the NYC bounding box).
    - `dropoff_lat`, `dropoff_lon`: drop-off coordinates (degrees, inside the NYC bounding box).
    - `pickup_datetime`: pickup time (naive local time).
    - `passenger_count`: number of passengers.
    - `vendor_id`: taxi vendor, 1 or 2.
    """

    pickup_lat: float
    pickup_lon: float
    dropoff_lat: float
    dropoff_lon: float
    pickup_datetime: datetime
    passenger_count: int
    vendor_id: int

    @property
    def distance_km(self) -> float:
        """!
        @brief Great-circle (haversine) distance between pickup and drop-off.
        @return Distance in kilometres.
        @throws None.
        """
        return float(haversine_km(self.pickup_lat, self.pickup_lon, self.dropoff_lat, self.dropoff_lon))


class ValidationError(ValueError):
    """!
    @brief Raised by `validate_trip` when one or more fields are invalid.
    @par Fields
    - `errors`: dict mapping each invalid field name to a readable message.
    """

    def __init__(self, errors: dict[str, str]):
        """!
        @brief Store the field errors; the exception message joins them as `field: message; ...`.
        @param errors Field name to error message.
        @throws None.
        """
        super().__init__("; ".join(f"{k}: {v}" for k, v in errors.items()))
        self.errors = errors


def _float(payload: dict, key: str, errors: dict) -> float | None:
    """!
    @brief Read a required finite number from the payload, recording any problem in `errors`.
    @param payload Request body.
    @param key Field to read.
    @param errors Error dict; on failure `errors[key]` is set to "Required.", "Must be a number."
           or "Must be a finite number.".
    @return The value as a float, or None when it is missing, blank, not numeric, NaN or infinite.
    @throws None.
    """
    raw = payload.get(key)
    if raw is None or str(raw).strip() == "":
        errors[key] = "Required."
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        errors[key] = "Must be a number."
        return None
    if value != value or value in (float("inf"), float("-inf")):
        errors[key] = "Must be a finite number."
        return None
    return value


def _whole_number(raw: Any) -> int:
    """!
    @brief Parse a whole number; reject booleans and fractions instead of truncating them.

    Floats such as `3.0` are accepted; strings go through `int()`, so `"3"` is accepted and
    `"2.9"` is rejected.
    @param raw Value from the request body.
    @return The value as an int.
    @throws ValueError If `raw` is a boolean, a non-integer float or a string that is not an integer.
    @throws TypeError If `raw` cannot be converted with `int()` (for example None or a list).
    """
    if isinstance(raw, bool):
        raise ValueError("boolean")
    if isinstance(raw, float):
        if not raw.is_integer():
            raise ValueError("fraction")
        return int(raw)
    return int(raw)


def validate_trip(payload: dict[str, Any], config: dict) -> TripRequest:
    """!
    @brief Validate a trip request body and build a `TripRequest`.

    Checks, using the `data_quality` section of the config:
    - the four coordinates are finite numbers inside `bbox`;
    - `pickup_datetime` matches `YYYY-MM-DDTHH:MM` or `YYYY-MM-DD HH:MM`, optionally with seconds;
    - `passenger_count` (default 1) is a whole number in
      [`passenger_count_min`, `passenger_count_max`];
    - `vendor_id` (default 2) is 1 or 2;
    - when everything else is valid, pickup and drop-off are at least `min_distance_km` apart
      (reported on `dropoff_lat`).
    @param payload Request body (JSON object).
    @param config Project configuration.
    @return The validated `TripRequest`.
    @throws ValidationError If any field is invalid; `errors` lists every invalid field.
    @throws KeyError If the config lacks a required `data_quality` entry.
    """
    q = config["data_quality"]
    bbox = q["bbox"]
    errors: dict[str, str] = {}

    coords = {k: _float(payload, k, errors) for k in ("pickup_lat", "pickup_lon", "dropoff_lat", "dropoff_lon")}
    for side in ("pickup", "dropoff"):
        lat, lon = coords[f"{side}_lat"], coords[f"{side}_lon"]
        if lat is not None and not bbox["lat_min"] <= lat <= bbox["lat_max"]:
            errors[f"{side}_lat"] = f"Outside the NYC service area ({bbox['lat_min']} to {bbox['lat_max']})."
        if lon is not None and not bbox["lon_min"] <= lon <= bbox["lon_max"]:
            errors[f"{side}_lon"] = f"Outside the NYC service area ({bbox['lon_min']} to {bbox['lon_max']})."

    dt_raw = str(payload.get("pickup_datetime", "")).strip()
    pickup_dt = None
    for fmt in ("%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            pickup_dt = datetime.strptime(dt_raw, fmt)
            break
        except ValueError:
            continue
    if pickup_dt is None:
        errors["pickup_datetime"] = "Use the format YYYY-MM-DDTHH:MM."

    passengers = None
    try:
        passengers = _whole_number(payload.get("passenger_count", 1))
        if not q["passenger_count_min"] <= passengers <= q["passenger_count_max"]:
            errors["passenger_count"] = f"Must be between {q['passenger_count_min']} and {q['passenger_count_max']}."
    except (TypeError, ValueError):
        errors["passenger_count"] = "Must be a whole number."

    vendor = None
    try:
        vendor = _whole_number(payload.get("vendor_id", 2))
        if vendor not in (1, 2):
            errors["vendor_id"] = "Vendor must be 1 or 2."
    except (TypeError, ValueError):
        errors["vendor_id"] = "Vendor must be 1 or 2."

    if not errors:
        req = TripRequest(
            coords["pickup_lat"],
            coords["pickup_lon"],
            coords["dropoff_lat"],
            coords["dropoff_lon"],
            pickup_dt,
            passengers,
            vendor,
        )
        if req.distance_km < q["min_distance_km"]:
            errors["dropoff_lat"] = f"Pickup and drop-off must be at least {q['min_distance_km'] * 1000:.0f} m apart."
        else:
            return req
    raise ValidationError(errors)
