"""Strict validation of trip requests. Invalid input never reaches the model."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from src.features.geo import haversine_km


@dataclass
class TripRequest:
    pickup_lat: float
    pickup_lon: float
    dropoff_lat: float
    dropoff_lon: float
    pickup_datetime: datetime
    passenger_count: int
    vendor_id: int

    @property
    def distance_km(self) -> float:
        return float(haversine_km(self.pickup_lat, self.pickup_lon, self.dropoff_lat, self.dropoff_lon))


class ValidationError(ValueError):
    def __init__(self, errors: dict[str, str]):
        super().__init__("; ".join(f"{k}: {v}" for k, v in errors.items()))
        self.errors = errors


def _float(payload: dict, key: str, errors: dict) -> float | None:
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
    """Parse a whole number; reject booleans and fractions instead of truncating them."""
    if isinstance(raw, bool):
        raise ValueError("boolean")
    if isinstance(raw, float):
        if not raw.is_integer():
            raise ValueError("fraction")
        return int(raw)
    return int(raw)


def validate_trip(payload: dict[str, Any], config: dict) -> TripRequest:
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
