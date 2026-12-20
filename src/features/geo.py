"""Vectorised geometric features and H3 indexing."""

from __future__ import annotations

from typing import Iterable

import h3.api.basic_int as h3int
import numpy as np
import pandas as pd

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in kilometres."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def bearing_deg(lat1, lon1, lat2, lon2):
    """Initial compass bearing from point 1 to point 2, in [0, 360)."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlon = lon2 - lon1
    x = np.sin(dlon) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    return (np.degrees(np.arctan2(x, y)) + 360.0) % 360.0


def grid_distance_km(lat1, lon1, lat2, lon2, rotation_deg: float):
    """L1 ("taxicab") distance on a grid rotated to align with Manhattan's avenues.

    Manhattan's street grid is rotated ~29° from true north, so the rotated L1 distance
    is a better proxy for driven distance than either haversine or naive L1.
    """
    mean_lat = np.radians((np.asarray(lat1) + np.asarray(lat2)) / 2.0)
    km_per_deg_lat = 111.32
    dy = (np.asarray(lat2) - np.asarray(lat1)) * km_per_deg_lat
    dx = (np.asarray(lon2) - np.asarray(lon1)) * km_per_deg_lat * np.cos(mean_lat)
    theta = np.radians(rotation_deg)
    rx = dx * np.cos(theta) - dy * np.sin(theta)
    ry = dx * np.sin(theta) + dy * np.cos(theta)
    return np.abs(rx) + np.abs(ry)


def latlng_to_cells(lat: Iterable[float], lng: Iterable[float], resolution: int) -> np.ndarray:
    """Map coordinates to H3 cells (int64 representation)."""
    to_cell = h3int.latlng_to_cell
    return np.fromiter((to_cell(a, b, resolution) for a, b in zip(lat, lng)), dtype=np.uint64, count=len(lat)).astype(
        np.int64
    )


def parent_cells(cells: np.ndarray, resolution: int) -> np.ndarray:
    to_parent = h3int.cell_to_parent
    uniques, inverse = np.unique(cells, return_inverse=True)
    parents = np.fromiter(
        (to_parent(int(np.uint64(c)), resolution) for c in uniques.astype(np.uint64)),
        dtype=np.uint64,
        count=len(uniques),
    ).astype(np.int64)
    return parents[inverse]


def cell_to_str(cell: int) -> str:
    return h3int.int_to_str(int(np.uint64(np.int64(cell))))


def str_to_cell(cell: str) -> int:
    return int(np.uint64(h3int.str_to_int(cell)).astype(np.int64))


def add_geometric_features(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    f = config["features"]
    plat, plon = df["pickup_latitude"].to_numpy(), df["pickup_longitude"].to_numpy()
    dlat, dlon = df["dropoff_latitude"].to_numpy(), df["dropoff_longitude"].to_numpy()

    out = pd.DataFrame(index=df.index)
    out["haversine_km"] = haversine_km(plat, plon, dlat, dlon)
    out["log_haversine_km"] = np.log1p(out["haversine_km"])
    out["grid_distance_km"] = grid_distance_km(plat, plon, dlat, dlon, f["manhattan_grid_rotation_deg"])
    bearing = bearing_deg(plat, plon, dlat, dlon)
    out["bearing_deg"] = bearing
    out["bearing_sin"] = np.sin(np.radians(bearing))
    out["bearing_cos"] = np.cos(np.radians(bearing))
    out["delta_lat"] = dlat - plat
    out["delta_lon"] = dlon - plon
    out["center_lat"] = (plat + dlat) / 2.0
    out["center_lon"] = (plon + dlon) / 2.0

    radius = f["airport_radius_km"]
    pickup_airport = np.zeros(len(df), dtype=bool)
    dropoff_airport = np.zeros(len(df), dtype=bool)
    for name, (alat, alon) in f["airports"].items():
        p = haversine_km(plat, plon, alat, alon) < radius
        d = haversine_km(dlat, dlon, alat, alon) < radius
        pickup_airport |= p
        dropoff_airport |= d
    out["pickup_airport"] = pickup_airport.astype(np.int8)
    out["dropoff_airport"] = dropoff_airport.astype(np.int8)
    return out


def add_h3_cells(df: pd.DataFrame, resolutions: Iterable[int]) -> pd.DataFrame:
    """Compute H3 cells at the finest requested resolution and derive coarser parents."""
    resolutions = sorted(set(resolutions))
    finest = resolutions[-1]
    out = pd.DataFrame(index=df.index)
    for side in ("pickup", "dropoff"):
        fine = latlng_to_cells(df[f"{side}_latitude"].to_numpy(), df[f"{side}_longitude"].to_numpy(), finest)
        out[f"{side}_h3_r{finest}"] = fine
        for res in resolutions[:-1]:
            out[f"{side}_h3_r{res}"] = parent_cells(fine, res)
    return out
