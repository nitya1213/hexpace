"""!
@file src/features/geo.py
@brief Vectorised geometric features and H3 indexing.

H3 cells are stored as signed `int64` (the unsigned 64-bit H3 index reinterpreted) so they
fit in ordinary pandas integer columns.

@author nitya
"""

from __future__ import annotations

from typing import Iterable

import h3.api.basic_int as h3int
import numpy as np
import pandas as pd

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1, lon1, lat2, lon2):
    """!
    @brief Great-circle (haversine) distance in kilometres.

    Works element-wise on scalars, arrays or Series (NumPy broadcasting).
    @param lat1 Latitude of the first point, in degrees.
    @param lon1 Longitude of the first point, in degrees.
    @param lat2 Latitude of the second point, in degrees.
    @param lon2 Longitude of the second point, in degrees.
    @return Distance in km, same shape as the broadcast inputs.
    @throws None.
    """
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def bearing_deg(lat1, lon1, lat2, lon2):
    """!
    @brief Initial compass bearing from point 1 to point 2, in [0, 360).

    0 is north and 90 is east. Works element-wise (NumPy broadcasting).
    @param lat1 Latitude of the start point, in degrees.
    @param lon1 Longitude of the start point, in degrees.
    @param lat2 Latitude of the end point, in degrees.
    @param lon2 Longitude of the end point, in degrees.
    @return Bearing in degrees.
    @throws None.
    """
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlon = lon2 - lon1
    x = np.sin(dlon) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    return (np.degrees(np.arctan2(x, y)) + 360.0) % 360.0


def grid_distance_km(lat1, lon1, lat2, lon2, rotation_deg: float):
    """!
    @brief L1 ("taxicab") distance on a grid rotated to align with Manhattan's avenues.

    Manhattan's street grid is rotated ~29° from true north, so the rotated L1 distance
    is a better proxy for driven distance than either haversine or naive L1. Uses a local
    equirectangular projection (111.32 km per degree, longitude scaled by the cosine of
    the mean latitude), rotates the offsets by `rotation_deg` and sums their absolute values.
    @param lat1 Pickup latitude(s), in degrees.
    @param lon1 Pickup longitude(s), in degrees.
    @param lat2 Drop-off latitude(s), in degrees.
    @param lon2 Drop-off longitude(s), in degrees.
    @param rotation_deg Grid rotation in degrees.
    @return Grid distance in km as a NumPy array (or scalar).
    @throws None.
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
    """!
    @brief Map coordinates to H3 cells (int64 representation).
    @param lat Latitudes in degrees; must support `len()`.
    @param lng Longitudes in degrees, same length as `lat`.
    @param resolution H3 resolution (0-15).
    @return `int64` array of cell indices, one per point.
    @throws Exception Errors from the `h3` library propagate for invalid coordinates or
            resolutions.
    """
    to_cell = h3int.latlng_to_cell
    return np.fromiter((to_cell(a, b, resolution) for a, b in zip(lat, lng)), dtype=np.uint64, count=len(lat)).astype(
        np.int64
    )


def parent_cells(cells: np.ndarray, resolution: int) -> np.ndarray:
    """!
    @brief Map H3 cells to their parent cells at a coarser resolution.

    Each distinct cell is converted only once, then results are broadcast back.
    @param cells `int64` H3 cell indices.
    @param resolution Target resolution, not finer than that of `cells`.
    @return `int64` array of parent cells, aligned with `cells`.
    @throws Exception Errors from the `h3` library propagate, e.g. when `resolution` is
            finer than the cells' resolution.
    """
    to_parent = h3int.cell_to_parent
    uniques, inverse = np.unique(cells, return_inverse=True)
    parents = np.fromiter(
        (to_parent(int(np.uint64(c)), resolution) for c in uniques.astype(np.uint64)),
        dtype=np.uint64,
        count=len(uniques),
    ).astype(np.int64)
    return parents[inverse]


def cell_to_str(cell: int) -> str:
    """!
    @brief Convert an `int64` H3 cell to its hexadecimal string form.
    @param cell Cell index in the signed `int64` representation.
    @return H3 index as a hexadecimal string.
    @throws None.
    """
    return h3int.int_to_str(int(np.uint64(np.int64(cell))))


def str_to_cell(cell: str) -> int:
    """!
    @brief Convert an H3 hex string to the signed `int64` representation used in frames.
    @param cell H3 hex string.
    @return Cell index as a Python `int` in `int64` range.
    @throws ValueError If `cell` is not a valid hexadecimal string.
    """
    return int(np.uint64(h3int.str_to_int(cell)).astype(np.int64))


def add_geometric_features(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """!
    @brief Compute geometry features of each trip from pickup and drop-off coordinates.

    Columns: `haversine_km`, `log_haversine_km` (`log1p`), `grid_distance_km`,
    `bearing_deg` with its `bearing_sin` / `bearing_cos` encodings, `delta_lat`,
    `delta_lon`, `center_lat`, `center_lon`, and `pickup_airport` / `dropoff_airport`
    flags (within `airport_radius_km` of any configured airport).
    @param df Trips with `pickup_latitude`, `pickup_longitude`, `dropoff_latitude` and
           `dropoff_longitude`.
    @param config Configuration with a `features` section
           (`manhattan_grid_rotation_deg`, `airport_radius_km`, `airports` mapping name to
           `[lat, lon]`).
    @return Feature frame on the same index as `df`.
    @throws KeyError If a required column or config entry is missing.
    """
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
    """!
    @brief Compute H3 cells at the finest requested resolution and derive coarser parents.

    Deriving coarser cells as parents of the finest cell keeps every resolution nested.
    @param df Trips with pickup and drop-off latitude/longitude columns.
    @param resolutions H3 resolutions to materialise (duplicates ignored).
    @return Frame on `df`'s index with columns `pickup_h3_r{res}` and `dropoff_h3_r{res}`
            for each resolution.
    @throws IndexError If `resolutions` is empty.
    """
    resolutions = sorted(set(resolutions))
    finest = resolutions[-1]
    out = pd.DataFrame(index=df.index)
    for side in ("pickup", "dropoff"):
        fine = latlng_to_cells(df[f"{side}_latitude"].to_numpy(), df[f"{side}_longitude"].to_numpy(), finest)
        out[f"{side}_h3_r{finest}"] = fine
        for res in resolutions[:-1]:
            out[f"{side}_h3_r{res}"] = parent_cells(fine, res)
    return out
