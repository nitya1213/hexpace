"""!
@file src/geospatial/zones.py
@brief Zone-level aggregation, H3 geometry and enrichment with official TLC taxi zones.

Heavy geometry work happens once per *zone* (a few thousand H3 cells), never per trip.

@author nitya
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import h3
import numpy as np
import pandas as pd
from shapely.geometry import Point, Polygon

from src.features.geo import cell_to_str
from src.utils.logging import get_logger

logger = get_logger(__name__)

WGS84 = "EPSG:4326"
NY_STATE_PLANE = "EPSG:2263"  # NAD83 / New York Long Island (US feet), CRS of the TLC shapefile
SQFT_PER_SQKM = 10_763_910.4


def zone_profiles(trips: pd.DataFrame, cell_col: str, dropoff_col: str) -> pd.DataFrame:
    """!
    @brief Mobility characteristics of trips *originating* in each zone.

    `trips` needs: the cell columns, `trip_duration`, `haversine_km`, `pickup_hour`,
    `is_peak_morning`, `is_peak_evening`, `is_weekend`, `is_night` and `pickup_airport`.
    Speed is straight-line distance over duration. `peak_slowdown` is weekday-midday
    (10:00-15:59) median speed divided by commute-peak median speed (> 1 means slower in peaks;
    `NaN` when either is unavailable). `dropoffs` counts trips ending in the zone.

    @param trips Trip frame.
    @param cell_col Pickup zone column to group by.
    @param dropoff_col Dropoff zone column used for `dropoffs`.
    @return One row per pickup zone with `cell`, `trips`, duration, distance and speed statistics,
            `speed_variability` (std of log speed), `peak_share`, `night_share`, `weekend_share`,
            `airport_share`, `peak_slowdown` and `dropoffs`.
    @throws KeyError If a required column is missing.
    """
    d = trips.assign(
        speed_kmh=trips["haversine_km"] / (trips["trip_duration"] / 3600.0),
        is_peak=(trips["is_peak_morning"] | trips["is_peak_evening"]).astype(int),
        is_midday=(trips["pickup_hour"].between(10, 15) & (trips["is_weekend"] == 0)).astype(int),
    )
    d["log_speed"] = np.log(d["speed_kmh"])
    g = d.groupby(cell_col)
    prof = pd.DataFrame(
        {
            "trips": g.size(),
            "median_duration_s": g["trip_duration"].median(),
            "p90_duration_s": g["trip_duration"].quantile(0.9),
            "median_distance_km": g["haversine_km"].median(),
            "median_speed_kmh": g["speed_kmh"].median(),
            "speed_variability": g["log_speed"].std(),
            "peak_share": g["is_peak"].mean(),
            "night_share": g["is_night"].mean(),
            "weekend_share": g["is_weekend"].mean(),
            "airport_share": g["pickup_airport"].mean(),
        }
    )
    peak_speed = d[d["is_peak"] == 1].groupby(cell_col)["speed_kmh"].median()
    midday_speed = d[d["is_midday"] == 1].groupby(cell_col)["speed_kmh"].median()
    # >1 means trips starting here slow down in commute peaks relative to weekday midday.
    prof["peak_slowdown"] = (midday_speed / peak_speed).reindex(prof.index)
    prof["dropoffs"] = trips.groupby(dropoff_col).size().reindex(prof.index).fillna(0).astype(int)
    prof.index.name = "cell"
    return prof.reset_index()


def cells_geodataframe(cells: pd.Series | np.ndarray) -> gpd.GeoDataFrame:
    """!
    @brief Build hexagon polygons and centroids for H3 cells.
    @param cells H3 cell ids (integer form, converted with `cell_to_str`).
    @return GeoDataFrame in WGS84 with `cell`, `h3` (string id), `center_lat`, `center_lon` and the
            hexagon `geometry`.
    @throws ValueError If a value is not a valid H3 cell (raised by `h3`).
    """
    ids = [cell_to_str(c) for c in cells]
    polys = [Polygon([(lng, lat) for lat, lng in h3.cell_to_boundary(s)]) for s in ids]
    centers = [h3.cell_to_latlng(s) for s in ids]
    return gpd.GeoDataFrame(
        {
            "cell": np.asarray(cells),
            "h3": ids,
            "center_lat": [c[0] for c in centers],
            "center_lon": [c[1] for c in centers],
        },
        geometry=polys,
        crs=WGS84,
    )


def load_taxi_zones(path: Path) -> gpd.GeoDataFrame | None:
    """!
    @brief Load the official TLC taxi-zone shapefile if it is available.
    @param path Path to the taxi-zone file.
    @return GeoDataFrame with `LocationID`, `zone`, `borough` and `geometry` (in the file's CRS),
            or `None` (with a warning) if the file does not exist.
    @throws KeyError If the file lacks one of the expected columns; read errors from geopandas propagate.
    """
    if not path.exists():
        logger.warning("TLC taxi zones not found at %s; borough enrichment skipped", path)
        return None
    zones = gpd.read_file(path)
    return zones[["LocationID", "zone", "borough", "geometry"]]


def enrich_with_taxi_zones(cells: gpd.GeoDataFrame, taxi_zones: gpd.GeoDataFrame | None) -> gpd.GeoDataFrame:
    """!
    @brief Spatial join of H3 cell centroids to official TLC taxi zones (borough + zone name).

    Centroids falling in water (e.g. cells straddling the shoreline) are matched to the
    nearest zone in the projected State Plane CRS so distances are in real units. Also adds
    `area_km2` of each hexagon. Without taxi zones, `borough` and `taxi_zone` are "Unknown" and
    no area is computed.

    @param cells Output of `cells_geodataframe`.
    @param taxi_zones Output of `load_taxi_zones`, or `None`.
    @return Copy of `cells` with `borough`, `taxi_zone` and (when zones are available) `area_km2`.
    @throws None.
    """
    out = cells.copy()
    if taxi_zones is None:
        out["borough"], out["taxi_zone"] = "Unknown", "Unknown"
        return out
    pts = gpd.GeoDataFrame(
        out[["cell"]], geometry=[Point(xy) for xy in zip(out.center_lon, out.center_lat)], crs=WGS84
    ).to_crs(taxi_zones.crs)
    joined = gpd.sjoin(pts, taxi_zones, how="left", predicate="within")
    joined = joined[~joined.index.duplicated(keep="first")]
    missing = joined["borough"].isna()
    if missing.any():
        nearest = gpd.sjoin_nearest(pts[missing], taxi_zones, how="left", distance_col="dist_ft")
        nearest = nearest[~nearest.index.duplicated(keep="first")]
        joined.loc[missing, ["borough", "zone"]] = nearest[["borough", "zone"]].to_numpy()
    out["borough"] = joined["borough"].to_numpy()
    out["taxi_zone"] = joined["zone"].to_numpy()
    out["area_km2"] = cells.to_crs(NY_STATE_PLANE).area.to_numpy() / SQFT_PER_SQKM
    return out


def borough_summary(zones: gpd.GeoDataFrame) -> pd.DataFrame:
    """!
    @brief Aggregate zone statistics per borough, weighting zone medians by trip count.
    @param zones Enriched zone frame with `borough`, `trips`, `median_duration_s`,
                 `median_speed_kmh` and `speed_variability`.
    @return One row per borough (sorted by trips, descending) with `zones`, `trips`,
            `trip_weighted_median_duration_s`, `trip_weighted_speed_kmh`,
            `trip_weighted_speed_variability` and `trip_share`.
    @throws KeyError If a required column is missing.
    """
    w = zones["trips"]
    g = zones.assign(
        w_dur=zones["median_duration_s"] * w,
        w_speed=zones["median_speed_kmh"] * w,
        w_var=zones["speed_variability"] * w,
    ).groupby("borough")
    out = pd.DataFrame(
        {
            "zones": g.size(),
            "trips": g["trips"].sum(),
            "trip_weighted_median_duration_s": g["w_dur"].sum() / g["trips"].sum(),
            "trip_weighted_speed_kmh": g["w_speed"].sum() / g["trips"].sum(),
            "trip_weighted_speed_variability": g["w_var"].sum() / g["trips"].sum(),
        }
    )
    out["trip_share"] = out["trips"] / out["trips"].sum()
    return out.sort_values("trips", ascending=False).reset_index()


def to_geojson(
    gdf: gpd.GeoDataFrame, id_col: str = "h3", properties: list[str] | None = None, precision: int = 5
) -> dict:
    """!
    @brief Compact GeoJSON (rounded coordinates) for the web map.
    @param gdf GeoDataFrame of polygons (only the exterior ring is exported).
    @param id_col Column used as each feature's `id`.
    @param properties Columns copied into each feature's `properties` (none if `None`).
    @param precision Decimal places kept for coordinates.
    @return GeoJSON `FeatureCollection` dict.
    @throws KeyError If `id_col` or a property column is missing.
    @throws AttributeError If a geometry is not a `Polygon` (no `exterior`).
    """
    features = []
    for _, row in gdf.iterrows():
        coords = [[round(x, precision), round(y, precision)] for x, y in row.geometry.exterior.coords]
        props = {p: row[p] for p in (properties or [])}
        features.append(
            {
                "type": "Feature",
                "id": row[id_col],
                "properties": props,
                "geometry": {"type": "Polygon", "coordinates": [coords]},
            }
        )
    return {"type": "FeatureCollection", "features": features}
