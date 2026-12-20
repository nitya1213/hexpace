"""Zone-level aggregation, H3 geometry and enrichment with official TLC taxi zones.

Heavy geometry work happens once per *zone* (a few thousand H3 cells), never per trip.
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
    """Mobility characteristics of trips *originating* in each zone.

    ``trips`` needs: cell columns, trip_duration, haversine_km, pickup_hour, is_peak_*,
    is_weekend, is_night, pickup_airport.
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
    if not path.exists():
        logger.warning("TLC taxi zones not found at %s; borough enrichment skipped", path)
        return None
    zones = gpd.read_file(path)
    return zones[["LocationID", "zone", "borough", "geometry"]]


def enrich_with_taxi_zones(cells: gpd.GeoDataFrame, taxi_zones: gpd.GeoDataFrame | None) -> gpd.GeoDataFrame:
    """Spatial join of H3 cell centroids to official TLC taxi zones (borough + zone name).

    Centroids falling in water (e.g. cells straddling the shoreline) are matched to the
    nearest zone in the projected State Plane CRS so distances are in real units.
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
    """Compact GeoJSON (rounded coordinates) for the web map."""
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
