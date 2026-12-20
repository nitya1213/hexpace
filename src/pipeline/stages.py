"""Analytical stages that sit between modelling and the app payloads."""

from __future__ import annotations

import geopandas as gpd
import h3
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from src.features.geo import cell_to_str
from src.geospatial import clustering as C
from src.geospatial.zones import (
    borough_summary,
    cells_geodataframe,
    enrich_with_taxi_zones,
    zone_profiles,
)
from src.utils.logging import get_logger

logger = get_logger(__name__)


def name_cells(cells: np.ndarray, taxi_zones: gpd.GeoDataFrame | None) -> pd.DataFrame:
    gdf = enrich_with_taxi_zones(cells_geodataframe(np.unique(cells)), taxi_zones)
    return pd.DataFrame(gdf[["cell", "h3", "center_lat", "center_lon", "borough", "taxi_zone"]])


def zone_analysis(clean_frame: pd.DataFrame, cell_res: int, taxi_zones, config: dict, seed: int) -> dict:
    """Zone profiles -> GeoPandas enrichment -> K-Means / DBSCAN mobility regimes."""
    cc = config["clustering"]
    pcol, dcol = f"pickup_h3_r{cell_res}", f"dropoff_h3_r{cell_res}"
    profiles = zone_profiles(clean_frame, pcol, dcol)
    map_zones = profiles[profiles["trips"] >= config["reliability"]["min_trips_per_zone"]].reset_index(drop=True)
    gdf = enrich_with_taxi_zones(cells_geodataframe(map_zones["cell"].to_numpy()), taxi_zones)
    gdf = gdf.merge(map_zones, on="cell")

    clusterable = gdf["trips"] >= cc["min_trips_per_zone"]
    cz = gdf.loc[clusterable].reset_index(drop=True)
    X, Z, _ = C.prepare_matrix(cz)
    cells = cz["cell"].to_numpy()

    sweep = C.kmeans_sweep(Z, cells, cc["k_range"], cc["stability_bootstraps"], seed)
    choice = C.choose_k(sweep)
    km = KMeans(n_clusters=choice["k"], n_init=50, random_state=seed).fit(Z)
    labels = km.labels_
    names, centroid_z = C.name_clusters(X, labels)
    coherence = C.geographic_coherence(cells, labels)
    db_table, db_best = C.dbscan_sweep(Z, cc["dbscan_min_samples"])
    db_labels = db_best.get("labels", np.zeros(len(Z), dtype=int))

    cz["cluster"] = labels
    cz["cluster_name"] = [names[label] for label in labels]
    cz["dbscan_label"] = db_labels
    cz["atypical_zone"] = (db_labels == -1).astype(int)
    gdf = gdf.merge(cz[["cell", "cluster", "cluster_name", "dbscan_label", "atypical_zone"]], on="cell", how="left")
    gdf["cluster"] = gdf["cluster"].fillna(-1).astype(int)
    gdf["cluster_name"] = gdf["cluster_name"].fillna(f"Unclustered (<{cc['min_trips_per_zone']} trips)")
    gdf["atypical_zone"] = gdf["atypical_zone"].fillna(0).astype(int)

    logger.info("Clusters (k=%d): %s", choice["k"], names)
    return {
        "zones": gdf,
        "profiles": profiles,
        "sweep": sweep,
        "choice": choice,
        "names": names,
        "centroid_z": centroid_z,
        "coherence": coherence,
        "dbscan_table": db_table,
        "dbscan_best": {k: v for k, v in db_best.items() if k != "labels"},
        "boroughs": borough_summary(gdf),
        "cluster_features": X.assign(cluster=labels),
    }


def cluster_profiles(
    zone_result: dict, clean_frame: pd.DataFrame, test_pred: pd.DataFrame, cell_res: int
) -> list[dict]:
    """Per-cluster characteristics, hourly behaviour and model-error overlay."""
    gdf = zone_result["zones"]
    clustered = gdf[gdf["cluster"] >= 0]
    cell_to_cluster = dict(zip(clustered["cell"], clustered["cluster"]))
    pcol = f"pickup_h3_r{cell_res}"

    trips = clean_frame[[pcol, "pickup_hour", "haversine_km", "trip_duration"]].copy()
    trips["cluster"] = trips[pcol].map(cell_to_cluster)
    trips = trips.dropna(subset=["cluster"])
    trips["cluster"] = trips["cluster"].astype(int)
    trips["speed_kmh"] = trips["haversine_km"] / (trips["trip_duration"] / 3600)
    hourly = trips.groupby(["cluster", "pickup_hour"]).agg(trips=("speed_kmh", "size"), speed=("speed_kmh", "median"))

    tp = test_pred.assign(cluster=test_pred["pickup_zone"].map(cell_to_cluster)).dropna(subset=["cluster"])
    tp["cluster"] = tp["cluster"].astype(int)
    tp["log_err"] = np.log1p(tp["pred"]) - np.log1p(tp["y"])
    err = tp.groupby("cluster").agg(
        test_trips=("y", "size"),
        rmsle=("log_err", lambda s: float(np.sqrt(np.mean(s**2)))),
        bias_log=("log_err", "mean"),
        mae_s=("y", lambda s: float(np.mean(np.abs(tp.loc[s.index, "pred"] - s)))),
        uncertainty_ratio=("q90", lambda s: float(np.mean(s / tp.loc[s.index, "q50"]))),
        coverage_90=("q90", lambda s: float(np.mean(tp.loc[s.index, "y"] <= s))),
    )

    feats = zone_result["cluster_features"]
    cz = zone_result["centroid_z"]
    out = []
    for c, name in sorted(zone_result["names"].items()):
        members = clustered[clustered["cluster"] == c]
        h = hourly.loc[c].reindex(range(24)).fillna(0) if c in hourly.index.get_level_values(0) else None
        boroughs = (members.groupby("borough")["trips"].sum() / members["trips"].sum()).sort_values(ascending=False)
        raw_means = feats[feats["cluster"] == c].drop(columns="cluster").mean()
        out.append(
            {
                "cluster": int(c),
                "name": name,
                "zones": int(len(members)),
                "trips": int(members["trips"].sum()),
                "trip_share": float(members["trips"].sum() / clustered["trips"].sum()),
                "median_duration_s": float(np.average(members["median_duration_s"], weights=members["trips"])),
                "median_distance_km": float(np.average(members["median_distance_km"], weights=members["trips"])),
                "median_speed_kmh": float(np.average(members["median_speed_kmh"], weights=members["trips"])),
                "speed_variability": float(np.average(members["speed_variability"], weights=members["trips"])),
                "peak_share": float(np.average(members["peak_share"], weights=members["trips"])),
                "night_share": float(np.average(members["night_share"], weights=members["trips"])),
                "weekend_share": float(np.average(members["weekend_share"], weights=members["trips"])),
                "peak_slowdown": float(np.average(members["peak_slowdown"].fillna(1.0), weights=members["trips"])),
                "borough_mix": {k: float(v) for k, v in boroughs.head(4).items()},
                "centroid_z": {k: float(v) for k, v in cz.loc[c].items()},
                "centroid_raw": {k: float(v) for k, v in raw_means.items()},
                "hourly_trip_share": (h["trips"] / h["trips"].sum()).round(4).tolist() if h is not None else [],
                "hourly_median_speed_kmh": h["speed"].round(2).tolist() if h is not None else [],
                "model_error": {k: float(v) for k, v in err.loc[c].items()} if c in err.index else {},
                "top_zones": (
                    members.groupby(["taxi_zone", "borough"], as_index=False)
                    .agg(trips=("trips", "sum"), cells=("trips", "size"))
                    .nlargest(5, "trips")
                    .to_dict("records")
                ),
            }
        )
    return out


def route_observed_stats(clean_frame: pd.DataFrame, route_res: int, min_trips: int = 20) -> pd.DataFrame:
    """Empirical duration distribution per H3 route (used for 'historical observed' context)."""
    a, b = f"pickup_h3_r{route_res}", f"dropoff_h3_r{route_res}"
    g = clean_frame.groupby([a, b])["trip_duration"]
    stats = g.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).unstack()
    stats.columns = ["p10", "p25", "p50", "p75", "p90"]
    stats["n"] = g.size()
    stats = stats[stats["n"] >= min_trips].reset_index().rename(columns={a: "route_from", b: "route_to"})
    return stats


def cell_center(cell: int) -> tuple[float, float]:
    return h3.cell_to_latlng(cell_to_str(cell))
