"""!
@file src/pipeline/payloads.py
@brief Pre-aggregated JSON payloads for the web application.

Everything the app displays is derived here from the real dataset and trained models; the
app itself never invents numbers. Payloads are small (aggregates, not raw trips).

@author nitya
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.features.catalog import group, label
from src.features.geo import cell_to_str
from src.geospatial.zones import to_geojson
from src.models.artifacts import ArtifactRun
from src.utils.io import records

DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


@dataclass
class PayloadContext:
    """!
    @brief Everything the payload builders need from a pipeline run, gathered in one object.
    @par Fields
    - `config`: project configuration.
    - `quality`: data-quality audit report (row counts, waterfall).
    - `frame`: full feature frame of input-valid trips.
    - `clean_frame`: clean rows of `frame`.
    - `splits`: temporal split indices.
    - `cell_res`: H3 resolution of the model features.
    - `route_res`: H3 resolution of route endpoints.
    - `zone_res`: H3 resolution of the zone analytics.
    - `model_card`: model card (version, features, metrics, models).
    - `experiments`: raw experiment results (resolution, comparison, tuning, ...).
    - `leakage`: leakage audit results.
    - `intervals`: interval metrics and conformal calibration.
    - `segments`: holdout segment reports (`by_hour`, `by_pickup_zone`, ...).
    - `routes`: per-route holdout uncertainty, least reliable first.
    - `route_names`: taxi-zone names and centres of route cells (see `name_cells`).
    - `simulation`: ETA buffer policy simulation results.
    - `zone_result`: output of `zone_analysis`.
    - `cluster_profiles`: output of `cluster_profiles`.
    - `importance`: global SHAP feature importance table.
    - `beeswarm`: SHAP beeswarm points for the app.
    - `explainer_base`: SHAP base value (log space).
    - `example_rows`: holdout feature rows of the local explanation examples.
    - `example_sv`: SHAP values of the examples.
    - `example_actual`: actual durations of the examples (seconds).
    - `example_pred`: point predictions of the examples (seconds).
    - `example_q`: quantile predictions of the examples, keyed by alpha.
    - `test_pred`: holdout prediction frame.
    - `figures`: static figure paths keyed by name.
    - `error_hist`: holdout error distribution.
    """

    config: Any
    quality: dict
    frame: pd.DataFrame
    clean_frame: pd.DataFrame
    splits: Any
    cell_res: int
    route_res: int
    zone_res: int
    model_card: dict
    experiments: dict
    leakage: dict
    intervals: dict
    segments: dict
    routes: pd.DataFrame
    route_names: pd.DataFrame
    simulation: dict
    zone_result: dict
    cluster_profiles: list
    importance: pd.DataFrame
    beeswarm: list
    explainer_base: float
    example_rows: pd.DataFrame
    example_sv: np.ndarray
    example_actual: np.ndarray
    example_pred: np.ndarray
    example_q: dict
    test_pred: pd.DataFrame
    figures: dict
    error_hist: dict


def serialize_experiments(exp: dict) -> dict:
    """!
    @brief Make the experiments dict JSON-friendly by turning its DataFrames into record lists.

    Converts `resolution.table`, every tuning `trials` table and, if present,
    `zone_resolution.table`; everything else is copied as is (shallow copy).
    @param exp Experiments dict as assembled by the training pipeline.
    @return A new dict with the tables replaced by lists of records.
    @throws KeyError If `resolution` or `tuning` is missing.
    """
    out = dict(exp)
    out["resolution"] = {**exp["resolution"], "table": records(exp["resolution"]["table"])}
    out["tuning"] = {k: {**v, "trials": records(v["trials"])} for k, v in exp["tuning"].items()}
    if "zone_resolution" in exp:
        out["zone_resolution"] = {**exp["zone_resolution"], "table": records(exp["zone_resolution"]["table"])}
    return out


# ------------------------------------------------------------------- overview
def _overview(ctx: PayloadContext) -> dict:
    """!
    @brief Build the overview page payload.

    Includes dataset statistics, headline model metrics, daily trip counts, day-of-week by hour
    heatmaps (trips, median duration, median straight-line speed), a duration histogram
    (0-90 min), the data-quality waterfall and seven computed insight cards (peak pace,
    airport share, lowest-volume day, accuracy, reliability, error hotspot, buffer simulation).
    @param ctx Pipeline run context.
    @return Overview payload dict.
    @throws KeyError If an expected metric, policy or column is missing.
    @throws StopIteration If the simulation has no uniform 90% buffer policy.
    """
    cf = ctx.clean_frame
    dur = cf["trip_duration"]
    speed = cf["haversine_km"] / (dur / 3600)
    weekday = cf["is_weekend"] == 0
    peak_speed = speed[weekday & cf["pickup_hour"].between(17, 19)].median()
    midday_speed = speed[weekday & cf["pickup_hour"].between(10, 15)].median()
    night_speed = speed[cf["pickup_hour"].between(2, 5)].median()

    airport = (cf["pickup_airport"] == 1) | (cf["dropoff_airport"] == 1)
    daily = cf.groupby(cf["pickup_datetime"].dt.normalize()).size()
    low_day = daily.idxmin()

    hw = cf.groupby(["pickup_dow", "pickup_hour"]).agg(
        trips=("trip_duration", "size"), median_duration_s=("trip_duration", "median")
    )
    hw["median_speed_kmh"] = speed.groupby([cf["pickup_dow"], cf["pickup_hour"]]).median()
    heat = {
        m: [[float(hw.loc[(d, h), m]) if (d, h) in hw.index else None for h in range(24)] for d in range(7)]
        for m in ("trips", "median_duration_s", "median_speed_kmh")
    }

    hist_counts, hist_edges = np.histogram(dur / 60, bins=45, range=(0, 90))
    t = ctx.model_card["metrics"]["test"]
    base = ctx.model_card["metrics"]["test_baseline"]
    cov90 = ctx.intervals["test_calibrated"]["quantiles"]["0.9"]["empirical_coverage"]
    by_hour = ctx.segments["by_hour"]
    worst_hour = by_hour.loc[by_hour["uncertainty_ratio"].idxmax()]
    best_hour = by_hour.loc[by_hour["uncertainty_ratio"].idxmin()]
    zones = ctx.zone_result["zones"]
    pz = ctx.segments["by_pickup_zone"].merge(
        zones[["cell", "taxi_zone", "borough"]], left_on="pickup_zone", right_on="cell", how="left"
    )
    hotspot = pz.loc[pz["rmsle"].idxmax()]
    pol = {p["policy"]: p for p in ctx.simulation["policies"]}
    p90 = pol["Quantile P90 (calibrated)"]
    uni90 = next(v for k, v in pol.items() if k.startswith("Uniform") and "90%" in k)

    pace_change = peak_speed / midday_speed - 1
    insights = [
        {
            "kicker": "Peak-hour pace",
            "headline": f"Weekday evening trips move {abs(100 * pace_change):.0f}% "
            f"{'faster' if pace_change > 0 else 'slower'} than weekday midday",
            "detail": f"Median straight-line pace {peak_speed:.1f} km/h (17-19h) vs {midday_speed:.1f} km/h "
            f"(10-15h) and {night_speed:.1f} km/h overnight (2-5h).",
        },
        {
            "kicker": "Airport demand",
            "headline": f"{100 * airport.mean():.1f}% of trips touch an airport, but {100 * dur[airport].sum() / dur.sum():.1f}% of all taxi-time",
            "detail": "JFK, LGA and EWR trips are long and high-variance, so they dominate absolute error.",
        },
        {
            "kicker": "Disruption",
            "headline": f"{low_day:%b %d, %Y} recorded {daily.min():,} trips — {100 * (1 - daily.min() / daily.median()):.0f}% below a typical day",
            "detail": "The date coincides with the January 2016 blizzard; weather is not in the dataset, "
            "so such shocks are invisible to the model.",
        },
        {
            "kicker": "Model accuracy",
            "headline": f"{100 * t['within_20pct']:.0f}% of June trips predicted within ±20%",
            "detail": f"Holdout RMSLE {t['rmsle']:.3f} vs {base['rmsle']:.3f} for a mean baseline "
            f"({100 * (1 - t['rmsle'] / base['rmsle']):.0f}% lower); median absolute error {t['medae_s'] / 60:.1f} min.",
        },
        {
            "kicker": "Reliability",
            "headline": f"Uncertainty peaks at {int(worst_hour['pickup_hour']):02d}:00 (P90/P50 = {worst_hour['uncertainty_ratio']:.2f})",
            "detail": f"Lowest at {int(best_hour['pickup_hour']):02d}:00 ({best_hour['uncertainty_ratio']:.2f}). "
            f"Calibrated P90 covers {100 * cov90:.1f}% of June trips.",
        },
        {
            "kicker": "Error hotspot",
            "headline": f"{hotspot['taxi_zone']} ({hotspot['borough']}) has the highest pickup-zone error",
            "detail": f"RMSLE {hotspot['rmsle']:.3f} over {int(hotspot['n']):,} June trips vs {t['rmsle']:.3f} overall.",
        },
        {
            "kicker": "Planning simulation",
            "headline": f"P90 quotes reach {100 * p90['on_time_rate']:.1f}% on-time with "
            f"{p90['mean_buffer_over_point_min']:.1f} min average buffer",
            "detail": f"A uniform buffer tuned for the same target gives {100 * uni90['on_time_rate']:.1f}% "
            f"with {uni90['mean_buffer_over_point_min']:.1f} min. Historical replay, not an operational result.",
        },
    ]
    q = ctx.quality
    return {
        "dataset": {
            "raw_rows": q["n_raw"],
            "input_valid_rows": q["n_input_valid"],
            "clean_rows": q["n_clean"],
            "removed_pct": q["removed_pct"],
            "start": str(cf["pickup_datetime"].min().date()),
            "end": str(cf["pickup_datetime"].max().date()),
            "mean_duration_s": float(dur.mean()),
            "median_duration_s": float(dur.median()),
            "p90_duration_s": float(dur.quantile(0.9)),
            "median_distance_km": float(cf["haversine_km"].median()),
            "total_taxi_hours": float(dur.sum() / 3600),
            "h3_cells": int(cf[f"pickup_h3_r{ctx.cell_res}"].nunique()),
        },
        "model": {
            "name": ctx.model_card["point_model"]["name"],
            "test": t,
            "baseline": base,
            "validation": ctx.model_card["metrics"]["validation"],
            "p90_coverage": cov90,
            "version": ctx.model_card["version"],
        },
        "daily_trips": {"dates": [d.strftime("%Y-%m-%d") for d in daily.index], "trips": daily.tolist()},
        "heatmap": {"days": DOW, **heat},
        "duration_hist": {"edges_min": hist_edges.tolist(), "counts": hist_counts.tolist()},
        "quality_waterfall": q["waterfall"],
        "insights": insights,
    }


# ------------------------------------------------------------------- zones
def _zones(ctx: PayloadContext) -> tuple[dict, dict]:
    """!
    @brief Build the zone map GeoJSON and the zone table payload.

    Holdout pickup-zone error statistics are merged onto the zones with a `test_` prefix.
    @param ctx Pipeline run context.
    @return `(geojson, zones)`: the GeoJSON feature collection keyed by `h3`, and a dict with
            `resolution`, `zones` (properties without geometry), `cluster_names` and `boroughs`.
    @throws KeyError If an expected column is missing.
    """
    gdf = ctx.zone_result["zones"].copy()
    err = ctx.segments["by_pickup_zone"].rename(columns={"pickup_zone": "cell"})
    err = err[["cell", "n", "rmsle", "bias_log", "mae_s", "uncertainty_ratio", "coverage_90", "interval_width_s"]]
    err = err.add_prefix("test_").rename(columns={"test_cell": "cell"})
    gdf = gdf.merge(err, on="cell", how="left")
    geo = to_geojson(gdf, "h3")
    props = gdf.drop(columns=["geometry", "cell"])
    return geo, {
        "resolution": ctx.zone_res,
        "zones": records(props),
        "cluster_names": {str(k): v for k, v in ctx.zone_result["names"].items()},
        "boroughs": records(ctx.zone_result["boroughs"]),
    }


def _routes(ctx: PayloadContext) -> dict:
    """!
    @brief Build the routes payload: the 150 busiest and the 40 least reliable routes.
    @param ctx Pipeline run context (`routes` is expected sorted least reliable first).
    @return Dict with `resolution`, `min_trips`, `busiest`, `least_reliable` and `total_routes`.
    @throws KeyError If a route endpoint is missing from `route_names`.
    """
    names = ctx.route_names.set_index("cell")
    r = ctx.routes.copy()

    def attach(df: pd.DataFrame) -> list[dict]:
        """!
        @brief Convert route rows to dicts with endpoint names, coordinates and statistics.
        @param df Route rows from `ctx.routes`.
        @return One dict per route.
        @throws KeyError If a route endpoint is missing from `route_names`.
        """
        out = []
        for row in df.itertuples(index=False):
            a, b = names.loc[row.route_from], names.loc[row.route_to]
            out.append(
                {
                    "from_h3": cell_to_str(row.route_from),
                    "to_h3": cell_to_str(row.route_to),
                    "from_zone": a.taxi_zone,
                    "to_zone": b.taxi_zone,
                    "from_borough": a.borough,
                    "to_borough": b.borough,
                    "from_lat": a.center_lat,
                    "from_lon": a.center_lon,
                    "to_lat": b.center_lat,
                    "to_lon": b.center_lon,
                    "n": int(row.n),
                    "actual_median_s": row.actual_median_s,
                    "actual_p90_s": row.actual_p90_s,
                    "q50_median_s": row.q50_median_s,
                    "q90_median_s": row.q90_median_s,
                    "uncertainty_ratio": row.uncertainty_ratio,
                    "buffer_s": row.buffer_p90_minus_p50_s,
                    "mae_s": row.mae_s,
                    "rmsle": row.rmsle,
                    "bias_log": row.bias_log,
                    "coverage_90": row.coverage_90,
                }
            )
        return out

    return {
        "resolution": ctx.route_res,
        "min_trips": ctx.config["reliability"]["min_trips_per_route"],
        "busiest": attach(r.nlargest(150, "n")),
        "least_reliable": attach(r.head(40)),
        "total_routes": int(len(r)),
    }


def _clusters(ctx: PayloadContext) -> dict:
    """!
    @brief Build the clusters payload: profiles, K-Means sweep and choice, coherence and DBSCAN results.
    @param ctx Pipeline run context.
    @return Clusters payload dict.
    @throws KeyError If an expected entry of `zone_result` is missing.
    """
    zr = ctx.zone_result
    return {
        "profiles": ctx.cluster_profiles,
        "sweep": records(zr["sweep"]),
        "choice": zr["choice"],
        "coherence": zr["coherence"],
        "dbscan": {"sweep": records(zr["dbscan_table"]), "best": zr["dbscan_best"]},
        "features": list(zr["centroid_z"].columns),
    }


def _reliability(ctx: PayloadContext) -> dict:
    """!
    @brief Build the reliability payload.

    Contains hour, weekday and distance segment tables, 7 x 24 day/hour matrices of P90/P50
    ratio, RMSLE and P90 coverage, the top 15 pickup zones by uncertainty and by error, the top
    15 dropoff zones by error, interval metrics and the buffer simulation.
    @param ctx Pipeline run context.
    @return Reliability payload dict.
    @throws KeyError If an expected segment table or column is missing.
    """
    seg = ctx.segments
    hw = seg["by_hour_weekday"]
    mat = {m: [[None] * 24 for _ in range(7)] for m in ("uncertainty_ratio", "rmsle", "coverage_90")}
    for row in hw.itertuples(index=False):
        for m in mat:
            mat[m][int(row.pickup_dow)][int(row.pickup_hour)] = float(getattr(row, m))
    zones = ctx.zone_result["zones"][["cell", "taxi_zone", "borough"]]
    pz = seg["by_pickup_zone"].merge(zones, left_on="pickup_zone", right_on="cell", how="left")
    pz["h3"] = [cell_to_str(c) for c in pz["pickup_zone"]]
    dz = seg["by_dropoff_zone"].merge(zones, left_on="dropoff_zone", right_on="cell", how="left")
    dz["h3"] = [cell_to_str(c) for c in dz["dropoff_zone"]]
    keep = [
        "h3",
        "taxi_zone",
        "borough",
        "n",
        "rmsle",
        "bias_log",
        "mae_s",
        "uncertainty_ratio",
        "coverage_90",
        "interval_width_s",
        "actual_median_s",
    ]
    return {
        "by_hour": records(seg["by_hour"]),
        "by_weekday": records(seg["by_weekday"].astype({"weekday": str})),
        "by_distance": records(seg["by_distance"].astype({"distance_band": str})),
        "hour_weekday": {"days": DOW, **mat},
        "pickup_zones_least_reliable": records(pz.nlargest(15, "uncertainty_ratio")[keep]),
        "pickup_zones_highest_error": records(pz.nlargest(15, "rmsle")[keep]),
        "dropoff_zones_highest_error": records(dz.nlargest(15, "rmsle")[keep]),
        "intervals": ctx.intervals,
        "simulation": ctx.simulation,
    }


def _model(ctx: PayloadContext) -> dict:
    """!
    @brief Build the model page payload.

    Contains the model card, serialised experiments, leakage audit, data quality, error
    distribution, a calibration table over up to 20 prediction quantile bins, SHAP importance
    (per feature and per group), beeswarm points and bias by distance band and hour.
    @param ctx Pipeline run context.
    @return Model payload dict.
    @throws KeyError If an expected entry or column is missing.
    """
    exp = serialize_experiments(ctx.experiments)
    tp = ctx.test_pred
    bins = pd.qcut(tp["pred"], 20, duplicates="drop")
    calib = tp.groupby(bins, observed=True).agg(
        pred_median_s=("pred", "median"),
        actual_median_s=("y", "median"),
        actual_p25_s=("y", lambda s: s.quantile(0.25)),
        actual_p75_s=("y", lambda s: s.quantile(0.75)),
        n=("y", "size"),
    )
    imp = ctx.importance
    groups = imp.groupby("group")["shap_share"].sum().sort_values(ascending=False)
    return {
        "card": ctx.model_card,
        "experiments": exp,
        "leakage": ctx.leakage,
        "quality": ctx.quality,
        "error_distribution": ctx.error_hist,
        "calibration": records(calib.reset_index(drop=True)),
        "importance": records(imp),
        "importance_by_group": {k: float(v) for k, v in groups.items()},
        "beeswarm": ctx.beeswarm,
        "segment_bias": {
            "by_distance": records(
                ctx.segments["by_distance"].astype({"distance_band": str})[
                    ["distance_band", "n", "bias_log", "rmsle", "median_ape_pct"]
                ]
            ),
            "by_hour": records(ctx.segments["by_hour"][["pickup_hour", "n", "bias_log", "rmsle"]]),
        },
    }


def _examples(ctx: PayloadContext, zone_lookup: dict) -> dict:
    """!
    @brief Build the local-explanation examples payload.

    For each example trip: inputs, pickup/dropoff zone names, actual and predicted duration,
    quantiles, the 14 largest SHAP contributions and the summed SHAP of all other features.
    @param ctx Pipeline run context.
    @param zone_lookup Mapping of zone cell id to `{"taxi_zone", "borough"}`; unknown cells show `—`.
    @return Dict with `base_value_log`, `base_seconds` and `examples`.
    @throws KeyError If an expected column is missing from the example rows.
    """
    rows, cols = ctx.example_rows, ctx.model_card["features"]
    out = []
    for i in range(len(rows)):
        r = rows.iloc[i]
        sv = ctx.example_sv[i]
        order = np.argsort(-np.abs(sv))
        top = [
            {
                "feature": cols[j],
                "label": label(cols[j]),
                "group": group(cols[j]),
                "value": float(r[cols[j]]),
                "shap": float(sv[j]),
            }
            for j in order[:14]
        ]
        rest = float(sv[order[14:]].sum())
        pz = zone_lookup.get(int(r[f"pickup_h3_r{ctx.zone_res}"]), {})
        dz = zone_lookup.get(int(r[f"dropoff_h3_r{ctx.zone_res}"]), {})
        out.append(
            {
                "id": i,
                "pickup_datetime": r["pickup_datetime"].strftime("%Y-%m-%d %H:%M"),
                "pickup_lat": float(r["pickup_latitude"]),
                "pickup_lon": float(r["pickup_longitude"]),
                "dropoff_lat": float(r["dropoff_latitude"]),
                "dropoff_lon": float(r["dropoff_longitude"]),
                "passenger_count": int(r["passenger_count"]),
                "vendor_id": int(r["vendor_id"]),
                "distance_km": float(r["haversine_km"]),
                "pickup_zone": pz.get("taxi_zone", "—"),
                "pickup_borough": pz.get("borough", "—"),
                "dropoff_zone": dz.get("taxi_zone", "—"),
                "dropoff_borough": dz.get("borough", "—"),
                "actual_s": float(ctx.example_actual[i]),
                "pred_s": float(ctx.example_pred[i]),
                "quantiles_s": {str(a): float(q[i]) for a, q in ctx.example_q.items()},
                "base_log": ctx.explainer_base,
                "contributions": top,
                "other_features_shap": rest,
            }
        )
    return {"base_value_log": ctx.explainer_base, "base_seconds": float(np.expm1(ctx.explainer_base)), "examples": out}


def write_app_payloads(art: ArtifactRun, ctx: PayloadContext) -> None:
    """!
    @brief Build every app payload and write it as JSON into the run's `app` artifact folder.

    Writes `overview`, `zones_geojson`, `zones`, `routes`, `clusters`, `reliability`, `model`,
    `examples` and `figures` (figure paths made relative to `artifacts/`).
    @param art Artifact run to write into.
    @param ctx Pipeline run context.
    @return None.
    @throws KeyError If an expected entry or column is missing.
    @throws OSError If a payload file cannot be written.
    """
    geo, zones = _zones(ctx)
    zone_lookup = {
        int(c): {"taxi_zone": z, "borough": b}
        for c, z, b in zip(
            ctx.zone_result["zones"]["cell"], ctx.zone_result["zones"]["taxi_zone"], ctx.zone_result["zones"]["borough"]
        )
    }
    art.save_json(_overview(ctx), "app", "overview")
    art.save_json(geo, "app", "zones_geojson")
    art.save_json(zones, "app", "zones")
    art.save_json(_routes(ctx), "app", "routes")
    art.save_json(_clusters(ctx), "app", "clusters")
    art.save_json(_reliability(ctx), "app", "reliability")
    art.save_json(_model(ctx), "app", "model")
    art.save_json(_examples(ctx, zone_lookup), "app", "examples")
    art.save_json({k: v.split("/artifacts/")[-1] for k, v in ctx.figures.items()}, "app", "figures")
