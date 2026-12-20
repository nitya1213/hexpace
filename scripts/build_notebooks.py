"""!
@file scripts/build_notebooks.py
@brief Generate the analysis notebooks in `notebooks/` from source.

Notebooks are generated (not hand-edited) so they stay in sync with `src/` and are reviewable
as Python. Numbers in the notebooks are computed when they are executed — never typed in.

@code
    python scripts/build_notebooks.py            # write notebooks
    python scripts/build_notebooks.py --execute  # write and execute (needs data + trained artifacts)
@endcode

@author nitya
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks"

SETUP = """\
import sys, json, warnings
from pathlib import Path
ROOT = Path.cwd().resolve()
while not (ROOT / "configs" / "config.yaml").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*matmul.*")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.utils.config import load_config
from src.models.artifacts import latest_version, load_model, load_payload

config = load_config()
ART = config.path("artifacts_dir")
VERSION = latest_version(ART)
assert VERSION, "No trained artifacts — run `python run.py pipeline` first."
payload = lambda name: load_payload(ART, VERSION, name)
card = payload("model")["card"]
print(f"Artifact {VERSION} · trained on {card['data']['source']} · sample_fraction={card['data']['sample_fraction']}")

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.figsize": (9, 4)})
pd.set_option("display.width", 160, "display.max_columns", 30, "display.float_format", "{:,.4f}".format)"""


def md(text: str):
    """!
    @brief Create a markdown notebook cell.
    @param text Markdown source; leading and trailing whitespace is stripped.
    @return An `nbformat` markdown cell.
    @throws None.
    """
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    """!
    @brief Create a code notebook cell.
    @param text Python source; leading and trailing whitespace is stripped.
    @return An `nbformat` code cell.
    @throws None.
    """
    return nbf.v4.new_code_cell(text.strip())


# --------------------------------------------------------------------------- 01
NB01 = [
    md("""
# 01 · Data quality audit

**Question:** what does the raw Kaggle NYC Taxi Trip Duration data look like, and which records should a
trip-duration model *not* learn from?

The audit in `src/data/quality.py` applies explicit, counted rules. *Input rules* only use information
available at pickup (coordinates, passengers), so they double as serving-time validation. *Label rules* use the
target and therefore are reported separately — the holdout is also scored without them.
"""),
    code(SETUP),
    code("""\
from src.data.loader import load_raw_trips
from src.data.quality import run_quality_audit

raw = load_raw_trips(config, "train")
print(f"{len(raw):,} rows · {raw['pickup_datetime'].min()} → {raw['pickup_datetime'].max()}")
raw.head()"""),
    code("""\
result = run_quality_audit(raw, config)
rules = pd.DataFrame(result.report["rules"])
rules[["rule", "uses_target", "flagged", "flagged_pct", "removed_incrementally", "description"]]"""),
    code("""\
r = result.report
print(f"Clean rows: {r['n_clean']:,} of {r['n_raw']:,} ({r['removed_pct']:.2f}% removed); "
      f"input-valid rows (label rules not applied): {r['n_input_valid']:,}")
wf = pd.DataFrame(r["waterfall"])
ax = wf.plot.barh(x="step", y="remaining", legend=False, color="#2dd4bf")
ax.set_xlim(wf["remaining"].min() * 0.995, wf["remaining"].max() * 1.001); ax.invert_yaxis()
ax.set_title("Rows remaining after each rule (x-axis truncated)"); plt.show()"""),
    md("""
## Target distribution

Trip duration is heavily right-skewed with a tail of ~24h records (meters left running). The log transform
makes the distribution close to symmetric, which motivates both the RMSLE metric and the log1p training target.
"""),
    code("""\
ts_raw, ts_clean = r["target_summary_raw"], r["target_summary_clean"]
print(pd.DataFrame({"raw": ts_raw, "clean": ts_clean}).T[["mean", "p50", "p95", "p99", "max", "skew", "log1p_skew"]])
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
result.clean["trip_duration"].clip(upper=5000).div(60).hist(bins=80, ax=axes[0], color="#38bdf8")
axes[0].set(title="Clean duration (min, clipped at 83)", xlabel="minutes")
np.log1p(result.clean["trip_duration"]).hist(bins=80, ax=axes[1], color="#2dd4bf")
axes[1].set(title="log1p(duration)", xlabel="log1p(seconds)"); plt.tight_layout(); plt.show()"""),
    code("""\
extreme = raw[raw["trip_duration"] > config["data_quality"]["max_duration_s"]]
print(f"{len(extreme):,} trips longer than 4h; share between 23h and 24h: "
      f"{extreme['trip_duration'].between(23 * 3600, 24 * 3600).mean():.1%}")"""),
    md("## Where are the trips?"),
    code("""\
s = result.clean.sample(200_000, random_state=0)
fig, ax = plt.subplots(figsize=(7, 7))
ax.scatter(s["pickup_longitude"], s["pickup_latitude"], s=0.2, alpha=0.25, color="#2dd4bf")
ax.set(xlim=(-74.05, -73.75), ylim=(40.6, 40.9), title="Pickup locations (200k sample)", aspect=1.3); plt.show()"""),
    md("""
**Takeaways**

* Filtering removes a small share of rows; most removals are degenerate distances and impossible durations, not
  wholesale data loss.
* Label rules remove label noise from training, but because they look at the target, every headline metric is
  also reported on the *input-valid* holdout.
"""),
]

# --------------------------------------------------------------------------- 02
NB02 = [
    md("""
# 02 · Feature engineering

All features must be computable **at request time**. This notebook inspects the geometric, temporal and H3
features, then demonstrates the point-in-time history features and the leakage audit.
"""),
    code(SETUP),
    code("""\
from src.data.loader import load_raw_trips
from src.data.quality import run_quality_audit
from src.features.pipeline import build_base_frame, all_resolutions

clean = run_quality_audit(load_raw_trips(config, "train"), config).clean
sample = clean.sample(150_000, random_state=0).reset_index(drop=True)
base = build_base_frame(sample, config, all_resolutions(config))
base.filter(regex="km|bearing|time_|hour|is_|airport").describe().T[["mean", "std", "min", "max"]]"""),
    md("## Distance is the dominant signal — but not the whole story"),
    code("""\
d = base.assign(log_dur=np.log1p(sample["trip_duration"]))
corr = d[["log_dur", "haversine_km", "log_haversine_km", "grid_distance_km"]].corr()["log_dur"]
print(corr.round(3))
fig, ax = plt.subplots()
ax.hexbin(d["log_haversine_km"], d["log_dur"], gridsize=70, bins="log", cmap="viridis")
ax.set(xlabel="log1p(straight-line km)", ylabel="log1p(duration s)", title="Distance vs duration"); plt.show()"""),
    code("""\
speed = d.assign(kmh=d["haversine_km"] / (sample["trip_duration"] / 3600))
hw = speed.groupby(["pickup_dow", "pickup_hour"])["kmh"].median().unstack()
fig, ax = plt.subplots(figsize=(11, 3.4))
im = ax.imshow(hw, aspect="auto", cmap="magma"); plt.colorbar(im, label="median km/h")
ax.set(yticks=range(7), yticklabels=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], xlabel="pickup hour",
       title="Median straight-line pace by hour and weekday"); plt.show()
print(f"Slowest median pace: {hw.min().min():.1f} km/h · fastest: {hw.max().max():.1f} km/h")"""),
    md("""
## H3 resolution

Coarser cells have more history per cell (stabler statistics); finer cells separate neighbourhoods better.
The pipeline chooses the resolution experimentally on May validation data.
"""),
    code("""\
res = payload("model")["experiments"]["resolution"]
print("Chosen:", res["chosen_resolution"], "·", res["rule"])
pd.DataFrame(res["table"])"""),
    md("""
## Point-in-time history features

For a trip picked up on day *d*, history uses only trips whose **drop-off** (label availability) happened on or
before *d − 1*, within a 28-day window, smoothed toward the citywide prior. The leakage audit scrambles every label
after a cutoff and checks that earlier features don't move.
"""),
    code("""\
leak = payload("model")["leakage"]
print("Static lineage passed:", leak["static"]["passed"], "| violations:", leak["static"]["violations"])
print("Point-in-time test:", {k: leak["point_in_time"][k] for k in ("cutoff", "labels_scrambled", "queries_checked", "max_abs_feature_change", "passed")})
print("Target-proxy check passed:", leak["target_proxy"]["passed"])
pd.Series(leak["target_proxy"]["top_abs_correlations"]).rename("corr with log duration").to_frame()"""),
    code("""\
from src.features.history import lookup_snapshot
snap = load_model(ART, VERSION, "history_snapshot")
print("Serving snapshot as of", snap["as_of"].date(), "· prior mean duration",
      f"{np.expm1(snap['prior']['mean']) / 60:.1f} min")
{name: len(t) for name, t in snap["tables"].items()}"""),
]

# --------------------------------------------------------------------------- 03
NB03 = [
    md("""
# 03 · Model comparison and selection

Dummy → Linear → Random Forest → XGBoost → LightGBM, compared on the same training sample, then tuned and refit.
All selection uses the **May** validation month; June is touched once at the end.
"""),
    code(SETUP),
    code("""\
exp = payload("model")["experiments"]
comp = pd.DataFrame(exp["comparison"])
comp[["model", "stage", "train_rows", "val_rmsle", "val_mae_s", "val_medae_s", "val_within_20pct", "fit_seconds"]]"""),
    code("""\
ax = comp.plot.barh(x="key", y="val_rmsle", legend=False, color=["#64748b"] * 5 + ["#38bdf8"] * 2 + ["#2dd4bf"])
ax.invert_yaxis(); ax.set(xlabel="validation RMSLE (May)", title="Model progression"); plt.show()
base, best = comp.iloc[0], comp[comp.key == "final"].iloc[0]
print(f"Final model reduces May RMSLE from {base.val_rmsle:.4f} (mean baseline) to {best.val_rmsle:.4f} "
      f"({1 - best.val_rmsle / base.val_rmsle:.0%} lower).")"""),
    md("## Target transform: raw seconds vs log1p"),
    code("""\
pd.DataFrame(exp["target_transform"])[["target", "val_rmsle", "val_mae_s", "val_rmse_s", "val_medae_s", "val_bias_s"]]"""),
    md("""
The log target wins on relative metrics (RMSLE, median error) and can lose on RMSE/MAE because it estimates
something closer to a geometric mean. For ETAs, relative error is the more meaningful target: being 5 minutes
late on a 10-minute trip is worse than on a 60-minute trip.
"""),
    md("## Random vs temporal validation"),
    code("""\
sp = pd.DataFrame(exp["split_strategy"]); print(sp.to_string(index=False))
r = sp.iloc[0]
print(f"\\nRandom split promised RMSLE {r.estimate_rmsle:.4f} but delivered {r.future_june_rmsle:.4f} on June — "
      f"an optimism gap of {r.future_june_rmsle - r.estimate_rmsle:+.4f}.")"""),
    md("## Hyperparameter search and rolling-origin backtest"),
    code("""\
for fam in ("lightgbm", "xgboost"):
    t = pd.DataFrame(exp["tuning"][fam]["trials"])
    print(fam, "best:", exp["tuning"][fam]["best_params"]); display(t.head(5))"""),
    code("""\
bt = pd.DataFrame(exp["backtest"]); display(bt)
print(f"Backtest RMSLE range: {bt.rmsle.min():.4f}–{bt.rmsle.max():.4f}")"""),
    md("## Final evaluation on the June holdout (scored once)"),
    code("""\
m = card["metrics"]
pd.DataFrame({"May validation": m["validation"], "June clean": m["test"],
              "June input-valid": m["test_input_valid"], "June mean baseline": m["test_baseline"]}).T"""),
]

# --------------------------------------------------------------------------- 04
NB04 = [
    md("""
# 04 · Travel-time reliability

Quantile models (P10/P50/P80/P90) with split-conformal calibration. Three different things are kept apart:
**prediction uncertainty** (forecast spread, known before the trip), **observed error** (known after) and
**congestion** (not measured by this dataset).
"""),
    code(SETUP),
    code("""\
rel = payload("reliability")
rows = []
for name in ("validation_raw", "validation_calibrated", "test_raw", "test_calibrated"):
    iv = rel["intervals"][name]
    rows.append({"set": name, **{f"P{int(float(q) * 100)}": v["empirical_coverage"] for q, v in iv["quantiles"].items()},
                 "P10-P90 coverage": iv["central_80"]["coverage"], "median width (min)": iv["central_80"]["median_width_s"] / 60})
pd.DataFrame(rows)"""),
    md("Raw quantile models are miscalibrated out of time; the conformal offsets fitted on May transfer to June."),
    code("""\
pd.DataFrame(rel["intervals"]["calibration"]).T"""),
    code("""\
bh = pd.DataFrame(rel["by_hour"])
fig, ax = plt.subplots()
ax.fill_between(bh.pickup_hour, bh.q50_median_s / 60, bh.q90_median_s / 60, alpha=0.2, color="#2dd4bf", label="P50→P90")
ax.plot(bh.pickup_hour, bh.actual_median_s / 60, "o", color="k", ms=3, label="observed median")
ax2 = ax.twinx(); ax2.plot(bh.pickup_hour, bh.uncertainty_ratio, ":", color="#f59e0b", label="P90/P50"); ax2.grid(False)
ax.set(xlabel="pickup hour", ylabel="minutes", title="Reliability by hour (June)"); ax.legend(loc="upper left"); plt.show()
top = bh.nlargest(3, "uncertainty_ratio")
print("Widest relative spread at hours:", top.pickup_hour.tolist(), "— ratios", top.uncertainty_ratio.round(2).tolist())"""),
    code("""\
bd = pd.DataFrame(rel["by_distance"])
display(bd[["distance_band", "n", "rmsle", "bias_log", "uncertainty_ratio", "coverage_90"]])
hi_err, hi_unc = bd.loc[bd.rmsle.idxmax()], bd.loc[bd.uncertainty_ratio.idxmax()]
most_under = bd.loc[bd.bias_log.idxmin()]
print(f"Highest relative error: {hi_err.distance_band} (RMSLE {hi_err.rmsle:.3f}); widest relative spread: "
      f"{hi_unc.distance_band} (P90/P50 {hi_unc.uncertainty_ratio:.2f}).")
print(f"Strongest under-prediction: {most_under.distance_band} (geo-mean bias {np.expm1(most_under.bias_log):+.1%}).")"""),
    md("""
Short trips tend to carry the largest *relative* error because fixed costs (lights, pickup manoeuvres) are a big
share of a short trip; long trips are where missing highway/bridge traffic information shows up as bias. Check the
printed numbers above for whether this artifact follows that pattern.
"""),
    code("""\
routes = pd.DataFrame(payload("routes")["least_reliable"])
routes[["from_zone", "to_zone", "n", "q50_median_s", "q90_median_s", "uncertainty_ratio", "coverage_90"]].head(10)"""),
    md("""
## Is forecast spread the same as error?

Across all mapped zones with enough June trips, compare each zone's mean P90/P50 (known before trips happen) with
its realised RMSLE (known after).
"""),
    code("""\
z = pd.DataFrame(payload("zones")["zones"]).query("test_n >= 100")
rho = z[["test_uncertainty_ratio", "test_rmsle"]].corr(method="spearman").iloc[0, 1]
print(f"{len(z)} zones · Spearman correlation between P90/P50 and RMSLE: {rho:.2f}")
ax = z.plot.scatter("test_uncertainty_ratio", "test_rmsle", s=np.sqrt(z.test_n), alpha=0.5, color="#38bdf8")
ax.set(xlabel="mean P90/P50 (forecast spread)", ylabel="June RMSLE (observed error)"); plt.show()"""),
]

# --------------------------------------------------------------------------- 05
NB05 = [
    md("""
# 05 · Geospatial analysis and mobility-zone clustering

Zones are H3 cells profiled by **how trips behave** there (volume, distance, pace, variability, temporal mix, peak
sensitivity) — not by raw coordinates. K-Means is chosen with silhouette, bootstrap stability, size and geographic
coherence; DBSCAN is evaluated on the same profiles. Cluster names are generated from centroids.
"""),
    code(SETUP),
    code("""\
import geopandas as gpd
zones = pd.DataFrame(payload("zones")["zones"])
gj = payload("zones_geojson")
gdf = gpd.GeoDataFrame.from_features(gj["features"], crs="EPSG:4326")
gdf["h3"] = [f["id"] for f in gj["features"]]
gdf = gdf.merge(zones, on="h3")
clustered = gdf.cluster >= 0  # -1 = below the clustering trip threshold
print(f"{len(gdf)} H3 r{payload('zones')['resolution']} zones on the map, {clustered.sum()} clustered")
gdf.groupby("borough").agg(zones=("h3", "size"), trips=("trips", "sum"), median_speed=("median_speed_kmh", "median"))"""),
    code("""\
cl = payload("clusters")
sweep = pd.DataFrame(cl["sweep"]); display(sweep)
print("Choice:", cl["choice"])"""),
    code("""\
fig, ax = plt.subplots(figsize=(8, 8))
gdf[~clustered].plot(ax=ax, color="#cbd5e1", edgecolor="white", linewidth=0.2)
gdf[clustered].plot(ax=ax, column="cluster_name", categorical=True, legend=True, edgecolor="white", linewidth=0.2,
                              cmap="Set2", legend_kwds={"loc": "upper left", "fontsize": 8})
ax.set_axis_off(); ax.set_title("Mobility regimes (grey = below clustering threshold)"); plt.show()"""),
    code("""\
prof = pd.DataFrame([{k: p[k] for k in ("name", "zones", "trips", "trip_share", "median_duration_s", "median_distance_km",
                                        "median_speed_kmh", "speed_variability", "peak_share", "night_share", "weekend_share")}
                     | {"june_rmsle": p["model_error"].get("rmsle")} for p in cl["profiles"]])
prof"""),
    code("""\
print("Geographic coherence:", cl["coherence"])
db = cl["dbscan"]; print("DBSCAN role:", db["best"]["role"], "· eps quantile", db["best"]["eps_quantile"],
                         "· noise share", round(db["best"]["noise_share"], 3))
pd.DataFrame(db["sweep"])"""),
    md("""
**Interpretation.** A geographic-coherence lift above 1 means neighbouring zones tend to share a regime even though
coordinates were never a clustering input — the regimes reflect real spatial structure. Model error is overlaid
*after* clustering to see which regimes the ETA model serves worst.
"""),
]

# --------------------------------------------------------------------------- 06
NB06 = [
    md("""
# 06 · Explainability with SHAP

TreeSHAP decomposes each prediction (in log1p-seconds) into a reference value plus feature contributions.
SHAP explains **the model**, not the city: correlated features share credit and nothing here is causal.
"""),
    code(SETUP),
    code("""\
mp = payload("model")
imp = pd.DataFrame(mp["importance"])
print("Additivity check (max |sum(SHAP)+base - prediction|):", card["shap_additivity_max_error"])
imp[["label", "group", "mean_abs_shap", "shap_share", "gain_importance_share", "value_shap_correlation"]].head(15)"""),
    code("""\
top = imp.head(15).iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 5.5))
ax.barh(top.label, top.shap_share, color="#2dd4bf", label="SHAP share")
ax.barh(top.label, top.gain_importance_share, color="#64748b", alpha=0.45, label="gain share")
ax.legend(); ax.set_title("Global importance: SHAP vs split gain"); plt.show()
print(pd.Series(mp["importance_by_group"]).sort_values(ascending=False).round(3))"""),
    md("## Local explanations on real trips"),
    code("""\
from app.services.artifacts import ArtifactService
from app.services.prediction import PredictionService
from app.services.validation import validate_trip

service = PredictionService(ArtifactService(config))
trips = {
    "Midtown → JFK, Fri 17:30": dict(pickup_lat=40.7549, pickup_lon=-73.9840, dropoff_lat=40.6413, dropoff_lon=-73.7781,
                                     pickup_datetime="2016-06-17T17:30"),
    "Same trip, Sun 06:00":     dict(pickup_lat=40.7549, pickup_lon=-73.9840, dropoff_lat=40.6413, dropoff_lon=-73.7781,
                                     pickup_datetime="2016-06-19T06:00"),
}
contribs = {}
for name, t in trips.items():
    out = service.predict(validate_trip({**t, "passenger_count": 1, "vendor_id": 2}, config))
    q = out["quantiles_s"]
    print(f"{name}: {out['prediction_s'] / 60:.1f} min (P10–P90 {q['0.1'] / 60:.1f}–{q['0.9'] / 60:.1f})")
    c = pd.DataFrame(out["explanation"]["contributions"])
    contribs[name] = c.groupby("group")["shap"].sum()
    display(c[["label", "value", "shap", "multiplier"]].head(6))"""),
    code("""\
diff = (contribs["Midtown → JFK, Fri 17:30"] - contribs["Same trip, Sun 06:00"]).sort_values(key=abs, ascending=False)
print("Difference in summed SHAP by feature group (Friday minus Sunday, log scale):")
print(diff.round(3))
print(f"\\nLargest driver of the gap: {diff.index[0]} ({diff.iloc[0]:+.3f} ≈ ×{np.exp(diff.iloc[0]):.2f}).")"""),
    md("""
The geometry inputs are identical for the two requests, so any non-zero geometry difference above is an interaction
effect: TreeSHAP's credit for a feature depends on the values of the others. All of this describes the model's
learned associations in 2016 data — not a causal estimate of the effect of departure time.
"""),
]

# --------------------------------------------------------------------------- 07
NB07 = [
    md("""
# 07 · Business insights and decision-support simulation

> **SIMULATION** — historical replay on the June holdout. Not an operational result; no rider or driver response is
> modelled and no financial impact is claimed.

**Question:** if a marketplace quotes conservative ETAs, is it better to pad every quote uniformly or to use the
calibrated P80/P90 from the quantile model?
"""),
    code(SETUP),
    code("""\
sim = payload("reliability")["simulation"]
print(sim["label"]); print("Assumptions:\\n- " + "\\n- ".join(sim["assumptions"]))
pol = pd.DataFrame(sim["policies"]); pol"""),
    code("""\
fig, ax = plt.subplots()
ax.scatter(pol.mean_buffer_over_point_min, pol.on_time_rate, s=60, color="#2dd4bf")
for _, p in pol.iterrows():
    ax.annotate(p.policy, (p.mean_buffer_over_point_min, p.on_time_rate), fontsize=8, xytext=(5, -3), textcoords="offset points")
ax.set(xlabel="average buffer over point ETA (min)", ylabel="on-time rate", title="Padding vs punctuality (June replay)"); plt.show()"""),
    code("""\
u90 = pol[pol.policy.str.startswith("Uniform") & pol.policy.str.contains("90")].iloc[0]
q90 = pol[pol.policy.str.startswith("Quantile P90")].iloc[0]
print(f"At ~90% on-time: uniform padding needs {u90.mean_buffer_over_point_min:.2f} min on average, "
      f"calibrated P90 needs {q90.mean_buffer_over_point_min:.2f} min "
      f"({q90.mean_buffer_over_point_min - u90.mean_buffer_over_point_min:+.2f} min).")
bd = pd.DataFrame(sim["by_distance"]); bd"""),
    md("""
The uniform policy spends its buffer proportionally to trip length; the quantile policy spends it where the model
expects variability. Compare on-time rates *within* distance bands: a policy with a similar overall rate can still
be systematically unfair to short or long trips.
"""),
    code("""\
ins = payload("overview")["insights"]
for i in ins:
    print(f"• {i['headline']}\\n  {i['detail']}")"""),
    md("""
## What this does and does not show

* It shows how calibrated uncertainty can be turned into a quoting policy and how to evaluate it on held-out data.
* It does **not** show rider conversion, driver behaviour, or any revenue/cost effect — those require experiments
  in a live marketplace.
"""),
]

NOTEBOOKS = {
    "01_data_quality.ipynb": NB01,
    "02_feature_engineering.ipynb": NB02,
    "03_model_comparison.ipynb": NB03,
    "04_reliability_analysis.ipynb": NB04,
    "05_geospatial_clustering.ipynb": NB05,
    "06_explainability.ipynb": NB06,
    "07_business_insights.ipynb": NB07,
}


def main() -> None:
    """!
    @brief Write every notebook in `NOTEBOOKS` to `notebooks/`, optionally executing it first.

    `--only` keeps notebooks whose file name contains any of the given substrings; `--execute`
    runs each notebook with a Python 3 kernel (30 min timeout per cell) before writing it.
    @return None.
    @throws SystemExit On invalid arguments.
    @throws nbconvert.preprocessors.CellExecutionError If a cell fails while executing.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        if args.only and not any(o in name for o in args.only):
            continue
        nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
        path = OUT / name
        if args.execute:
            from nbconvert.preprocessors import ExecutePreprocessor

            ExecutePreprocessor(timeout=1800, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(OUT)}})
        nbf.write(nb, path)
        print("wrote", path.relative_to(ROOT), "(executed)" if args.execute else "")


if __name__ == "__main__":
    sys.exit(main())
