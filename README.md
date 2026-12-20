# Marketplace Mobility Intelligence

Trip-duration prediction, travel-time reliability and H3 mobility-zone analytics on
**1.46 million real NYC yellow-taxi trips (Jan–Jun 2016)**, served through a Flask
"mobility command center".

The project answers three questions a ride-hailing or delivery marketplace asks every day:

1. **How long will this trip take?** Gradient-boosted regression on geospatial, temporal and point-in-time history features.
2. **How sure are we?** Calibrated P10/P50/P80/P90 quantile models, plus where and when forecasts are least reliable.
3. **How does the city behave?** H3 zones clustered into mobility regimes, with SHAP explanations of what drives each prediction.

Every number in this README, the app and the notebooks is computed by the pipeline from the
Kaggle data and written to versioned artifacts. Nothing is hand-entered.

![Mobility overview](docs/screenshots/overview.jpg)

---

## Contents

- [Headline results](#headline-results)
- [Dataset](#dataset)
- [Architecture](#architecture)
- [Methodology](#methodology)
- [Results in detail](#results-in-detail)
- [The application](#the-application)
- [Setup and reproduction](#setup-and-reproduction)
- [Project structure](#project-structure)
- [Limitations](#limitations)
- [Future work](#future-work)

---

## Headline results

All results come from artifact version `v20261128-180849-1482c0`, a full-data run that took 45 minutes on an Apple-silicon laptop.

| | Value |
|---|---|
| Selected model | LightGBM, 1,815 trees, `log1p` target, 42 features |
| **June holdout RMSLE** (scored once) | **0.3103**, versus 0.7433 for a mean baseline |
| June holdout MAE / median absolute error | 184.9 s / 108.9 s |
| June trips predicted within ±20% | 56.7% |
| Calibrated P90 coverage on June | 90.3% (target 90%; 86.1% before conformal calibration) |
| P10–P90 interval coverage | 80.1% (target 80%), median width 8.4 min |
| Mobility regimes | 3 K-Means regimes over the 370 H3 r9 zones with ≥ 300 trips (silhouette 0.32, bootstrap ARI 0.88) |
| Leakage audit | Passed: scrambling 476,502 future labels changed no feature value |

Model selection, hyperparameter tuning and quantile calibration all used **May**. June was
touched once, after every decision was frozen. The Kaggle `test.csv` has no labels and is not used.

---

## Dataset

[Kaggle — NYC Taxi Trip Duration](https://www.kaggle.com/c/nyc-taxi-trip-duration), derived from the
NYC TLC 2016 yellow-cab records. `train.csv` has 1,458,644 trips with pickup and drop-off timestamps,
coordinates, passenger count, vendor and `trip_duration` in seconds.

The TLC taxi-zone shapefile is downloaded by `run.py setup-data` and is used only to *name* H3 cells
through a GeoPandas spatial join. It is never a model input.

**Data quality.** The audit separates *input rules* (things you can check at request time) from
*label rules* (things only knowable after the trip).

| Rule | Type | Rows removed |
|---|---|---|
| Exact duplicates | input | 7 |
| Coordinates outside the NYC + EWR bounding box | input | 894 |
| Passenger count outside 1–6 | input | 64 |
| Pickup and drop-off < 100 m apart | input | 13,064 |
| Duration < 60 s | label | 2,818 |
| Duration > 4 h | label | 2,049 |
| Implied straight-line speed > 120 km/h | label | 21 |

That is 1.30% of rows removed in total, leaving 1,439,727 trips. The raw duration has a skew of 343 and
a maximum of 41 days; after cleaning the skew is 2.41, and −0.12 after `log1p`. Most trips over 4 h
cluster at 23–24 h, which is a "meter left running" artefact rather than real travel.

Because label rules cannot be applied at serving time, June is also scored on all 231,969
*input-valid* trips. RMSLE there is 0.368, and RMSE jumps to 3,204 s because those ~24 h records are
unpredictable from pickup-time information. Both views are reported.

---

## Architecture

```text
data/raw (Kaggle CSV) ──► data quality audit ──► feature engineering ──► model training & selection
                              │                    │ temporal, geo, H3,      │ comparison, tuning, refit,
                              │                    │ point-in-time history   │ quantiles + conformal
                              ▼                    ▼                         ▼
                        artifacts/metrics    leakage audit             reliability, clustering, SHAP
                                                                             │
                                artifacts/{models,metrics,visualizations,app}/<version>  + LATEST
                                                                             │
                                                  Flask app  ◄───────────────┘  (read-only, no training)
```

- **`src/`** holds the pipeline. Modules: `data` (loading, quality), `features` (temporal, geo, point-in-time history, leakage audit, feature catalog), `geospatial` (TLC spatial join, clustering), `models` (regression, quantile, experiments, artifact store), `evaluation`, `explainability` and `pipeline` (stages, payloads, figures).
- **`configs/config.yaml`** holds every threshold, window, split date and hyperparameter search space.
- **Artifacts** are versioned as `v<timestamp>-<config hash>`. A JSON model card records the config fingerprint, library versions, splits, metrics and the history-snapshot date. This replaces MLflow: one JSON manifest per run was enough for a single-machine project.
- **`app/`** is a Flask application that only *reads* artifacts. If none exist, every page and API returns a setup screen (HTTP 503) instead of placeholder charts.

---

## Methodology

### Temporal validation

Splits are made by pickup date.

| Window | Dates | Trips | Role |
|---|---|---|---|
| Warm-up | Jan 1 – Jan 28 | — | excluded: 28-day history features are immature |
| Fit | Jan 29 – Apr 16 | 650,411 | training |
| Early stopping | Apr 17 – Apr 30 | 111,505 | boosted models choose their tree count here, so May stays clean |
| Validation | May | 245,226 | model selection, tuning, conformal calibration |
| Holdout | June | 231,167 | scored once at the end |

The final model is refit on Jan 29 – Apr 30 with the selected tree count.

### Features (42)

- **Geometry:** haversine and Manhattan-grid distance (the grid is rotated 29° to match the street layout), bearing as sin/cos, coordinate deltas and midpoint, airport flags within 2 km of JFK, LGA or EWR.
- **Time:** hour, weekday, minute of day, hour of week, cyclical encodings, peak and night flags, US federal holidays.
- **Point-in-time history:** smoothed mean log-duration, log-pace and volume for the pickup zone, drop-off zone, H3 route and pickup zone × time band.
  - A trip only contributes once it has *finished*: history is keyed by drop-off date with a 1-day lag over a 28-day window.
  - Means are shrunk toward the prior with an m-estimate (m = 20). Features are NaN when no history exists.
  - At serving time, a snapshot frozen at the last available date (2016-07-02) is used.
- **H3 resolution** was chosen by experiment, not by default (see below): r9 cells with r8 routes.

### Leakage controls

- **Lineage registry.** Every feature declares what information it uses and when that information becomes available.
- **Label-scrambling test.** Labels after a cutoff are shuffled and the features are rebuilt. The max feature change must be 0, and it was.
- **Target-proxy check.** Any feature whose absolute correlation with the target exceeds 0.98 fails the audit.
- **Unit tests.** They verify that future labels are invisible, and that setting `lag_days=0` *is* caught by the audit.

### Models

`DummyRegressor` → Linear Regression → Random Forest → XGBoost → LightGBM. All are compared on equal
training samples with base parameters. The two boosters then get a 10-trial random search on May,
followed by a refit of the winner.

### Reliability

LightGBM quantile models are trained for α = 0.1, 0.5, 0.8 and 0.9, then re-centred with one-sided
**split-conformal offsets** estimated on May. Predictions are rearranged so the quantiles never cross.
The app keeps three ideas separate:

- **Uncertainty:** the forecast spread (P90/P50, P10–P90 width). It is known at request time.
- **Observed error:** RMSLE and bias against recorded durations. It is only known after the trip.
- **Congestion:** not measured. There is no traffic feed in the data.

### Mobility zones

Zone-level features (volume, distance, pace, pace variability, hour and weekday mix, peak sensitivity)
are computed per H3 cell for cells with ≥ 300 trips.

- **K-Means:** k is the highest-silhouette solution among those with mean bootstrap ARI ≥ 0.8 and no cluster below 3% of zones. Geographic coherence (how often neighbouring hexagons share a regime, compared with chance) is reported as an independent check, since coordinates are not a clustering input.
- **DBSCAN:** an eps sweep. When it cannot segment the city meaningfully, it falls back to marking atypical zones.
- **Naming:** cluster names are generated from each cluster's most distinctive standardized centroid features, not written by hand.
- **Model error** is overlaid afterwards and never used for clustering.

---

## Results in detail

### Model progression (May validation)

| Model | Stage | Train rows | RMSLE | MAE (s) | RMSE (s) | MedAE (s) |
|---|---|---|---|---|---|---|
| DummyRegressor (mean) | comparison | 400k | 0.7457 | 479.8 | 759.3 | 310.5 |
| Linear Regression | comparison | 400k | 0.3705 | 229.1 | 379.0 | 142.0 |
| Random Forest | comparison | 250k | 0.3313 | 198.4 | 345.3 | 119.5 |
| XGBoost | comparison | 400k | 0.3165 | 187.8 | 331.5 | 111.8 |
| LightGBM | comparison | 400k | 0.3143 | 186.9 | 330.4 | 111.1 |
| XGBoost | tuned | 650k | 0.3101 | 184.3 | 329.0 | 108.0 |
| LightGBM | tuned | 650k | 0.3089 | 183.2 | 326.6 | 107.5 |
| **LightGBM** | **final refit** | **762k** | **0.3074** | **182.9** | **327.7** | **106.6** |

Selected parameters: 255 leaves, `min_child_samples` 200, `colsample_bytree` 0.9, `subsample` 1.0,
`reg_lambda` 5, learning rate 0.05.

| Evaluation set | Trips | RMSLE | MAE (s) | RMSE (s) | Median APE | Within ±20% | Bias (s) |
|---|---|---|---|---|---|---|---|
| May validation | 245,226 | 0.3074 | 182.9 | 327.7 | 17.0% | 56.9% | −65.9 |
| **June holdout (clean)** | 231,167 | **0.3103** | 184.9 | 324.7 | 17.1% | 56.7% | −68.2 |
| June, all input-valid | 231,969 | 0.3680 | 306.3 | 3,203.8 | 17.1% | 56.5% | −189.4 |
| June, mean baseline | 231,167 | 0.7433 | 481.4 | 759.4 | 46.2% | 21.3% | −253.1 |

The May-to-June gap is small (0.3074 → 0.3103), so validation was a reasonable guide to the future month.

### Experiments behind the decisions

**H3 resolution** (LightGBM, base parameters, May RMSLE):

| Resolution | r6 | r7 | r8 | r9 |
|---|---|---|---|---|
| RMSLE | 0.3196 | 0.3197 | 0.3160 | **0.3143** |

Finer cells helped despite sparser history, because the m-estimate smoothing falls back to the prior.

**Target transform.** Training on `log1p` gave a May RMSLE of 0.3143 versus 0.3289 on raw seconds, and MAE
of 186.9 versus 192.3 s. Raw-seconds training wins on RMSE (326 vs 330 s) because RMSE is dominated by long
trips. `log1p` was chosen because the business question is relative error across short and long trips.

**Random versus temporal split.**

| Strategy | Estimated RMSLE | Actual June RMSLE |
|---|---|---|
| Random 80/20 shuffle (Jan 29 – May 31) | 0.2970 | 0.3127 |
| Temporal (train ≤ Apr 30, evaluate May) | 0.3143 | 0.3163 |

The random split over-promised by 0.016, while the temporal estimate was within 0.002 of the realised
future error. The random-split model scored slightly better on June only because it trained on May data.

**Rolling-origin backtest** (selected recipe, fixed tree count, up to 500k training rows):

| Month evaluated | March | April | May |
|---|---|---|---|
| RMSLE | 0.2971 | 0.3023 | 0.3096 |

Error rises month over month, including from April to May when the training size is the same. That is
a drift signal worth monitoring.

### Error patterns (June holdout)

- **Short trips** have the highest relative error: RMSLE 0.458 for trips under 1 km, against 0.310 overall.
- **Long trips are under-predicted** by roughly 8–9% in the 8–20 km bands.
- **Observed error and uncertainty peak at different hours.** Error peaks mid-afternoon (16:00, RMSLE 0.356), while uncertainty peaks at 13:00 (P90/P50 = 1.58). Across 315 zones with ≥ 100 June trips, a zone's forecast spread and its realised RMSLE have a Spearman correlation of 0.53: related, but not the same signal.
- **Weekday evenings (17–19 h) move 14% faster** than weekday midday in median straight-line pace: 11.5 vs 10.1 km/h.
- **Airport trips** are 6.7% of trips but 17.1% of total taxi-time, and they dominate absolute error.
- **The Jan 23, 2016 blizzard** day recorded 1,616 trips, 80% below a typical day. Weather is not in the dataset.

### Quantile calibration (June)

| Quantile | Raw coverage | Calibrated coverage | Target |
|---|---|---|---|
| P10 | 13.5% | 10.2% | 10% |
| P50 | 47.7% | 50.7% | 50% |
| P80 | 75.7% | 80.6% | 80% |
| P90 | 86.1% | 90.3% | 90% |

![Reliability analytics](docs/screenshots/reliability.jpg)

### Decision-support simulation: conservative ETA quotes

> **Simulation.** This is a historical replay on the June holdout. It is not an operational result, and it does not
> estimate revenue or savings.

A quote counts as "on time" if the recorded duration is ≤ the quoted duration. Uniform buffers are
fitted on May to hit the same targets as the calibrated quantiles, then applied unchanged to June.

| Policy | On-time | Avg buffer | P95 lateness |
|---|---|---|---|
| Point ETA (no buffer) | 49.3% | 0.0 min | 9.9 min |
| Uniform buffer ×1.26 (targets 80%) | 80.1% | 3.7 min | 5.1 min |
| Calibrated P80 | 80.6% | 3.7 min | 5.2 min |
| Uniform buffer ×1.47 (targets 90%) | 90.0% | 6.4 min | 2.4 min |
| **Calibrated P90** | **90.3%** | **6.2 min** | 2.4 min |

At the same overall target, P90 quotes are only slightly cheaper in buffer than a uniform multiplier.
Their real advantage is *where* the buffer goes:

- **Short trips:** P90 keeps 0–1 km trips at 90.7% on time, versus 83.1% for the uniform buffer.
- **Long trips:** P90 under-covers 20+ km trips (84.8% vs 94.6%). Long trips need their own calibration before this could be used.

![ETA simulation](docs/screenshots/eta_simulation.jpg)

### Mobility regimes

K-Means with k = 3 (silhouette 0.320, bootstrap ARI 0.881, geographic-coherence lift 1.83×). The names
below are generated from each cluster's centroid:

| Regime | Zones | Trip share | Character |
|---|---|---|---|
| Typical mixed-use | 236 | 78.7% | Midtown and most of Manhattan |
| Fast-flow · Peak-sensitive | 74 | 8.7% | Airports, upper Manhattan and outlying zones with long, fast trips |
| Nightlife · Off-peak | 60 | 12.7% | East Village, Lower East Side and similar late-night zones |

DBSCAN (eps at the 90th percentile of k-distance, 3.2% noise) found one continuous core holding 97% of
zones, plus a small pocket. Density-based clustering therefore does not segment the city here. K-Means
provides the regimes, and DBSCAN noise points are flagged as atypical zones.

![Mobility zones](docs/screenshots/mobility_zones.jpg)

### Explainability

TreeSHAP on 5,000 June trips. Additivity holds to 1.1 × 10⁻¹².

| Feature group | Share of mean \|SHAP\| |
|---|---|
| Geometry | 49% |
| Time | 21% |
| Point-in-time history | 20% |
| Location | 9% |
| Request (vendor, passengers) | 1% |

Street-grid distance is the top feature, with 40% of SHAP share but 67% of split gain. The two importance
measures disagree, and both are shown. SHAP describes how the model uses its inputs, not causal effects on
real travel time.

![SHAP model insights](docs/screenshots/model_shap.jpg)

---

## The application

| Page | What it shows |
|---|---|
| **Mobility Overview** | KPIs, the Mobility Network Map (8 analytical layers over H3 hexagons plus a busiest-routes overlay) and data-generated insights |
| **Trip Intelligence** | Live prediction with P10–P90 range, a Reliability Profile (forecast band vs historical route), a departure-time profile across 24 hours and a SHAP waterfall per trip |
| **Mobility Zones** | Zone Explorer: clusters, activity and error hotspots, borough filter, cluster profiles and hourly signatures |
| **Reliability Analytics** | Coverage, uncertainty by hour and weekday, calibration, least-reliable routes and zones, and the labelled ETA simulation |
| **Model Insights** | Validation design, model progression, every experiment, residual analysis, global and local SHAP, and the leakage audit |
| **Documentation** | Methodology and limitations, rendered from the same artifacts |

Every page supports **light and dark themes**.

`POST /api/predict` validates its input: coordinates must be inside the service area and at least 100 m
apart, and the datetime format, passenger count and vendor are checked. Invalid requests get HTTP 422
with per-field messages.

| | |
|---|---|
| ![Trip intelligence](docs/screenshots/trip_intelligence.jpg) | ![Trip explanation](docs/screenshots/trip_explanation.jpg) |
| ![Model insights](docs/screenshots/model_insights.jpg) | ![Mobility zones](docs/screenshots/mobility_zones.jpg) |

### Light and dark themes

Use the toggle at the bottom of the sidebar. The app follows your operating-system setting until you choose
one, and then remembers your choice in the browser. Switching reloads the page, because charts and map layers
are built from the theme's colours when a page loads (trip-form inputs and any prediction on screen are reset).

The light theme is not just inverted colours: the basemap switches to Carto Positron, and the heatmap and hexagon
colour scales run from pale (low) to deep (high), so both stay legible on their background. Chart and map colours are
read from the same CSS variables as the page, so the two themes cannot drift apart.

| | |
|---|---|
| ![Overview, light](docs/screenshots/light/overview.jpg) | ![Mobility zones, light](docs/screenshots/light/mobility_zones.jpg) |
| ![Reliability, light](docs/screenshots/light/reliability.jpg) | ![SHAP, light](docs/screenshots/light/model_shap.jpg) |

---

## Setup and reproduction

Requires Python 3.11. On macOS, XGBoost and LightGBM need OpenMP: `brew install libomp`.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Put nyc-taxi-trip-duration.zip (from Kaggle) in the project root, then unpack it
#    and download the TLC taxi-zone shapefile
python run.py setup-data

# 2. Train and analyse (~45 min on the full data; writes artifacts/<kind>/<version> + LATEST)
python run.py pipeline                 # full data: the only run used for reported results
python run.py pipeline --sample 0.1    # quick development run

# 3. Serve the app
python run.py serve --port 5055        # http://localhost:5055

# Tests (unit tests use small, explicitly labelled synthetic fixtures; trained-app tests are skipped until artifacts exist)
python -m pytest

# Notebooks: regenerate and execute against the latest artifacts
python scripts/build_notebooks.py --execute

# README screenshots (needs Google Chrome and a running server)
python scripts/capture_screenshots.py --base http://localhost:5055                                    # dark
python scripts/capture_screenshots.py --base http://localhost:5055 --theme light --out docs/screenshots/light
```

### Notebooks

`notebooks/` contains seven executed notebooks that read the pipeline's artifacts:

1. Data quality
2. Feature engineering
3. Model comparison
4. Reliability analysis
5. Geospatial clustering
6. Explainability
7. Business insights

They are generated by `scripts/build_notebooks.py`, so they stay in sync with the code.

---

## Project structure

```text
app/                 Flask app: routes (pages, api), services (artifacts, prediction, validation), templates, static
configs/config.yaml  All thresholds, windows, split dates and search spaces
src/
  data/              loader, quality audit
  features/          temporal, geo + H3, point-in-time history, leakage audit, feature catalog
  geospatial/        TLC spatial join, zone profiling, K-Means / DBSCAN
  models/            regression comparison, tuning, quantile + conformal, experiments, artifact store
  evaluation/        metrics, segment reliability, ETA simulation
  explainability/    SHAP global / local
  pipeline/          orchestration, app payloads, static figures
notebooks/           7 executed analysis notebooks
scripts/             notebook builder, screenshot capture
tests/               unit tests and app smoke tests
docs/                screenshots
run.py               CLI: setup-data | pipeline | serve
```

---

## Limitations

- **Old, single-city data.** The data covers six months of 2016 yellow cabs in NYC. Ride-hail, delivery and post-2020 traffic patterns may differ.
- **No route, traffic or weather data.** The model sees coordinates and time, not the road path, so distances are straight-line or grid approximations. Disruptions such as the January blizzard are invisible.
- **Duration is meter time,** not door-to-door time. Pickup wait, routing choices and cancellations are out of scope.
- **The holdout is one month.** The backtest shows error drifting upward from March to May, so the model would need monitoring and periodic refits.
- **Label-quality filtering cannot be done at serving time.** The ~24 h meter-left-running records remain unpredictable, hence the separate input-valid metrics.
- **Long trips are biased low** (about −8%), and P90 under-covers 20+ km trips.
- **Clusters are descriptive.** They summarise zone behaviour in this sample and are not validated against an external ground truth.
- **SHAP is correlational.** It explains the model, not the city.
- **The ETA simulation assumes riders and drivers do not react to quotes.** It is a replay, not an experiment.

## Future work

- Add road-network distance (OSRM), weather and event feeds; these are the largest missing signals.
- Calibrate quantiles separately by distance band so long trips are covered properly.
- Monitor drift with scheduled backtests, and retrain when monthly RMSLE crosses a threshold.
- Model pickup ETA and supply-demand balance per zone, not only in-trip duration.
- Run an online A/B test of P90 quoting against point ETAs to measure behaviour effects the replay cannot capture.
- Add MLflow or a feature store if the project grows beyond a single machine.
