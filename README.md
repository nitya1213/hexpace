<p align="center">
  <img src="docs/images/banner.svg" alt="hexpace: how long will this NYC taxi trip take, and how sure are we?" width="100%">
</p>

<p align="center">
  <a href="https://github.com/nitya1213/hexpace/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/nitya1213/hexpace/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://github.com/nitya1213/hexpace/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/nitya1213/hexpace?color=2dd4bf"></a>
  <img alt="Python 3.13" src="https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white">
  <img alt="Flask 3.1" src="https://img.shields.io/badge/Flask-3.1-000000?logo=flask&logoColor=white">
  <img alt="LightGBM 4.7" src="https://img.shields.io/badge/LightGBM-4.7-2dd4bf">
  <img alt="scikit-learn 1.6" src="https://img.shields.io/badge/scikit--learn-1.6-F7931E?logo=scikitlearn&logoColor=white">
  <img alt="H3 4.3" src="https://img.shields.io/badge/H3-4.3-3b82f6">
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-green"></a>
  <a href="https://github.com/nitya1213/hexpace/pkgs/container/hexpace"><img alt="Docker image on GHCR" src="https://img.shields.io/badge/docker-ghcr.io%2Fnitya1213%2Fhexpace-2496ED?logo=docker&logoColor=white"></a>
</p>

<p align="center">
  <a href="#-quick-start">Quick start</a> ·
  <a href="#-architecture">Architecture</a> ·
  <a href="#-ui-tour">UI tour</a> ·
  <a href="#-api-reference">API</a> ·
  <a href="#-evaluation-and-tests">Results</a> ·
  <a href="docs/DESIGN_DECISIONS.md">Design decisions</a>
</p>

**hexpace** predicts how long a New York taxi trip will take, gives a calibrated P10–P90 range around that
estimate, and groups the city's H3 hexagons into mobility regimes. It is trained on **1.46 million real NYC
yellow-cab trips (Jan–Jun 2016)** and served by a Flask app, *Marketplace Mobility Intelligence*. The app
only reads versioned artifacts: every number on screen comes from the training pipeline, none is typed in by hand.

<p align="center">
  <img src="docs/images/screenshots/trip_prediction.jpg" alt="Trip Intelligence page: a Times Square to Wall Street trip predicted at 32.4 minutes with a 22.9 to 38.6 minute P10-P90 range" width="100%">
</p>

<table>
  <tr>
    <td width="33%" valign="top"><h3>🚕 Trip-duration model</h3>LightGBM on 42 geometry, time and history features, picked from five model families on a held-out month.</td>
    <td width="33%" valign="top"><h3>🎯 Calibrated ranges</h3>Four quantile models plus split-conformal offsets. The P90 covers 90.3% of June trips (86.1% before calibration).</td>
    <td width="33%" valign="top"><h3>🧭 Mobility regimes</h3>H3 r9 zones clustered with K-Means into three regimes, with stability and geographic checks. DBSCAN flags odd zones.</td>
  </tr>
  <tr>
    <td valign="top"><h3>🔍 Per-trip explanations</h3>TreeSHAP waterfall for every prediction, plus global importance by feature group.</td>
    <td valign="top"><h3>🔒 Leakage-safe history</h3>Zone and route history is built point-in-time. A label-scrambling audit proves no future trip leaks in.</td>
    <td valign="top"><h3>📊 Command-center app</h3>Six pages, maps and charts in light and dark themes, a JSON API, and per-field input validation.</td>
  </tr>
</table>

| June holdout RMSLE | Within ±20% | P90 coverage | P10–P90 coverage | Leakage audit |
|:---:|:---:|:---:|:---:|:---:|
| **0.310** <br><sub>mean baseline 0.743</sub> | **56.7%** <br><sub>of June trips</sub> | **90.3%** <br><sub>target 90%</sub> | **80.1%** <br><sub>median width 8.4 min</sub> | **passed** <br><sub>476,502 labels scrambled, 0 change</sub> |

## Contents

- [Architecture](#-architecture)
  - [Training pipeline](#-training-pipeline)
  - [One prediction, end to end](#-one-prediction-end-to-end)
  - [Point-in-time history](#-point-in-time-history)
  - [Temporal validation](#-temporal-validation)
  - [Calibrated reliability](#-calibrated-reliability)
  - [Mobility regimes](#-mobility-regimes)
  - [Deployment and CI](#-deployment-and-ci)
- [UI tour](#-ui-tour)
- [Quick start](#-quick-start)
- [API reference](#-api-reference)
- [Evaluation and tests](#-evaluation-and-tests)
- [Code documentation](#-code-documentation)
- [Project layout](#-project-layout)
- [Limitations](#-limitations)
- [License](#-license)

## 🧱 Architecture

![Architecture: inputs, training pipeline, versioned artifacts, read-only Flask app, browser](docs/images/architecture.png)

| Layer | Where | What it does |
|---|---|---|
| Inputs | `data/raw/`, `configs/config.yaml` | Kaggle `train.csv`, the TLC taxi-zone shapefile (only used to name cells) and one config file with every threshold, split date and search space |
| Training pipeline | `src/`, `python run.py pipeline` | Quality audit, features, leakage audit, model selection, quantiles, evaluation, clustering and SHAP. About 45 minutes on the full data |
| Artifacts | `artifacts/{models,metrics,visualizations,app}/<version>/` | One versioned folder per run (`v<timestamp>-<config hash>`) with a JSON model card. `LATEST` is written last, only after every stage passed |
| Serving | `app/`, `python run.py serve` | Flask reads `LATEST` at startup, loads each model and payload on first use and caches it, and never trains. With no artifacts it shows a setup screen (HTTP 503) |
| Browser | `app/templates`, `app/static` | Jinja pages, plain JavaScript and a bundled Plotly. No build step. Web fonts (Google Fonts) and map tiles (CARTO) load from the internet |

> [!NOTE]
> The trained artifacts (57 MB) are committed, so the app runs straight after setup. The 86 MB Kaggle data is
> **not** in the repo; you only need it to retrain.

### 🔁 Training pipeline

![The 15 pipeline stages, from loading train.csv to publishing LATEST](docs/images/pipeline_flow.png)

`python run.py pipeline` runs the stages in `src/pipeline/stages.py` in order. Each stage writes its results
into the new version folder. If a stage fails, `LATEST` keeps pointing at the previous good version.
`--sample 0.1` runs on a 10% sample for quick development; reported results only come from full-data runs.

### 🚦 One prediction, end to end

![A POST /api/predict request: validation, request features, five model outputs, JSON response](docs/images/prediction_flow.png)

A trip request is validated first (400 for a body that is not JSON, 422 with per-field messages for bad
fields). The request features use the same code as training, with history read from a frozen snapshot as of
2016-07-02. One call returns the point estimate, the calibrated quantiles, the SHAP contributions, the same
trip priced at all 24 departure hours, and zone and route context.

### 🧮 Point-in-time history

![Point-in-time window: a trip on day d sees trips that ended between d-28 and d-1](docs/images/point_in_time.png)

History features (typical duration and pace per pickup zone, drop-off zone, H3 route and zone × time band) only
use trips that had **finished** before the request day: they are keyed by drop-off date, with a 1-day lag over a
28-day window. Sparse cells are shrunk toward the prior with an m-estimate (m = 20). Setting `lag_days=0` is
caught by the leakage audit, and a unit test checks that it is.

### 📅 Temporal validation

![Temporal split: warm-up January, fit Jan 29 to Apr 16, early stopping late April, May validation, June holdout](docs/images/temporal_split.png)

| Window | Dates | Trips | Role |
|---|---|---|---|
| Warm-up | Jan 1 – Jan 28 | — | Excluded: 28-day history is not mature yet |
| Fit | Jan 29 – Apr 16 | 650,411 | Training |
| Early stopping | Apr 17 – Apr 30 | 111,505 | Boosted models pick their tree count here, so May stays clean |
| Validation | May | 245,226 | Model selection, tuning, conformal calibration |
| Holdout | June | 231,167 | Scored once, after every decision was frozen |

The final model is refit on Jan 29 – Apr 30 (761,916 trips) with the chosen tree count. Kaggle's `test.csv`
has no labels and is not used.

> [!IMPORTANT]
> A random 80/20 split estimated RMSLE 0.297 but the model then scored 0.313 on June. The temporal split
> estimated 0.314 and scored 0.316. Shuffled validation over-promised; the time-based one did not.

### 🎯 Calibrated reliability

![Quantile models, May residuals, conformal offsets, sorted calibrated quantiles, June coverage check](docs/images/reliability.png)

LightGBM quantile models for α = 0.1, 0.5, 0.8 and 0.9 are shifted by one-sided split-conformal offsets
estimated on May, then sorted per row so they never cross. The app keeps three ideas apart:
**uncertainty** (forecast spread, known at request time), **observed error** (only known after the trip) and
**congestion** (not measured: the data has no traffic feed).

### 🧩 Mobility regimes

![Zone profiles, K-Means sweep with stability rule, DBSCAN sweep, generated cluster names](docs/images/clustering.png)

Each H3 r9 cell with at least 300 trips gets a behaviour profile: volume, distance, pace, pace variability,
hour and weekday mix, peak sensitivity. K-Means picks the k with the best silhouette among solutions with mean
bootstrap ARI ≥ 0.8 and no cluster under 3% of zones. That gives k = 3 (silhouette 0.32, ARI 0.88). Neighbouring
hexagons share a regime 1.83× more often than chance, although coordinates are not a clustering input.
Cluster names are generated from each centroid, and model error is overlaid afterwards, never clustered on.

| Regime | Zones | Trip share |
|---|---|---|
| Typical mixed-use | 236 | 78.7% |
| Fast-flow · Peak-sensitive | 74 | 8.7% |
| Nightlife · Off-peak | 60 | 12.7% |

### 🚢 Deployment and CI

![Deployment: CI matrix, image publishing to GHCR, local and Docker runtimes](docs/images/deployment.png)

Every push runs CI on Windows, Ubuntu and macOS: the real setup script, ruff, pytest, then the real launcher
and the smoke test. A fifth job builds the Docker image, starts it with `docker compose up --wait` and runs
the same smoke test against the container. Pushes to `main` and `v*` tags publish the image to GHCR.
See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## 💻 UI tour

| Page | What it shows |
|---|---|
| **Mobility Overview** `/` | KPIs, a network map with 8 layers over H3 hexagons plus busiest routes, and insights generated from the data |
| **Trip Intelligence** `/trip` | Live prediction with P10–P90 range, forecast band versus the historical route, the 24-hour departure profile and a SHAP waterfall |
| **Mobility Zones** `/zones` | Zone explorer with regimes, activity and error hotspots, borough filter and a profile per regime |
| **Reliability** `/reliability` | Coverage, uncertainty by hour and weekday, least reliable zones and the ETA buffer simulation |
| **Model Insights** `/model` | Validation design, model progression, every experiment, residuals, SHAP and the leakage audit |
| **Documentation** `/docs` | Method and limitations, rendered from the same artifacts |

<table>
  <tr>
    <td width="50%"><img src="docs/images/screenshots/overview.jpg" alt="Mobility Overview with the H3 network map"><br><sub><b>Overview:</b> KPIs and the mobility network map</sub></td>
    <td width="50%"><img src="docs/images/screenshots/overview_briefs.jpg" alt="Seven insight cards generated from the artifacts"><br><sub><b>Insights:</b> generated from the artifacts, not written by hand</sub></td>
  </tr>
  <tr>
    <td><img src="docs/images/screenshots/trip_profiles.jpg" alt="Forecast band versus historical route and the 24-hour departure profile"><br><sub><b>Trip:</b> forecast band versus the historical route, and the departure-time profile</sub></td>
    <td><img src="docs/images/screenshots/trip_explanation.jpg" alt="SHAP waterfall for one trip"><br><sub><b>Trip:</b> why the model said 32 minutes</sub></td>
  </tr>
  <tr>
    <td><img src="docs/images/screenshots/zones.jpg" alt="Zone explorer with three mobility regimes"><br><sub><b>Zones:</b> three regimes over Manhattan and the airports</sub></td>
    <td><img src="docs/images/screenshots/zones_profile.jpg" alt="Profile of the Typical mixed-use regime"><br><sub><b>Zones:</b> what makes a regime distinct</sub></td>
  </tr>
  <tr>
    <td><img src="docs/images/screenshots/reliability.jpg" alt="Reliability page with calibrated coverage cards"><br><sub><b>Reliability:</b> calibrated coverage and uncertainty by hour</sub></td>
    <td><img src="docs/images/screenshots/reliability_simulation.jpg" alt="P90 versus uniform buffer by distance band"><br><sub><b>Simulation:</b> where a P90 buffer goes compared with a flat one</sub></td>
  </tr>
  <tr>
    <td><img src="docs/images/screenshots/model.jpg" alt="Model Insights: validation design and model progression"><br><sub><b>Model:</b> validation design and model progression</sub></td>
    <td><img src="docs/images/screenshots/model_shap.jpg" alt="Global SHAP importance"><br><sub><b>Model:</b> global SHAP and split-gain importance</sub></td>
  </tr>
</table>

<details>
<summary><b>Light theme, documentation page and setup screen</b></summary>

The toggle sits at the bottom of the sidebar. The app follows the OS setting until you pick one, then remembers
it. The light theme swaps the basemap and runs colour scales from pale to deep; charts read the same CSS
variables as the page, so the themes cannot drift apart.

| | |
|---|---|
| ![Overview, light theme](docs/images/screenshots/light_overview.jpg) | ![Trip prediction, light theme](docs/images/screenshots/light_trip_prediction.jpg) |
| ![Zones, light theme](docs/images/screenshots/light_zones.jpg) | ![Reliability, light theme](docs/images/screenshots/light_reliability.jpg) |
| ![Documentation page](docs/images/screenshots/docs.jpg) | ![Setup screen shown when no artifacts are published](docs/images/screenshots/setup_screen.jpg) |

</details>

## 🚀 Quick start

| | Docker | Windows | macOS / Linux |
|---|---|---|---|
| Needs | Docker with Compose | [uv](https://docs.astral.sh/uv/getting-started/installation/) | [uv](https://docs.astral.sh/uv/getting-started/installation/); on macOS, `brew install libomp` if setup asks for it |
| Setup | none (image from GHCR) | `.\setup.ps1` | `./setup.sh` |
| Run | `docker compose up --wait` | `.\run.ps1` | `./run.sh` |
| Smoke test | `python scripts/smoke_test.py` | `.venv\Scripts\python scripts\smoke_test.py` | `.venv/bin/python scripts/smoke_test.py` |
| Best for | trying it without touching your Python | development on Windows | development on macOS / Linux |

uv downloads Python 3.13 by itself if needed, so you don't have to install Python first. Wheels exist for
every pinned package on Windows x64, Linux x86-64 and arm64, Intel Macs on macOS 13+ and Apple Silicon on
macOS 14+, so nothing is compiled.

**Docker**

```bash
git clone https://github.com/nitya1213/hexpace.git
cd hexpace
docker compose up --wait     # pulls ghcr.io/nitya1213/hexpace:latest (or builds it), waits for the healthcheck
# open http://127.0.0.1:5055, stop with: docker compose down
```

Without a checkout: `docker run --rm -p 127.0.0.1:5055:5055 ghcr.io/nitya1213/hexpace:latest`.
The container runs as a non-root user on a read-only filesystem, and compose mounts `./artifacts` read-only.

**Windows (PowerShell)**

```powershell
git clone https://github.com/nitya1213/hexpace.git
cd hexpace
.\setup.ps1          # .venv from the lock file, .env from .env.example, artifact check
.\run.ps1            # waits for /api/health, then opens http://127.0.0.1:5055
```

If PowerShell blocks the script, run it once with
`powershell -ExecutionPolicy Bypass -File .\setup.ps1`.

**macOS / Linux**

```bash
git clone https://github.com/nitya1213/hexpace.git
cd hexpace
./setup.sh
./run.sh
```

Stop the server with <kbd>Ctrl</kbd>+<kbd>C</kbd>. With the app running, the smoke test (in a second terminal)
checks the health endpoint, all six pages, every API, a real prediction, the error codes and that `artifacts/`
was not modified.

| Script | Option | Effect |
|---|---|---|
| `setup.ps1` / `setup.sh` | `-Recreate` / `--recreate` | Delete and rebuild `.venv` |
| | `-WithData` / `--with-data` | Also run `run.py setup-data` (needs the Kaggle zip in the project root) |
| `run.ps1` / `run.sh` | `-Port N` / `--port N` | Port (default `MMI_PORT` from `.env`, else 5055) |
| | `-Bind ADDR` / `--bind ADDR` | Address to bind (default `MMI_HOST`, else 127.0.0.1) |
| | `-NoBrowser` / `--no-browser` | Do not open a browser (CI, remote shells) |
| | `-Timeout S` / `--timeout S` | Seconds to wait for the health check (default 120) |

`.env` holds only `MMI_HOST`, `MMI_PORT` and `MMI_DEBUG`. There are no secrets or API keys.

<details>
<summary><b>Retrain from the Kaggle data</b></summary>

1. Download `nyc-taxi-trip-duration.zip` from
   [kaggle.com/competitions/nyc-taxi-trip-duration](https://www.kaggle.com/competitions/nyc-taxi-trip-duration/data)
   (needs a Kaggle account) and put it in the project root.
2. Unpack it and download the TLC taxi-zone shapefile:

   ```bash
   .venv/bin/python run.py setup-data          # Windows: .venv\Scripts\python run.py setup-data
   ```

3. Train. This writes a new version under `artifacts/` and moves `LATEST` to it:

   ```bash
   .venv/bin/python run.py pipeline            # full data, about 45 minutes
   .venv/bin/python run.py pipeline --sample 0.1   # quick development run
   ```

4. Regenerate the notebooks against the new artifacts:

   ```bash
   .venv/bin/python scripts/build_notebooks.py --execute
   ```

</details>

> [!TIP]
> To change the dependencies, edit `requirements.in` and re-lock with the command at the top of that file.
> `requirements.txt` is a universal lock, so one file serves every OS.

## 🔌 API reference

All endpoints are read-only except `POST /api/predict`. Without artifacts, every endpoint except
`/api/health` answers **503** with setup instructions.

| Method | Path | Returns |
|---|---|---|
| GET | `/api/health` | `{"status": "ok", "version": "v20261128-180849-1482c0"}`, or `setup_required` |
| POST | `/api/predict` | Prediction for one trip (below) |
| GET | `/api/examples` | 150 real June trips in short form |
| GET | `/api/examples/{id}` | One example with its full prediction and explanation; 404 if unknown |
| GET | `/api/overview`, `/api/zones`, `/api/zones/geojson`, `/api/routes`, `/api/clusters`, `/api/reliability`, `/api/model` | Precomputed page payloads (cached 10 minutes) |
| GET | `/`, `/trip`, `/zones`, `/reliability`, `/model`, `/docs` | HTML pages |

**Request**

```bash
curl -s -X POST http://127.0.0.1:5055/api/predict -H "Content-Type: application/json" -d '{
  "pickup_lat": 40.7580, "pickup_lon": -73.9855,
  "dropoff_lat": 40.7064, "dropoff_lon": -74.0094,
  "pickup_datetime": "2016-06-15T08:30", "passenger_count": 1, "vendor_id": 2}'
```

<details>
<summary><b>Request fields and validation rules</b></summary>

| Field | Type | Rule |
|---|---|---|
| `pickup_lat`, `dropoff_lat` | number | 40.48 to 40.95 (NYC + EWR box) |
| `pickup_lon`, `dropoff_lon` | number | −74.30 to −73.65 |
| `pickup_datetime` | string | `YYYY-MM-DDTHH:MM` |
| `passenger_count` | whole number | 1 to 6, default 1. `2.9`, `"2.9"` and `true` are rejected, not truncated |
| `vendor_id` | whole number | 1 or 2, default 2 |
| (pair) | | Pickup and drop-off at least 100 m apart |

Errors:

| Status | Body |
|---|---|
| 400 | `{"error": "invalid_json", "message": "Send a JSON object."}` |
| 422 | `{"error": "validation_error", "fields": {"pickup_datetime": "Use the format YYYY-MM-DDTHH:MM.", "passenger_count": "Must be between 1 and 6."}}` |
| 503 | Setup required: no artifacts published |

</details>

<details>
<summary><b>Response (shortened)</b></summary>

```json
{
  "input": {"pickup_lat": 40.758, "pickup_lon": -73.9855, "pickup_datetime": "2016-06-15 08:30", "...": "..."},
  "distance_km": 6.08,
  "grid_distance_km": 7.02,
  "prediction_s": 1941.65,
  "quantiles_s": {"0.1": 1372.15, "0.5": 1896.3, "0.8": 2237.95, "0.9": 2315.79},
  "explanation": {
    "base_seconds": 642.3,
    "prediction_seconds": 1941.65,
    "contributions": [
      {"feature": "grid_distance_km", "label": "Street-grid distance (km)", "group": "Geometry",
       "value": 7.02, "shap": 0.61, "multiplier": 1.85}
    ]
  },
  "day_profile": {"hours": [0, 1, "..."], "point_s": ["..."], "q10_s": ["..."], "q90_s": ["..."]},
  "route_history": {"p10": 842.8, "p50": 1216.0, "p90": 1923.6, "n": 565},
  "pickup_zone": {"taxi_zone": "Times Sq/Theatre District", "borough": "Manhattan", "cluster_name": "Typical mixed-use"},
  "dropoff_zone": {"taxi_zone": "Financial District North", "cluster_name": "Fast-flow · Peak-sensitive"}
}
```

</details>

## 📈 Evaluation and tests

All numbers come from artifact `v20261128-180849-1482c0`, a full-data run of 45 minutes. Model selection,
tuning and calibration used May; June was scored once at the end.

| Evaluation set | Trips | RMSLE | MAE (s) | Median APE | Within ±20% |
|---|---|---|---|---|---|
| May validation | 245,226 | 0.3074 | 182.9 | 17.0% | 56.9% |
| **June holdout** | 231,167 | **0.3103** | 184.9 | 17.1% | 56.7% |
| June, all input-valid trips | 231,969 | 0.3680 | 306.3 | 17.1% | 56.5% |
| June, mean baseline | 231,167 | 0.7433 | 481.4 | 46.2% | 21.3% |

"Input-valid" keeps trips that only fail label rules (such as ~24 h "meter left running" records), because a
live system cannot filter on a duration it does not know yet.

<details>
<summary><b>Model progression on May</b></summary>

| Model | Stage | Train rows | RMSLE | MAE (s) |
|---|---|---|---|---|
| DummyRegressor (mean) | comparison | 400k | 0.7457 | 479.8 |
| Linear Regression | comparison | 400k | 0.3705 | 229.1 |
| Random Forest | comparison | 250k | 0.3313 | 198.4 |
| XGBoost | comparison | 400k | 0.3165 | 187.8 |
| LightGBM | comparison | 400k | 0.3143 | 186.9 |
| XGBoost | tuned | 650k | 0.3101 | 184.3 |
| LightGBM | tuned | 650k | 0.3089 | 183.2 |
| **LightGBM** | **final refit** | **762k** | **0.3074** | **182.9** |

Chosen parameters: 1,815 trees, 255 leaves, `min_child_samples` 200, `colsample_bytree` 0.9, `reg_lambda` 5,
learning rate 0.05, `log1p` target.

</details>

<details>
<summary><b>Experiments behind the decisions</b></summary>

| Question | Result |
|---|---|
| H3 resolution (May RMSLE) | r6 0.3196 · r7 0.3197 · r8 0.3160 · **r9 0.3143** |
| Target transform | `log1p` 0.3143 vs raw seconds 0.3289 RMSLE (raw wins RMSE 326 vs 330 s, which long trips dominate) |
| Random vs temporal split | random estimated 0.2970, real June 0.3127; temporal estimated 0.3143, real June 0.3163 |
| Rolling-origin backtest | March 0.2971 · April 0.3023 · May 0.3096: error drifts upward month over month |

</details>

<details>
<summary><b>Data quality, calibration, simulation and SHAP</b></summary>

**Data quality.** 1,458,644 raw trips → 1,439,727 clean (1.30% removed). Rules run in order; label rules use
the duration and cannot run at serving time.

| Rule | Type | Rows removed |
|---|---|---|
| Exact duplicates | input | 7 |
| Coordinates outside the NYC + EWR box | input | 894 |
| Passenger count outside 1–6 | input | 64 |
| Pickup and drop-off < 100 m apart | input | 13,064 |
| Duration < 60 s | label | 2,818 |
| Duration > 4 h | label | 2,049 |
| Implied straight-line speed > 120 km/h | label | 21 |

**Quantile coverage on June**

| Quantile | Raw | Calibrated | Target |
|---|---|---|---|
| P10 | 13.5% | 10.2% | 10% |
| P50 | 47.7% | 50.7% | 50% |
| P80 | 75.7% | 80.6% | 80% |
| P90 | 86.1% | 90.3% | 90% |

**ETA buffer simulation** (a historical replay on June, not an operational result). A quote is on time if the
trip took no longer than quoted. Uniform buffers are fitted on May.

| Policy | On time | Average buffer | P95 lateness |
|---|---|---|---|
| Point ETA | 49.3% | 0.0 min | 9.9 min |
| Uniform ×1.26 | 80.1% | 3.7 min | 5.1 min |
| Calibrated P80 | 80.6% | 3.7 min | 5.2 min |
| Uniform ×1.47 | 90.0% | 6.4 min | 2.4 min |
| **Calibrated P90** | **90.3%** | **6.2 min** | 2.4 min |

P90 quotes keep 0–1 km trips at 90.7% on time (uniform: 83.1%) but under-cover 20+ km trips (84.8% vs 94.6%).

**SHAP** on 5,000 June trips (additivity error 1.1 × 10⁻¹²). Share of mean |SHAP| by group: geometry 49%,
time 21%, history 20%, location 9%, request 1%. Street-grid distance alone is 40% of SHAP but 67% of split gain;
both views are shown in the app.

**Error patterns.** Trips under 1 km have the highest relative error (RMSLE 0.458). Long trips are
under-predicted by about 8–9% at 8–20 km. Across 315 zones with ≥ 100 June trips, forecast spread and realised
error have a Spearman correlation of 0.53: related, but not the same signal.

</details>

**Tests.** 64 pytest tests cover the features, point-in-time correctness, leakage detection (including that
`lag_days=0` is caught), metrics, clustering rules, quantile calibration and non-crossing, input validation,
UTF-8 file handling, the theme and the app endpoints. Synthetic data appears only in test fixtures and is
labelled as such.

```bash
.venv/bin/python -m pytest          # Windows: .venv\Scripts\python -m pytest
.venv/bin/python -m ruff check .
```

Seven executed notebooks in [`notebooks/`](notebooks) walk through data quality, features, model comparison,
reliability, clustering, explainability and business insights. They are generated by
`scripts/build_notebooks.py` from the artifacts, so they stay in sync with the code.

## 📚 Code documentation

Every Python module, class and function, and the JavaScript files, carry Doxygen comments (`"""!` docstrings
with `@brief`, `@param`, `@return` and `@throws`). Build the HTML reference with
[Doxygen](https://www.doxygen.nl/download.html):

| OS | Install | Build |
|---|---|---|
| Windows | `winget install DimitriVanHeesch.Doxygen` | `doxygen Doxyfile` |
| macOS | `brew install doxygen` | `doxygen Doxyfile` |
| Debian / Ubuntu | `sudo apt install doxygen` | `doxygen Doxyfile` |

Open `docs/api/html/index.html`. The output folder is git-ignored, and the build runs with zero warnings.

## 📁 Project layout

```text
app/                 Flask app: routes (pages, api), services (artifacts, prediction, validation),
                     templates, static (JS, CSS, bundled plotly.min.js)
artifacts/           Trained, versioned artifacts (models, metrics, figures, app payloads) + LATEST
configs/config.yaml  Every threshold, window, split date and search space
src/
  data/              Loader and quality audit
  features/          Time, geometry + H3, point-in-time history, leakage audit, feature catalog
  geospatial/        Taxi-zone naming, zone profiles, K-Means / DBSCAN
  models/            Model comparison, tuning, quantile + conformal, experiments, artifact store
  evaluation/        Metrics, segment reliability, ETA simulation
  explainability/    TreeSHAP global and local
  pipeline/          Stage orchestration, app payloads, static figures
notebooks/           Seven executed analysis notebooks
scripts/             Notebook builder, smoke test
tests/               Unit and app tests
docs/                Architecture, design decisions, deployment, diagrams, screenshots
run.py               CLI: setup-data | pipeline | serve
setup.ps1, setup.sh  One-command setup
run.ps1, run.sh      Start, wait for health, open the browser
Dockerfile           CPU-only, non-root image from the same lock
docker-compose.yml   Healthcheck, read-only artifacts volume, localhost-only port
.github/workflows/   CI matrix + Docker check (ci.yml), GHCR image publishing (publish.yml)
requirements.in      Direct dependencies; requirements.txt is the universal lock
```

More detail: [architecture](docs/ARCHITECTURE.md) · [design decisions](docs/DESIGN_DECISIONS.md) ·
[deployment](docs/DEPLOYMENT.md).

## 🚧 Limitations

> [!WARNING]
> This is a portfolio project on public 2016 data. It has not been deployed in a marketplace, and it makes no
> claim about real operational or financial impact.

- **Old, single-city data.** Six months of 2016 NYC yellow cabs. Ride-hail, delivery and post-2020 traffic may behave differently.
- **No route, traffic or weather data.** Distances are straight-line or street-grid estimates. Events such as the January 2016 blizzard are invisible to the model.
- **Duration is meter time,** not door to door. Pickup wait, routing and cancellations are out of scope.
- **The holdout is one month,** and the backtest shows error rising from March to May. A real system would need monitoring and regular refits.
- **Long trips are biased low** (about −8%), and P90 under-covers trips over 20 km.
- **Clusters are descriptive.** They are not validated against an outside ground truth.
- **SHAP explains the model, not the city.** It is not a causal effect on travel time.
- **The simulation is a replay.** It assumes riders and drivers do not react to quotes.
- **The models were trained on Python 3.11** (see the model card) and are loaded on 3.13 with the same pinned library versions. Retraining on 3.13 would remove that gap.
- **Maps and fonts need an internet connection** (CARTO tiles, Google Fonts). Charts and predictions work offline.
- **Apple Silicon on macOS 13 is not supported:** pyproj has no wheel for it (macOS 14+ is fine).

## 📄 License

[MIT](LICENSE) © 2026 nitya

<p align="center"><sub>Built by nitya</sub></p>
