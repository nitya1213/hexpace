# Architecture

hexpace has two halves that only meet through files: a **training pipeline** that writes versioned
artifacts, and a **Flask app** that reads them. The app never trains, and the pipeline never serves.

![Architecture](images/architecture.png)

## Components

| Component | Code | Job |
|---|---|---|
| CLI | `run.py` | `setup-data` (unpack Kaggle zip, fetch the TLC shapefile), `pipeline` (train), `serve` (web app) |
| Config | `configs/config.yaml`, `src/utils/config.py` | Every threshold, split date, window and search space. Its hash is part of the artifact version |
| Data | `src/data/` | Load `train.csv`; run the ordered quality rules (input rules vs label rules) |
| Features | `src/features/` | Time, geometry, H3 cells, point-in-time history, feature catalog, leakage audit |
| Models | `src/models/` | Model comparison, tuning, quantile ensemble with conformal offsets, experiments, artifact store |
| Evaluation | `src/evaluation/` | Metrics, segment reliability, ETA buffer simulation |
| Geospatial | `src/geospatial/` | Name H3 cells with TLC zones, profile zones, K-Means and DBSCAN |
| Explainability | `src/explainability/` | TreeSHAP global and local explanations |
| Pipeline | `src/pipeline/` | Stage order, app payloads, static figures |
| Web app | `app/` | Flask factory, page and API blueprints, artifact, prediction and validation services, templates, JS |

## Training flow

![Pipeline stages](images/pipeline_flow.png)

1. `new_run()` creates a version name `v<UTC timestamp>-<config hash>`.
2. Each stage in `src/pipeline/stages.py` reads what earlier stages produced and writes into
   `artifacts/{models,metrics,visualizations,app}/<version>/`.
3. A model card (`model_card.json`) records the data fingerprint, config hash, library versions, splits,
   metrics, history snapshot date and runtime.
4. `ArtifactRun.publish()` writes `artifacts/LATEST` last. If any stage fails, `LATEST` still names the
   previous good version, so a broken run never reaches the app.

## Artifact layout

```text
artifacts/
  LATEST                          one line: the version the app serves
  models/<version>/               joblib: point_model, quantile_ensemble, history_snapshot,
                                  route_observed_stats; model_card.json
  metrics/<version>/              JSON: data_quality, leakage_audit, experiments, intervals,
                                  eta_simulation, model_card
  visualizations/<version>/       static PNG figures (served at /figures/<name>.png)
  app/<version>/                  pre-aggregated JSON payloads, one per page or API
```

The models are joblib pickles, so they only load with the exact library versions in the model card.
`requirements.in` pins numpy, scikit-learn, xgboost, lightgbm and shap to those versions.

## Serving flow

![Prediction flow](images/prediction_flow.png)

- `create_app()` builds one `ArtifactService` (reads `LATEST` at startup) and one `PredictionService`.
- Payloads and models load on first use and are then cached for the life of the process. Payload loading
  is guarded by a lock, so concurrent first requests do not load the same file twice.
- `POST /api/predict` checks the body is a JSON object (400), that artifacts exist (503), then validates
  each field (422). The request is turned into a one-row frame and run through the **same feature code as
  training**, with history taken from the frozen snapshot (as of 2016-07-02).
- The response combines the point model, the calibrated quantiles, TreeSHAP contributions, the trip at all
  24 departure hours, and zone and route context.
- Error handlers return JSON under `/api/` and HTML pages elsewhere: 503 (setup screen), 404 and 500.

## Front end

Server-rendered Jinja templates with plain JavaScript per page (`app/static/js/`) and a vendored
`plotly.min.js`. There is no bundler or build step. Theme colours live in CSS variables, and the chart code
reads the same variables, so light and dark themes stay in sync. Web fonts come from Google Fonts and map
tiles from CARTO, so maps need an internet connection.

## Configuration at run time

| Variable | Default | Used by |
|---|---|---|
| `MMI_HOST` | `127.0.0.1` | `run.py serve --host` |
| `MMI_PORT` | `5055` | `run.py serve --port`, smoke test |
| `MMI_DEBUG` | `0` | `run.py serve --debug` |

`run.ps1` and `run.sh` read these from `.env` as plain `KEY=VALUE` lines (the file is never executed).
Command-line options win over `.env`.

## Related

- [Design decisions](DESIGN_DECISIONS.md): why it is built this way.
- [Deployment](DEPLOYMENT.md): local scripts, Docker, GHCR images and CI.
