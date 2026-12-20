# hexpace code documentation {#mainpage}

API reference for **hexpace**: a trip-duration model with calibrated P10–P90 ranges and H3
mobility zones, trained on 1.46 million NYC taxi trips and served by a Flask app.

| Package | What it holds |
|---|---|
| `src/data` | Raw data loading and the rule-based quality audit |
| `src/features` | Geometry, time, H3 and point-in-time history features; the leakage audit |
| `src/models` | Model factories, experiments, quantile ensemble with conformal offsets, artifact store |
| `src/evaluation` | Regression and interval metrics, segment reliability, ETA buffer simulation |
| `src/geospatial` | Taxi-zone naming, zone profiles, K-Means / DBSCAN regimes |
| `src/explainability` | TreeSHAP global and local explanations |
| `src/pipeline` | Training orchestration, app payloads and static figures |
| `app` | Flask factory, routes, artifact / prediction / validation services, browser JavaScript |
| `scripts`, `tests` | Notebook builder, smoke test, unit and app tests |

Start with `src/pipeline/train_pipeline.py` (training) or `app/services/prediction.py` (serving).
The project README has the architecture diagrams and the setup guide.
