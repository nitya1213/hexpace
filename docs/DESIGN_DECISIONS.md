# Design decisions

Each entry gives the decision, why it was made, and what it costs. Numbers come from artifact
`v20261128-180849-1482c0`.

## Validation and leakage

**Split by time, not at random.** Fit on Jan 29 – Apr 16, early-stop on Apr 17–30, select and calibrate on
May, score June once. A random split estimated RMSLE 0.297 but the model scored 0.313 on June; the temporal
estimate (0.314) landed within 0.002 of the real future error (0.316).
*Cost:* less training data per decision, and January is spent as history warm-up.

**Separate early-stopping window.** Boosted models pick their tree count on late April, so May is never used
twice. *Cost:* two weeks fewer for fitting; the final refit adds them back.

**Point-in-time history keyed by drop-off date.** A trip counts towards history only once it has finished,
with a 1-day lag over 28 days. A label-scrambling audit (476,502 future labels shuffled, zero feature change)
and a unit test that `lag_days=0` *is* caught keep it honest.
*Cost:* history is one day stale at serving time; the app uses a frozen snapshot as of 2016-07-02.

**Two scores for June.** "Clean" (0.310) drops trips that fail label rules; "input-valid" (0.368) keeps
them, because a live system cannot filter on a duration it does not know. Both are reported.

## Modelling

**`log1p` target.** RMSLE 0.3143 vs 0.3289 on raw seconds. Raw seconds wins RMSE (326 vs 330 s) because long
trips dominate it, but the business question is relative error across short and long trips.

**LightGBM.** It beat XGBoost by a small margin after tuning (0.3089 vs 0.3101 on May) and trains in
reasonable time on 650k rows. All five families were compared on equal samples first.

**H3 r9 cells with r8 routes, chosen by experiment.** r9 scored 0.3143 vs 0.3196 for r6. Finer cells win
because the m-estimate (m = 20) shrinks sparse cells toward the prior.

**Quantile models plus split-conformal offsets.** Raw quantile models were off (P90 covered 86.1%). A
one-sided offset per quantile, estimated on May, brought June to 90.3%. Rows are sorted so quantiles never
cross. *Cost:* coverage is right on average, not per segment; 20+ km trips are under-covered (84.8%).

**K-Means with a stability rule.** k is the best silhouette among solutions with bootstrap ARI ≥ 0.8 and no
cluster under 3% of zones (k = 3). DBSCAN could not segment the city (one core held 97% of zones), so it only
flags atypical zones. Model error is overlaid after clustering, never used as an input.

**Generated, not hand-written, names and insights.** Cluster names come from each centroid's most distinctive
features, and the overview insight cards are computed from the artifacts, so text cannot drift from the numbers.

## Engineering

**Versioned folders and a JSON model card instead of MLflow.** One machine and one pipeline do not need a
tracking server. `LATEST` is written last, so a failed run never reaches the app.
*Cost:* no UI for comparing runs; MLflow would be worth it with more people or scheduled retraining.

**Commit the trained artifacts (57 MB).** Anyone can run the app straight after setup, without the Kaggle data
or a 45-minute training run. *Cost:* repo size, and models are tied to exact library versions.

**Read-only app with a setup screen.** Without artifacts every page answers 503 with instructions instead of
placeholder charts, so the app never shows numbers the pipeline did not produce.

**Exact pins for pickled-model libraries, one universal lock.** numpy, scikit-learn, xgboost, lightgbm and shap
are pinned to the training versions. `requirements.txt` is a `uv pip compile --universal` lock, so Windows,
macOS and Linux install the same versions from wheels. h3, pyproj and nbconvert are capped where newer releases
dropped wheels for Intel Macs or macOS 13.

**uv for environments.** uv installs the pinned Python (3.13) itself, so setup does not depend on what Python the
machine has. Python 3.14 is not possible yet: numpy 2.2.6 has no 3.14 wheels.

**No front-end build.** Plain JavaScript and a vendored Plotly keep the app a single Python process with nothing
to compile. *Cost:* no type checking or bundling for the JavaScript.

**Stricter input validation than the model needs.** `passenger_count` and `vendor_id` reject `2.9`, `"2.9"` and
`true` instead of truncating them, so a client bug shows up as a 422 rather than a silently different prediction.
