"""!
@file app/services/prediction.py
@brief Trip-level inference: point ETA, calibrated quantiles, departure-time profile and SHAP.

@author nitya
"""

from __future__ import annotations

from functools import cached_property

import numpy as np
import pandas as pd

from app.services.artifacts import ArtifactService
from app.services.validation import TripRequest
from src.explainability.shap_analysis import ShapExplainer
from src.features.geo import cell_to_str
from src.features.pipeline import build_request_features

TRAINING_WINDOW = ("2016-01-01", "2016-06-30")


class PredictionService:
    """!
    @brief Turns a validated `TripRequest` into the full prediction response of `POST /api/predict`.
    @par Fields
    - `artifacts`: the `ArtifactService` that supplies models, payloads and the history snapshot.
    """

    def __init__(self, artifacts: ArtifactService):
        """!
        @brief Store the artifact service; nothing is loaded until the first prediction.
        @param artifacts Artifact service of the app.
        @throws None.
        """
        self.artifacts = artifacts

    @cached_property
    def explainer(self) -> ShapExplainer:
        """!
        @brief SHAP explainer for the point model (built once on first use).
        @return A `ShapExplainer` wrapping `artifacts.point_model`.
        @throws ArtifactsNotReady If no artifacts are published.
        """
        return ShapExplainer(self.artifacts.point_model)

    @cached_property
    def _zone_lookup(self) -> dict[str, dict]:
        """!
        @brief Zone profiles from the `zones` payload, keyed by H3 cell string (built once).
        @return Dict mapping `h3` to the zone record.
        @throws ArtifactsNotReady If no artifacts are published.
        """
        return {z["h3"]: z for z in self.artifacts.payload("zones")["zones"]}

    def _frame(self, req: TripRequest, hours: list[int] | None = None) -> pd.DataFrame:
        """!
        @brief Build a raw trip frame (Kaggle input columns) for the request.
        @param req Validated trip request.
        @param hours When None, one row at the requested pickup time. Otherwise one row per hour,
               on the same date, with the pickup time set to `{hour}:00`.
        @return DataFrame with `id`, `vendor_id`, `passenger_count`, `pickup_datetime` and the
                pickup/drop-off coordinates.
        @throws None.
        """
        times = (
            [req.pickup_datetime] if hours is None else [req.pickup_datetime.replace(hour=h, minute=0) for h in hours]
        )
        return pd.DataFrame(
            {
                "id": [f"req{i}" for i in range(len(times))],
                "vendor_id": req.vendor_id,
                "passenger_count": req.passenger_count,
                "pickup_datetime": pd.to_datetime(times),
                "pickup_latitude": req.pickup_lat,
                "pickup_longitude": req.pickup_lon,
                "dropoff_latitude": req.dropoff_lat,
                "dropoff_longitude": req.dropoff_lon,
            }
        )

    def _features(self, raw: pd.DataFrame) -> pd.DataFrame:
        """!
        @brief Compute model features for raw request rows using the frozen history snapshot.
        @param raw Frame built by `_frame`.
        @return Feature frame, which also carries the H3 cell columns used for zone and route lookups.
        @throws ArtifactsNotReady If no artifacts are published.
        """
        return build_request_features(raw, self.artifacts.config, self.artifacts.history_snapshot)

    def _zone(self, X: pd.DataFrame, side: str) -> dict:
        """!
        @brief Describe the pickup or drop-off zone of the first row.

        Uses the zone resolution from the model card (`h3.zone_resolution`, falling back to
        `h3.cell_resolution`).
        @param X Feature frame from `_features`.
        @param side `pickup` or `dropoff`.
        @return `{"h3": cell, "profiled": False}` when the cell has no zone profile; otherwise
                `profiled: True` plus `taxi_zone`, `borough`, `cluster`, `cluster_name`, `trips`,
                `median_duration_s`, `speed_variability`, `test_rmsle` and `test_uncertainty_ratio`.
        @throws KeyError If the H3 column for that side and resolution is missing.
        """
        h3 = self.artifacts.model_card["h3"]
        res = h3.get("zone_resolution", h3["cell_resolution"])
        cell = cell_to_str(int(X[f"{side}_h3_r{res}"].iloc[0]))
        z = self._zone_lookup.get(cell)
        if not z:
            return {"h3": cell, "profiled": False}
        keys = [
            "taxi_zone",
            "borough",
            "cluster",
            "cluster_name",
            "trips",
            "median_duration_s",
            "speed_variability",
            "test_rmsle",
            "test_uncertainty_ratio",
        ]
        return {"h3": cell, "profiled": True, **{k: z.get(k) for k in keys}}

    def _route_history(self, X: pd.DataFrame) -> dict | None:
        """!
        @brief Observed duration percentiles for the route of the first row.

        The route is the (pickup cell, drop-off cell) pair at `h3.route_resolution` of the model card.
        @param X Feature frame from `_features`.
        @return Dict with `p10`, `p25`, `p50`, `p75`, `p90` (seconds) and `n` (trip count), or None
                when the route has no observed statistics.
        @throws KeyError If the H3 route columns are missing.
        """
        res = self.artifacts.model_card["h3"]["route_resolution"]
        key = (int(X[f"pickup_h3_r{res}"].iloc[0]), int(X[f"dropoff_h3_r{res}"].iloc[0]))
        stats = self.artifacts.route_stats
        if key not in stats.index:
            return None
        row = stats.loc[key]
        return {k: float(row[k]) for k in ("p10", "p25", "p50", "p75", "p90")} | {"n": int(row["n"])}

    def predict(self, req: TripRequest) -> dict:
        """!
        @brief Predict the duration of one trip, with intervals, explanation and context.

        Adds a caveat when the pickup date is outside the Jan-Jun 2016 training window and when the
        route had fewer than 10 trips in the 28-day history snapshot.
        @param req Validated trip request.
        @return Dict with `input` (echoed request), `distance_km`, `grid_distance_km`,
                `prediction_s` (point prediction), `quantiles_s` (calibrated quantiles keyed by
                alpha as a string), `explanation` (SHAP contributions), `day_profile` (point and
                quantile predictions for each hour 0-23 of the same day), `route_history`,
                `pickup_zone`, `dropoff_zone`, `history_context`, `model` (name and version) and
                `caveats`. All durations are in seconds.
        @throws ArtifactsNotReady If no artifacts are published.
        """
        X = self._features(self._frame(req))
        point = float(self.artifacts.point_model.predict(X)[0])
        q = {str(a): float(v[0]) for a, v in self.artifacts.quantile_ensemble.predict(X).items()}
        explanation = self.explainer.explain_row(X)

        hours = list(range(24))
        X_day = self._features(self._frame(req, hours))
        day_point = self.artifacts.point_model.predict(X_day)
        day_q = self.artifacts.quantile_ensemble.predict(X_day)

        snapshot = self.artifacts.history_snapshot
        caveats = []
        start, end = pd.Timestamp(TRAINING_WINDOW[0]), pd.Timestamp(TRAINING_WINDOW[1]) + pd.Timedelta(days=1)
        if not start <= pd.Timestamp(req.pickup_datetime) < end:
            caveats.append(
                "Pickup date is outside the Jan-Jun 2016 training window; calendar effects "
                "(season, holidays, network changes) are extrapolated."
            )
        route_n = float(np.expm1(X["hist_route_log_n"].iloc[0]))
        if route_n < 10:
            caveats.append(
                f"Sparse route history ({route_n:.0f} trips in the 28-day snapshot); "
                "the prediction leans on geometry and zone-level patterns."
            )

        return {
            "input": {
                "pickup_lat": req.pickup_lat,
                "pickup_lon": req.pickup_lon,
                "dropoff_lat": req.dropoff_lat,
                "dropoff_lon": req.dropoff_lon,
                "pickup_datetime": req.pickup_datetime.strftime("%Y-%m-%d %H:%M"),
                "passenger_count": req.passenger_count,
                "vendor_id": req.vendor_id,
            },
            "distance_km": req.distance_km,
            "grid_distance_km": float(X["grid_distance_km"].iloc[0]),
            "prediction_s": point,
            "quantiles_s": q,
            "explanation": explanation,
            "day_profile": {
                "hours": hours,
                "point_s": day_point.round(1).tolist(),
                **{f"q{int(round(a * 100))}_s": v.round(1).tolist() for a, v in day_q.items()},
            },
            "route_history": self._route_history(X),
            "pickup_zone": self._zone(X, "pickup"),
            "dropoff_zone": self._zone(X, "dropoff"),
            "history_context": {
                "snapshot_as_of": str(pd.Timestamp(snapshot["as_of"]).date()),
                "route_trips_28d": route_n,
                "pickup_zone_trips_28d": float(np.expm1(X["hist_pickup_zone_log_n"].iloc[0])),
            },
            "model": {"name": self.artifacts.point_model.name, "version": self.artifacts.version},
            "caveats": caveats,
        }
