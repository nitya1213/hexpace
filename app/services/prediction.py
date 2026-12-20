"""Trip-level inference: point ETA, calibrated quantiles, departure-time profile and SHAP."""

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
    def __init__(self, artifacts: ArtifactService):
        self.artifacts = artifacts

    @cached_property
    def explainer(self) -> ShapExplainer:
        return ShapExplainer(self.artifacts.point_model)

    @cached_property
    def _zone_lookup(self) -> dict[str, dict]:
        return {z["h3"]: z for z in self.artifacts.payload("zones")["zones"]}

    def _frame(self, req: TripRequest, hours: list[int] | None = None) -> pd.DataFrame:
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
        return build_request_features(raw, self.artifacts.config, self.artifacts.history_snapshot)

    def _zone(self, X: pd.DataFrame, side: str) -> dict:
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
        res = self.artifacts.model_card["h3"]["route_resolution"]
        key = (int(X[f"pickup_h3_r{res}"].iloc[0]), int(X[f"dropoff_h3_r{res}"].iloc[0]))
        stats = self.artifacts.route_stats
        if key not in stats.index:
            return None
        row = stats.loc[key]
        return {k: float(row[k]) for k in ("p10", "p25", "p50", "p75", "p90")} | {"n": int(row["n"])}

    def predict(self, req: TripRequest) -> dict:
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
