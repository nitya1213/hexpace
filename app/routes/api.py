"""!
@file app/routes/api.py
@brief JSON API backed exclusively by trained artifacts.

Mounted under `/api` by the app factory. The read-only endpoints in `PAYLOAD_ENDPOINTS` serve the
precomputed JSON payloads of the published artifact version; `/health`, `/examples`,
`/examples/{example_id}` and `POST /predict` are defined below. When no artifacts are published,
the endpoints that need them raise `ArtifactsNotReady`, which the app turns into HTTP 503.

@author nitya
"""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify, request

from app.services.artifacts import ArtifactsNotReady
from app.services.validation import ValidationError, validate_trip
from src.utils.logging import get_logger

logger = get_logger(__name__)
api_bp = Blueprint("api", __name__)

PAYLOAD_ENDPOINTS = {
    "overview": "overview",
    "zones": "zones",
    "zones/geojson": "zones_geojson",
    "routes": "routes",
    "clusters": "clusters",
    "reliability": "reliability",
    "model": "model",
}


def _store():
    """!
    @brief Return the app's `ArtifactService`.
    @return The `ArtifactService` stored in `current_app.extensions["artifacts"]`.
    @throws None.
    """
    return current_app.extensions["artifacts"]


def _register_payload(path: str, name: str) -> None:
    """!
    @brief Register a GET endpoint that returns one artifact payload as JSON.

    The view is named `payload_{name}` so each registered endpoint gets a unique name.
    @param path URL path below the blueprint prefix, e.g. `zones/geojson` (served at `/api/zones/geojson`).
    @param name Payload name passed to `ArtifactService.payload`, e.g. `zones_geojson`.
    @return None.
    @throws None.
    """

    def view():
        """!
        @brief GET `/api/{path}`: return the `{name}` payload of the published artifact version.

        The response may be cached for 10 minutes (`Cache-Control: public, max-age=600`).
        @return JSON response with the payload and HTTP 200.
        @throws ArtifactsNotReady If no artifacts are published (the app answers HTTP 503).
        """
        resp = jsonify(_store().payload(name))
        resp.headers["Cache-Control"] = "public, max-age=600"
        return resp

    view.__name__ = f"payload_{name}"
    api_bp.add_url_rule(f"/{path}", view_func=view)


for _path, _name in PAYLOAD_ENDPOINTS.items():
    _register_payload(_path, _name)


@api_bp.route("/health")
def health():
    """!
    @brief GET `/api/health`: report whether trained artifacts are available.
    @return JSON `{"status": "ok" | "setup_required", "version": ...}` with HTTP 200; `version` is
            None when no artifacts are published.
    @throws None.
    """
    store = _store()
    return jsonify({"status": "ok" if store.ready else "setup_required", "version": store.version})


@api_bp.route("/examples")
def examples():
    """!
    @brief GET `/api/examples`: list the precomputed example trips in short form.
    @return JSON with `base_seconds` and `examples`, where each example keeps only `id`,
            `pickup_datetime`, `pickup_zone`, `dropoff_zone`, `distance_km`, `actual_s` and
            `pred_s`; HTTP 200.
    @throws ArtifactsNotReady If no artifacts are published (the app answers HTTP 503).
    """
    data = _store().payload("examples")
    summary = [
        {k: e[k] for k in ("id", "pickup_datetime", "pickup_zone", "dropoff_zone", "distance_km", "actual_s", "pred_s")}
        for e in data["examples"]
    ]
    return jsonify({"base_seconds": data["base_seconds"], "examples": summary})


@api_bp.route("/examples/<int:example_id>")
def example(example_id: int):
    """!
    @brief GET `/api/examples/{example_id}`: return one example trip with its full explanation.
    @param example_id Position of the example in the `examples` list (0-based).
    @return JSON with `base_value_log` plus every field of the example and HTTP 200, or
            `{"error": "not_found"}` with HTTP 404 when the index is out of range.
    @throws ArtifactsNotReady If no artifacts are published (the app answers HTTP 503).
    """
    data = _store().payload("examples")
    if not 0 <= example_id < len(data["examples"]):
        return jsonify({"error": "not_found"}), 404
    return jsonify({"base_value_log": data["base_value_log"], **data["examples"][example_id]})


@api_bp.route("/predict", methods=["POST"])
def predict():
    """!
    @brief POST `/api/predict`: validate a trip request and return its prediction.

    The body must be a JSON object with the fields checked by `validate_trip`. The JSON check runs
    first, then the artifact check, then field validation.
    @return JSON result of `PredictionService.predict` with HTTP 200; `{"error": "invalid_json"}`
            with HTTP 400 when the body is not a JSON object; `{"error": "validation_error",
            "fields": {...}}` with HTTP 422 when a field is invalid.
    @throws ArtifactsNotReady If no artifacts are published (the app answers HTTP 503).
    """
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "invalid_json", "message": "Send a JSON object."}), 400
    if not _store().ready:
        raise ArtifactsNotReady("Models have not been trained yet. Run `python run.py pipeline`.")
    try:
        trip = validate_trip(payload, _store().config)
    except ValidationError as exc:
        return jsonify({"error": "validation_error", "fields": exc.errors}), 422
    result = current_app.extensions["predictor"].predict(trip)
    return jsonify(result)
