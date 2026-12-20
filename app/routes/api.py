"""JSON API backed exclusively by trained artifacts."""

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
    return current_app.extensions["artifacts"]


def _register_payload(path: str, name: str) -> None:
    def view():
        resp = jsonify(_store().payload(name))
        resp.headers["Cache-Control"] = "public, max-age=600"
        return resp

    view.__name__ = f"payload_{name}"
    api_bp.add_url_rule(f"/{path}", view_func=view)


for _path, _name in PAYLOAD_ENDPOINTS.items():
    _register_payload(_path, _name)


@api_bp.route("/health")
def health():
    store = _store()
    return jsonify({"status": "ok" if store.ready else "setup_required", "version": store.version})


@api_bp.route("/examples")
def examples():
    data = _store().payload("examples")
    summary = [
        {k: e[k] for k in ("id", "pickup_datetime", "pickup_zone", "dropoff_zone", "distance_km", "actual_s", "pred_s")}
        for e in data["examples"]
    ]
    return jsonify({"base_seconds": data["base_seconds"], "examples": summary})


@api_bp.route("/examples/<int:example_id>")
def example(example_id: int):
    data = _store().payload("examples")
    if not 0 <= example_id < len(data["examples"]):
        return jsonify({"error": "not_found"}), 404
    return jsonify({"base_value_log": data["base_value_log"], **data["examples"][example_id]})


@api_bp.route("/predict", methods=["POST"])
def predict():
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
