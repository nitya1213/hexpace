"""Flask application factory."""

from __future__ import annotations

import warnings
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from app.routes.api import api_bp
from app.routes.pages import pages_bp
from app.services.artifacts import ArtifactService, ArtifactsNotReady
from app.services.prediction import PredictionService
from src.utils.config import Config, load_config
from src.utils.logging import get_logger

logger = get_logger(__name__)

warnings.filterwarnings("ignore", message=r".*encountered in matmul", category=RuntimeWarning)

NAV = [
    {"endpoint": "pages.overview", "label": "Mobility Overview", "icon": "radar", "key": "overview"},
    {"endpoint": "pages.trip", "label": "Trip Intelligence", "icon": "route", "key": "trip"},
    {"endpoint": "pages.zones", "label": "Mobility Zones", "icon": "hex", "key": "zones"},
    {"endpoint": "pages.reliability", "label": "Reliability", "icon": "pulse", "key": "reliability"},
    {"endpoint": "pages.model", "label": "Model Insights", "icon": "brain", "key": "model"},
    {"endpoint": "pages.docs", "label": "Documentation", "icon": "book", "key": "docs"},
]


def create_app(config: Config | None = None, artifacts: ArtifactService | None = None) -> Flask:
    root = Path(__file__).parent
    app = Flask(__name__, template_folder=str(root / "templates"), static_folder=str(root / "static"))
    app.json.sort_keys = False
    config = config or load_config()

    store = artifacts or ArtifactService(config)
    app.extensions["artifacts"] = store
    app.extensions["predictor"] = PredictionService(store)

    app.register_blueprint(pages_bp)
    app.register_blueprint(api_bp, url_prefix="/api")

    @app.context_processor
    def inject_globals():
        card = store.model_card if store.ready else None
        return {"nav": NAV, "artifacts_ready": store.ready, "version": store.version, "card": card}

    @app.errorhandler(ArtifactsNotReady)
    def not_ready(exc):
        if request.path.startswith("/api/"):
            return jsonify({"error": "artifacts_not_ready", "message": str(exc)}), 503
        return render_template("setup.html", active="setup"), 503

    @app.errorhandler(404)
    def not_found(_):
        if request.path.startswith("/api/"):
            return jsonify({"error": "not_found"}), 404
        return render_template("error.html", active=None, code=404, message="This page does not exist."), 404

    @app.errorhandler(500)
    def server_error(exc):
        logger.exception("Unhandled error: %s", exc)
        if request.path.startswith("/api/"):
            return jsonify({"error": "internal_error"}), 500
        return render_template("error.html", active=None, code=500, message="Something went wrong."), 500

    return app
