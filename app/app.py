"""!
@file app/app.py
@brief Flask application factory.

Builds the Flask app, stores the artifact and prediction services in `app.extensions`, registers
the page and API blueprints, adds navigation and model-card data to every template, and turns
missing artifacts, 404 and 500 errors into JSON responses (under `/api/`) or HTML error pages.

@author nitya
"""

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
    """!
    @brief Create and configure the Flask application.

    Templates and static files come from `app/templates` and `app/static`; JSON responses keep
    their key order (`sort_keys = False`). The artifact store is saved as
    `app.extensions["artifacts"]` and a `PredictionService` built on it as
    `app.extensions["predictor"]`. The page blueprint is mounted at `/` and the API blueprint at
    `/api`. Error handlers turn `ArtifactsNotReady` into 503 (JSON `artifacts_not_ready` or the
    `setup.html` page), 404 into JSON `not_found` or `error.html`, and 500 into JSON
    `internal_error` or `error.html` (the error is logged first).
    @param config Project configuration; loaded with `load_config()` when None.
    @param artifacts Artifact service to serve from (tests pass one that points at an empty
           directory); a new `ArtifactService(config)` is created when None.
    @return The configured Flask application.
    @throws None. Errors from `load_config()` or `ArtifactService` (for example a missing config
            file) propagate.
    """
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
        """!
        @brief Template context processor: add navigation and artifact status to every template.
        @return Dict with `nav` (the `NAV` entries), `artifacts_ready`, `version` (artifact version
                or None) and `card` (the model card, or None when no artifacts are published).
        @throws None.
        """
        card = store.model_card if store.ready else None
        return {"nav": NAV, "artifacts_ready": store.ready, "version": store.version, "card": card}

    @app.errorhandler(ArtifactsNotReady)
    def not_ready(exc):
        """!
        @brief Error handler for `ArtifactsNotReady`: no trained artifacts are published yet.
        @param exc The `ArtifactsNotReady` exception; its message is returned to API clients.
        @return For `/api/` paths a JSON body `{"error": "artifacts_not_ready", "message": ...}` with
                HTTP 503; for other paths the rendered `setup.html` page with HTTP 503.
        @throws None.
        """
        if request.path.startswith("/api/"):
            return jsonify({"error": "artifacts_not_ready", "message": str(exc)}), 503
        return render_template("setup.html", active="setup"), 503

    @app.errorhandler(404)
    def not_found(_):
        """!
        @brief Error handler for HTTP 404 Not Found.
        @param _ The `NotFound` exception (unused).
        @return For `/api/` paths JSON `{"error": "not_found"}` with HTTP 404; for other paths
                `error.html` (code 404, "This page does not exist.") with HTTP 404.
        @throws None.
        """
        if request.path.startswith("/api/"):
            return jsonify({"error": "not_found"}), 404
        return render_template("error.html", active=None, code=404, message="This page does not exist."), 404

    @app.errorhandler(500)
    def server_error(exc):
        """!
        @brief Error handler for HTTP 500: log the error with its traceback, then return an error response.
        @param exc The unhandled error passed by Flask.
        @return For `/api/` paths JSON `{"error": "internal_error"}` with HTTP 500; for other paths
                `error.html` (code 500, "Something went wrong.") with HTTP 500.
        @throws None.
        """
        logger.exception("Unhandled error: %s", exc)
        if request.path.startswith("/api/"):
            return jsonify({"error": "internal_error"}), 500
        return render_template("error.html", active=None, code=500, message="Something went wrong."), 500

    return app
