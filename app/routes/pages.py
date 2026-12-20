"""Server-rendered page shells; data is fetched client-side from the JSON API."""

from __future__ import annotations

from flask import Blueprint, abort, current_app, render_template, send_file

from app.services.artifacts import ArtifactsNotReady

pages_bp = Blueprint("pages", __name__)


def _store():
    return current_app.extensions["artifacts"]


def _page(template: str, active: str, **ctx):
    if not _store().ready:
        raise ArtifactsNotReady("Models have not been trained yet.")
    return render_template(template, active=active, **ctx)


@pages_bp.route("/")
def overview():
    return _page("overview.html", "overview")


@pages_bp.route("/trip")
def trip():
    return _page("trip.html", "trip")


@pages_bp.route("/zones")
def zones():
    return _page("zones.html", "zones")


@pages_bp.route("/reliability")
def reliability():
    return _page("reliability.html", "reliability")


@pages_bp.route("/model")
def model():
    return _page("model.html", "model")


@pages_bp.route("/docs")
def docs():
    store = _store()
    if not store.ready:
        raise ArtifactsNotReady("Models have not been trained yet.")
    model = store.payload("model")
    return _page(
        "docs.html",
        "docs",
        exp=model["experiments"],
        quality=model["quality"],
        intervals=store.payload("reliability")["intervals"],
    )


@pages_bp.route("/figures/<name>.png")
def figure(name: str):
    path = _store().figure_path(name)
    if path is None:
        abort(404)
    return send_file(path, mimetype="image/png", max_age=3600)
