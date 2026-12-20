"""!
@file app/routes/pages.py
@brief Server-rendered page shells; data is fetched client-side from the JSON API.

Every page needs published artifacts: without them the views raise `ArtifactsNotReady`, which the
app turns into the HTTP 503 setup page. Also serves the pipeline's PNG figures.

@author nitya
"""

from __future__ import annotations

from flask import Blueprint, abort, current_app, render_template, send_file

from app.services.artifacts import ArtifactsNotReady

pages_bp = Blueprint("pages", __name__)


def _store():
    """!
    @brief Return the app's `ArtifactService`.
    @return The `ArtifactService` stored in `current_app.extensions["artifacts"]`.
    @throws None.
    """
    return current_app.extensions["artifacts"]


def _page(template: str, active: str, **ctx):
    """!
    @brief Render a page template, but only when trained artifacts are available.
    @param template Template file name, e.g. `overview.html`.
    @param active Navigation key of the page, used to highlight the current menu entry.
    @param ctx Extra template variables.
    @return The rendered HTML.
    @throws ArtifactsNotReady If no artifacts are published (the app answers HTTP 503).
    """
    if not _store().ready:
        raise ArtifactsNotReady("Models have not been trained yet.")
    return render_template(template, active=active, **ctx)


@pages_bp.route("/")
def overview():
    """!
    @brief GET `/`: Mobility Overview page.
    @return Rendered `overview.html` with HTTP 200.
    @throws ArtifactsNotReady If no artifacts are published (the app answers HTTP 503).
    """
    return _page("overview.html", "overview")


@pages_bp.route("/trip")
def trip():
    """!
    @brief GET `/trip`: Trip Intelligence page (trip prediction form).
    @return Rendered `trip.html` with HTTP 200.
    @throws ArtifactsNotReady If no artifacts are published (the app answers HTTP 503).
    """
    return _page("trip.html", "trip")


@pages_bp.route("/zones")
def zones():
    """!
    @brief GET `/zones`: Mobility Zones page.
    @return Rendered `zones.html` with HTTP 200.
    @throws ArtifactsNotReady If no artifacts are published (the app answers HTTP 503).
    """
    return _page("zones.html", "zones")


@pages_bp.route("/reliability")
def reliability():
    """!
    @brief GET `/reliability`: Reliability page.
    @return Rendered `reliability.html` with HTTP 200.
    @throws ArtifactsNotReady If no artifacts are published (the app answers HTTP 503).
    """
    return _page("reliability.html", "reliability")


@pages_bp.route("/model")
def model():
    """!
    @brief GET `/model`: Model Insights page.
    @return Rendered `model.html` with HTTP 200.
    @throws ArtifactsNotReady If no artifacts are published (the app answers HTTP 503).
    """
    return _page("model.html", "model")


@pages_bp.route("/docs")
def docs():
    """!
    @brief GET `/docs`: Documentation page, rendered on the server from the artifact payloads.

    Passes the `experiments` and `quality` sections of the `model` payload and the `intervals`
    section of the `reliability` payload to the template as `exp`, `quality` and `intervals`.
    @return Rendered `docs.html` with HTTP 200.
    @throws ArtifactsNotReady If no artifacts are published (the app answers HTTP 503).
    """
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
    """!
    @brief GET `/figures/{name}.png`: serve a figure listed in the `figures` payload.
    @param name Figure name (key in the `figures` payload), without the `.png` extension.
    @return The PNG file (`image/png`, cacheable for one hour) with HTTP 200.
    @throws NotFound If the figure is not listed or its file is missing (HTTP 404, via `abort(404)`).
    @throws ArtifactsNotReady If no artifacts are published (the app answers HTTP 503).
    """
    path = _store().figure_path(name)
    if path is None:
        abort(404)
    return send_file(path, mimetype="image/png", max_age=3600)
