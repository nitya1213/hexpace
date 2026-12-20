"""!
@file tests/test_app.py
@brief Flask smoke tests: an untrained install must show setup guidance; a trained one must serve real artifacts.

Tests marked `trained` are skipped when no artifact version is published.

@author nitya
"""

import pytest

from app.app import create_app
from app.services.artifacts import ArtifactService
from src.models.artifacts import latest_version
from src.utils.config import load_config

PAGES = ["/", "/trip", "/zones", "/reliability", "/model", "/docs"]
APIS = [
    "/api/overview",
    "/api/zones",
    "/api/zones/geojson",
    "/api/routes",
    "/api/clusters",
    "/api/reliability",
    "/api/model",
    "/api/examples",
    "/api/health",
]


@pytest.fixture
def empty_client(tmp_path):
    """!
    @brief Fixture: test client of an app whose artifacts directory is empty (untrained install).
    @param tmp_path pytest temporary directory used as `paths.artifacts_dir`.
    @return Flask test client.
    @throws None.
    """
    config = load_config(overrides={"paths": {"artifacts_dir": str(tmp_path)}})
    app = create_app(config, ArtifactService(config))
    app.testing = True
    return app.test_client()


def test_untrained_pages_show_setup(empty_client):
    """!
    @brief Without artifacts, every page answers HTTP 503 with the setup page that mentions `run.py pipeline`.
    @param empty_client Client of an untrained app.
    @return None.
    @throws AssertionError If a page does not return 503 or lacks the setup instructions.
    """
    for page in PAGES:
        res = empty_client.get(page)
        assert res.status_code == 503, page
        assert b"run.py pipeline" in res.data


def test_untrained_api_returns_503_json(empty_client):
    """!
    @brief Without artifacts, a payload endpoint answers HTTP 503 JSON and `POST /api/predict` answers 503.
    @param empty_client Client of an untrained app.
    @return None.
    @throws AssertionError If a status code is not 503 or the payload response is not JSON.
    """
    res = empty_client.get("/api/overview")
    assert res.status_code == 503 and res.is_json
    res = empty_client.post("/api/predict", json={"pickup_lat": 40.75})
    assert res.status_code == 503


trained = pytest.mark.skipif(
    latest_version(load_config().path("artifacts_dir")) is None,
    reason="no trained artifacts; run `python run.py pipeline`",
)


@pytest.fixture(scope="module")
def client():
    """!
    @brief Module fixture: test client of the app with the default config (real published artifacts).
    @return Flask test client.
    @throws None.
    """
    app = create_app()
    app.testing = True
    return app.test_client()


@trained
def test_pages_and_apis(client):
    """!
    @brief With artifacts, every page and GET API endpoint answers HTTP 200 and an unknown URL answers 404.
    @param client Client of the trained app.
    @return None.
    @throws AssertionError If a URL returns an unexpected status code.
    """
    for url in PAGES + APIS:
        assert client.get(url).status_code == 200, url
    assert client.get("/nope").status_code == 404


@trained
def test_predict_returns_consistent_quantiles(client):
    """!
    @brief `POST /api/predict` for Times Square to JFK at evening peak returns a plausible, consistent result.

    Checks HTTP 200, ordered quantiles (q10 <= q50 <= q80 <= q90), a point prediction between
    600 and 6000 s, a 24-hour day profile and a non-empty SHAP explanation.
    @param client Client of the trained app.
    @return None.
    @throws AssertionError If any of these checks fails.
    """
    res = client.post(
        "/api/predict",
        json={
            "pickup_lat": 40.758,
            "pickup_lon": -73.9855,
            "dropoff_lat": 40.6413,
            "dropoff_lon": -73.7781,
            "pickup_datetime": "2016-06-15T17:30",
            "passenger_count": 1,
            "vendor_id": 2,
        },
    )
    assert res.status_code == 200, res.get_json()
    body = res.get_json()
    q = body["quantiles_s"]
    assert q["0.1"] <= q["0.5"] <= q["0.8"] <= q["0.9"]
    assert 600 < body["prediction_s"] < 6000  # Times Square -> JFK at evening peak
    assert len(body["day_profile"]["hours"]) == 24
    assert body["explanation"]["contributions"]


@trained
def test_predict_validation_errors(client):
    """!
    @brief `POST /api/predict` answers 422 with `fields` for invalid fields and 400 for a non-JSON body.
    @param client Client of the trained app.
    @return None.
    @throws AssertionError If the status codes or error body differ.
    """
    res = client.post("/api/predict", json={"pickup_lat": 10})
    assert res.status_code == 422 and "fields" in res.get_json()
    assert client.post("/api/predict", data="x", content_type="text/plain").status_code == 400


@trained
def test_example_bounds(client):
    """!
    @brief `GET /api/examples/{id}` answers 200 for the first example and 404 for an out-of-range index.
    @param client Client of the trained app.
    @return None.
    @throws AssertionError If the status codes differ.
    """
    assert client.get("/api/examples/0").status_code == 200
    assert client.get("/api/examples/999999").status_code == 404
