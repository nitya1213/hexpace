"""!
@file scripts/smoke_test.py
@brief End-to-end smoke test against a running instance of the web app.

@code
    python scripts/smoke_test.py                        # http://127.0.0.1:$MMI_PORT (default 5055)
    python scripts/smoke_test.py --base http://127.0.0.1:8080
@endcode

Checks every page and JSON endpoint, a prediction built from the app's own example trips,
input validation and error handling. Uses only the standard library. The app is read-only;
the test also confirms that the served artifact version and, when run from the project
folder, the files under `artifacts/` are unchanged afterwards. Exits non-zero on any failure.

@author nitya
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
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
]
TRIP_KEYS = (
    "pickup_lat",
    "pickup_lon",
    "dropoff_lat",
    "dropoff_lon",
    "pickup_datetime",
    "passenger_count",
    "vendor_id",
)


def request(
    base: str, path: str, body: dict | None = None, raw: bytes | None = None, content_type: str = "application/json"
) -> tuple[int, bytes]:
    """!
    @brief Send a GET (no body) or POST (with body) request and return status and raw response.

    HTTP error responses are returned like successful ones instead of raising.
    @param base Base URL without a trailing slash.
    @param path Request path appended to `base`.
    @param body Optional dict sent as a JSON body.
    @param raw Optional raw body bytes; takes precedence over `body`.
    @param content_type `Content-Type` header used when a body is sent.
    @return `(status_code, response_bytes)`.
    @throws urllib.error.URLError If the server cannot be reached.
    """
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": content_type} if data else {})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def artifact_state() -> dict[str, tuple[int, int]]:
    """!
    @brief Snapshot of every file under `artifacts/` for change detection.
    @return Mapping of path relative to `artifacts/` to `(size_bytes, mtime_ns)`; empty if the
            folder does not exist.
    @throws None.
    """
    root = ROOT / "artifacts"
    return (
        {
            str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in sorted(root.rglob("*"))
            if p.is_file()
        }
        if root.exists()
        else {}
    )


def main() -> int:
    """!
    @brief Run all smoke checks against the app and print a PASS/FAIL line per check.

    Stops early if `/api/health` is not ok.
    @return 0 if every check passed, otherwise 1.
    @throws urllib.error.URLError If the server cannot be reached.
    @throws json.JSONDecodeError If an endpoint returns a body that is not JSON where JSON is expected.
    """
    parser = argparse.ArgumentParser(description="Smoke test for a running web app.")
    parser.add_argument("--base", default=f"http://127.0.0.1:{os.environ.get('MMI_PORT', '5055')}")
    base = parser.parse_args().base.rstrip("/")

    failures: list[str] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        """!
        @brief Print the result of one check and record it as a failure if it did not pass.
        @param name Check description.
        @param ok Whether the check passed.
        @param detail Extra information printed only on failure.
        @return None.
        @throws None.
        """
        print(f"  {'PASS' if ok else 'FAIL'}  {name}{'  ' + detail if detail and not ok else ''}")
        if not ok:
            failures.append(name)

    print(f"Smoke test against {base}")
    files_before = artifact_state()
    status, body = request(base, "/api/health")
    health = json.loads(body) if status == 200 else {}
    check("GET /api/health is ok", health.get("status") == "ok", f"{status} {body[:200]!r}")
    if failures:
        return 1

    for path in PAGES:
        status, body = request(base, path)
        check(f"GET {path}", status == 200 and b"<html" in body.lower(), f"status {status}")
    for path in APIS:
        status, body = request(base, path)
        ok = status == 200
        if ok:
            try:
                ok = bool(json.loads(body))
            except ValueError:
                ok = False
        check(f"GET {path}", ok, f"status {status}")

    status, body = request(base, "/api/examples/0")
    example = json.loads(body) if status == 200 else {}
    check("GET /api/examples/0", status == 200 and all(k in example for k in TRIP_KEYS), f"status {status}")
    if example:
        trip = {k: example[k] for k in TRIP_KEYS}
        status, body = request(base, "/api/predict", trip)
        result = json.loads(body) if status == 200 else {}
        q = result.get("quantiles_s", {})
        check(
            "POST /api/predict with example trip",
            status == 200 and result.get("prediction_s", 0) > 0,
            f"status {status} {body[:200]!r}",
        )
        check(
            "quantiles are ordered P10 <= P50 <= P80 <= P90",
            bool(q) and q["0.1"] <= q["0.5"] <= q["0.8"] <= q["0.9"],
            str(q),
        )
        check("day profile has 24 hours", len(result.get("day_profile", {}).get("hours", [])) == 24)
        print(
            f"        example {example['pickup_zone']} -> {example['dropoff_zone']}: "
            f"predicted {result.get('prediction_s', 0) / 60:.1f} min, actual {example['actual_s'] / 60:.1f} min"
        )

    status, body = request(base, "/api/predict", {"pickup_lat": 10})
    check(
        "invalid trip returns 422 with field errors", status == 422 and "fields" in json.loads(body), f"status {status}"
    )
    status, _ = request(base, "/api/predict", raw=b"x", content_type="text/plain")
    check("non-JSON body returns 400", status == 400, f"status {status}")
    status, _ = request(base, "/api/examples/999999")
    check("unknown example returns 404", status == 404, f"status {status}")
    status, _ = request(base, "/no-such-page")
    check("unknown page returns 404", status == 404, f"status {status}")

    status, body = request(base, "/api/health")
    check("artifact version unchanged", json.loads(body).get("version") == health.get("version"))
    check("artifacts/ files unchanged", artifact_state() == files_before)

    print(f"\n{'All checks passed' if not failures else f'{len(failures)} check(s) failed'}.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
