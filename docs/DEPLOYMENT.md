# Deployment

hexpace runs in two ways: from a local checkout with the setup and run scripts, or as a Docker container.
Both use the same `requirements.txt` lock and serve the committed artifacts.

![Deployment](images/deployment.png)

## Local (Windows, macOS, Linux)

```bash
./setup.sh        # Windows: .\setup.ps1
./run.sh          # Windows: .\run.ps1
```

- `setup` installs uv's Python 3.13 into `.venv`, syncs it exactly to the lock, copies `.env.example` to
  `.env` and checks that the artifacts are present.
- `run` starts `run.py serve`, waits until `/api/health` answers `ok`, prints `==> Ready`, opens the browser
  and stops the server on Ctrl+C.
- Settings live in `.env` (`MMI_HOST`, `MMI_PORT`, `MMI_DEBUG`). Keep `MMI_DEBUG=0` on any machine others can
  reach: Flask's debugger allows code execution.

## Docker

```bash
docker compose up --wait          # builds or pulls, waits for the healthcheck
python scripts/smoke_test.py      # optional: end-to-end check against http://127.0.0.1:5055
docker compose down
```

Or without compose:

```bash
docker run --rm -p 127.0.0.1:5055:5055 ghcr.io/nitya1213/hexpace:latest
```

| Property | Value |
|---|---|
| Base image | `python:3.13-slim` plus `libgomp1` (OpenMP for LightGBM and XGBoost) |
| Dependencies | `uv pip sync` of the same `requirements.txt` lock, CPU-only (the NVIDIA NCCL package is left out of the lock) |
| User | non-root `app` (uid 10001) |
| Filesystem | compose runs it read-only, with a `tmpfs` on `/tmp` for matplotlib and numba caches |
| Artifacts | baked into the image; compose mounts `./artifacts` read-only over them, so a retrained version is served without a rebuild |
| Health | `HEALTHCHECK` and compose `healthcheck` call `/api/health` and pass only on `"status": "ok"` |
| Port | 5055 in the container, published on `127.0.0.1` only. Change the host port with `MMI_PORT` |
| Platform | `linux/amd64`. Apple Silicon runs it through Docker Desktop's emulation |

`extra_hosts: host.docker.internal:host-gateway` lets the container reach services on the host. The app does
not need it today; it is there so a host-side service can be added without changing the network setup.

## Images on GHCR

`.github/workflows/publish.yml` builds and pushes `ghcr.io/nitya1213/hexpace`:

| Trigger | Tags |
|---|---|
| Push to `main` | `latest`, `sha-<commit>` |
| Tag `v1.2.3` | `1.2.3`, `1.2`, `sha-<commit>` |

It logs in with the workflow's `GITHUB_TOKEN`; no other secrets are used.

## Continuous integration

`.github/workflows/ci.yml` runs on every push and pull request:

| Job | What it runs |
|---|---|
| `test (windows-latest)` | `setup.ps1`, ruff, pytest, `run.ps1 -NoBrowser`, smoke test |
| `test (ubuntu-latest)` | `setup.sh`, ruff, pytest, `run.sh --no-browser`, smoke test, check that no server is left behind |
| `test (macos-latest)` | Same as Ubuntu, after `brew install libomp` |
| `docker compose` | `docker compose up --build --wait`, smoke test against the container, non-root check |

Each job prints the launcher and server logs when it fails.

## Retraining and redeploying

1. Retrain locally (`run.py setup-data`, then `run.py pipeline`); this writes a new `artifacts/*/<version>/`
   and moves `LATEST`.
2. Remove the old version folders, commit the new ones and push. CI checks them; the publish workflow bakes
   them into a new `latest` image.
3. A running compose deployment picks up the new artifacts after `docker compose restart`, because
   `./artifacts` is mounted.

## Production notes

The app uses Flask's built-in server, which is fine for a demo but not for real traffic. For that, put a
WSGI server such as gunicorn (Linux) or waitress (Windows) in front of `create_app()` and a reverse proxy
with TLS before it. The app keeps no state between requests apart from read-only caches, so it scales out
by running more containers.
