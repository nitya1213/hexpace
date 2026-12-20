"""Command-line entry point.

    python run.py setup-data            # unpack nyc-taxi-trip-duration.zip into data/raw/
    python run.py pipeline              # train, evaluate and publish a new artifact version
    python run.py pipeline --sample 0.1 # quick development run on a 10% sample
    python run.py serve [--port 5055]   # launch the web application

`serve` reads its defaults from MMI_HOST, MMI_PORT and MMI_DEBUG (see .env.example).
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings
import zipfile
from io import BytesIO

from src.utils.config import PROJECT_ROOT, load_config
from src.utils.logging import get_logger

logger = get_logger("run")

# Apple Accelerate BLAS (numpy >= 2 on Apple Silicon) emits spurious FP warnings in matmul.
warnings.filterwarnings("ignore", message=r".*encountered in matmul", category=RuntimeWarning)


def setup_data(args: argparse.Namespace) -> None:
    archive = PROJECT_ROOT / args.archive
    raw_dir = PROJECT_ROOT / "data" / "raw"
    if not archive.exists():
        sys.exit(
            f"Archive not found: {archive}\nDownload it from "
            "https://www.kaggle.com/competitions/nyc-taxi-trip-duration/data"
        )
    raw_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as outer:
        for name in outer.namelist():
            payload = outer.read(name)
            if name.endswith(".zip"):
                with zipfile.ZipFile(BytesIO(payload)) as inner:
                    inner.extractall(raw_dir)
            else:
                (raw_dir / name).write_bytes(payload)
    logger.info("Extracted dataset into %s: %s", raw_dir, sorted(p.name for p in raw_dir.glob("*.csv")))
    fetch_taxi_zones()


TAXI_ZONES_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip"


def fetch_taxi_zones() -> None:
    """Download the public NYC TLC taxi-zone shapefile (used only to name/group H3 cells)."""
    shp = load_config().path("taxi_zones")
    if shp.exists():
        return
    import urllib.request

    target = PROJECT_ROOT / "data" / "external" / "taxi_zones"
    target.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(TAXI_ZONES_URL, timeout=60) as resp:
            zipfile.ZipFile(BytesIO(resp.read())).extractall(target)
        logger.info("Downloaded NYC TLC taxi zones into %s", target)
    except OSError as exc:
        logger.warning(
            "Could not download taxi zones (%s). Zones will be labelled by H3 index only; "
            "download %s manually into %s to enable names.",
            exc,
            TAXI_ZONES_URL,
            target,
        )


def pipeline(args: argparse.Namespace) -> None:
    from src.pipeline.train_pipeline import run_pipeline

    overrides = {"sample_fraction": args.sample} if args.sample else None
    version = run_pipeline(load_config(args.config, overrides))
    logger.info("Published artifact version %s", version)


def serve(args: argparse.Namespace) -> None:
    from app.app import create_app

    create_app().run(host=args.host, port=args.port, debug=args.debug, load_dotenv=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Marketplace Mobility Intelligence")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("setup-data", help="Unpack the Kaggle archive into data/raw")
    p.add_argument("--archive", default="nyc-taxi-trip-duration.zip")
    p.set_defaults(func=setup_data)

    p = sub.add_parser("pipeline", help="Run the full training & analytics pipeline")
    p.add_argument("--config", default=None)
    p.add_argument("--sample", type=float, default=None, help="Development sample fraction (0-1)")
    p.set_defaults(func=pipeline)

    p = sub.add_parser("serve", help="Run the web application")
    p.add_argument("--host", default=os.environ.get("MMI_HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.environ.get("MMI_PORT", "5055")))
    p.add_argument("--debug", action="store_true", default=os.environ.get("MMI_DEBUG", "0") == "1")
    p.set_defaults(func=serve)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
