"""!
@file run.py
@brief Command-line entry point.

@code
    python run.py setup-data            # unpack nyc-taxi-trip-duration.zip into data/raw/
    python run.py pipeline              # train, evaluate and publish a new artifact version
    python run.py pipeline --sample 0.1 # quick development run on a 10% sample
    python run.py serve [--port 5055]   # launch the web application
@endcode

`serve` reads its defaults from `MMI_HOST`, `MMI_PORT` and `MMI_DEBUG` (see `.env.example`).

@author nitya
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
    """!
    @brief Unpack the Kaggle archive into `data/raw/`, then fetch the taxi-zone shapefile.

    Nested `.zip` members (such as `train.zip`) are extracted; other members are written as is.
    @param args Parsed arguments; `args.archive` is the archive path relative to the project root.
    @return None.
    @throws SystemExit If the archive does not exist.
    @throws zipfile.BadZipFile If the archive or a nested zip is corrupt.
    """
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
    """!
    @brief Download the public NYC TLC taxi-zone shapefile (used only to name/group H3 cells).

    Does nothing if the shapefile configured as `paths.taxi_zones` already exists. Network
    errors are logged as a warning and the pipeline then labels zones by H3 index only.
    @return None.
    @throws zipfile.BadZipFile If the downloaded file is not a valid zip archive.
    """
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
    """!
    @brief Run the training pipeline (`run.py pipeline`) and log the published version.
    @param args Parsed arguments: `args.config` (config path or `None` for the default) and
           `args.sample` (optional sample fraction override).
    @return None.
    @throws RuntimeError If the pipeline's leakage audit fails.
    """
    from src.pipeline.train_pipeline import run_pipeline

    overrides = {"sample_fraction": args.sample} if args.sample else None
    version = run_pipeline(load_config(args.config, overrides))
    logger.info("Published artifact version %s", version)


def serve(args: argparse.Namespace) -> None:
    """!
    @brief Start the Flask web application (`run.py serve`).
    @param args Parsed arguments `host`, `port` and `debug`.
    @return None.
    @throws OSError If the port cannot be bound.
    """
    from app.app import create_app

    create_app().run(host=args.host, port=args.port, debug=args.debug, load_dotenv=False)


def main() -> None:
    """!
    @brief Parse the command line and dispatch to `setup_data`, `pipeline` or `serve`.
    @return None.
    @throws SystemExit On invalid arguments or a missing sub-command.
    """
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
