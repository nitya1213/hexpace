"""!
@file src/models/artifacts.py
@brief Versioned artifact layout: saving, publishing and loading models, metrics and payloads.

Directory layout:

    artifacts/
      LATEST                       -> version id of the most recent successful run
      models/{version}/            -> point model, quantile ensemble, history snapshot, model card
      metrics/{version}/           -> JSON metrics and experiment tables
      visualizations/{version}/    -> static PNG figures
      app/{version}/               -> pre-aggregated payloads served by the web app

A run only updates `LATEST` after every stage succeeds, so the app never serves a
half-written version.

@author nitya
"""

from __future__ import annotations

import platform
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib

from src.utils.config import PROJECT_ROOT, Config
from src.utils.io import read_json, write_json

KINDS = ("models", "metrics", "visualizations", "app")


@dataclass
class ArtifactRun:
    """!
    @brief Handle on one versioned pipeline run inside the artifacts directory.
    @par Fields
    - `root`: artifacts root directory (contains `LATEST` and one sub-directory per kind).
    - `version`: version id of this run, e.g. `v20240101-120000-abc123`.
    """

    root: Path
    version: str

    def dir(self, kind: str) -> Path:
        """!
        @brief Return (and create if needed) the directory of this run for one artifact kind.
        @param kind One of `KINDS`: `models`, `metrics`, `visualizations` or `app`.
        @return Path `{root}/{kind}/{version}`, guaranteed to exist.
        @throws ValueError If `kind` is not in `KINDS`.
        """
        if kind not in KINDS:
            raise ValueError(kind)
        path = self.root / kind / self.version
        path.mkdir(parents=True, exist_ok=True)
        return path

    def save_model(self, obj: Any, name: str) -> Path:
        """!
        @brief Serialize an object with joblib (compression level 3) into the models directory.
        @param obj Object to persist (model, ensemble, snapshot, ...).
        @param name File stem; the file is written as `{name}.joblib`.
        @return Path of the written file.
        @throws OSError If the file cannot be written; pickling errors from joblib propagate.
        """
        path = self.dir("models") / f"{name}.joblib"
        joblib.dump(obj, path, compress=3)
        return path

    def save_json(self, obj: Any, kind: str, name: str) -> Path:
        """!
        @brief Write a JSON-serializable object into the directory of the given kind.
        @param obj Object to serialize.
        @param kind Artifact kind (see `KINDS`).
        @param name File stem; the file is written as `{name}.json`.
        @return Path returned by `write_json`.
        @throws ValueError If `kind` is not in `KINDS`; errors from `write_json` propagate.
        """
        return write_json(obj, self.dir(kind) / f"{name}.json")

    def publish(self) -> None:
        """!
        @brief Point `LATEST` at this run's version so the app starts serving it.
        @return None.
        @throws OSError If `LATEST` cannot be written.
        """
        (self.root / "LATEST").write_text(self.version, encoding="utf-8")


def new_run(config: Config) -> ArtifactRun:
    """!
    @brief Create a run handle with a fresh version id.

    The version is `v{UTC timestamp YYYYmmdd-HHMMSS}-{first 6 chars of the config fingerprint}`.
    No directories are created until `ArtifactRun.dir` is called.

    @param config Loaded project configuration (provides `artifacts_dir` and the fingerprint).
    @return New `ArtifactRun` rooted at the configured artifacts directory.
    @throws None.
    """
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return ArtifactRun(config.path("artifacts_dir"), f"v{stamp}-{config.fingerprint()[:6]}")


def latest_version(artifacts_dir: Path) -> str | None:
    """!
    @brief Read the published version from `LATEST`.
    @param artifacts_dir Artifacts root directory.
    @return The version id, or `None` if `LATEST` is missing or its `models/{version}` directory
            does not exist.
    @throws OSError If `LATEST` exists but cannot be read.
    """
    pointer = artifacts_dir / "LATEST"
    if not pointer.exists():
        return None
    version = pointer.read_text(encoding="utf-8").strip()
    return version if (artifacts_dir / "models" / version).exists() else None


def load_model(artifacts_dir: Path, version: str, name: str) -> Any:
    """!
    @brief Load a joblib-serialized object from `models/{version}/{name}.joblib`.
    @param artifacts_dir Artifacts root directory.
    @param version Version id of the run.
    @param name File stem of the saved object.
    @return The deserialized object.
    @throws FileNotFoundError If the file does not exist; unpickling errors propagate.
    """
    return joblib.load(artifacts_dir / "models" / version / f"{name}.joblib")


def load_payload(artifacts_dir: Path, version: str, name: str) -> Any:
    """!
    @brief Load a web-app JSON payload from `app/{version}/{name}.json`.
    @param artifacts_dir Artifacts root directory.
    @param version Version id of the run.
    @param name File stem of the payload.
    @return The parsed JSON content.
    @throws FileNotFoundError If the file does not exist; JSON decoding errors from `read_json` propagate.
    """
    return read_json(artifacts_dir / "app" / version / f"{name}.json")


def environment_info() -> dict:
    """!
    @brief Describe the runtime environment for reproducibility (stored in the model card).

    The git commit is read with `git rev-parse --short HEAD` in the project root; it is `None`
    when git is unavailable, times out (5 s) or prints nothing.

    @return Dict with `python`, `platform`, `git_commit` and `libraries` (versions of numpy,
            pandas, scikit-learn, xgboost, lightgbm and shap).
    @throws ImportError If one of the listed libraries is not installed.
    """
    import lightgbm  # noqa: E401
    import numpy
    import pandas
    import shap
    import sklearn
    import xgboost

    try:
        sha = (
            subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=5
            ).stdout.strip()
            or None
        )
    except (OSError, subprocess.SubprocessError):
        sha = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "git_commit": sha,
        "libraries": {m.__name__: m.__version__ for m in (numpy, pandas, sklearn, xgboost, lightgbm, shap)},
    }
