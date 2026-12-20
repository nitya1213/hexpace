"""Versioned artifact layout.

    artifacts/
      LATEST                       -> version id of the most recent successful run
      models/<version>/            -> point model, quantile ensemble, history snapshot, model card
      metrics/<version>/           -> JSON metrics and experiment tables
      visualizations/<version>/    -> static PNG figures
      app/<version>/               -> pre-aggregated payloads served by the web app

A run only updates ``LATEST`` after every stage succeeds, so the app never serves a
half-written version.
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
    root: Path
    version: str

    def dir(self, kind: str) -> Path:
        if kind not in KINDS:
            raise ValueError(kind)
        path = self.root / kind / self.version
        path.mkdir(parents=True, exist_ok=True)
        return path

    def save_model(self, obj: Any, name: str) -> Path:
        path = self.dir("models") / f"{name}.joblib"
        joblib.dump(obj, path, compress=3)
        return path

    def save_json(self, obj: Any, kind: str, name: str) -> Path:
        return write_json(obj, self.dir(kind) / f"{name}.json")

    def publish(self) -> None:
        (self.root / "LATEST").write_text(self.version, encoding="utf-8")


def new_run(config: Config) -> ArtifactRun:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return ArtifactRun(config.path("artifacts_dir"), f"v{stamp}-{config.fingerprint()[:6]}")


def latest_version(artifacts_dir: Path) -> str | None:
    pointer = artifacts_dir / "LATEST"
    if not pointer.exists():
        return None
    version = pointer.read_text(encoding="utf-8").strip()
    return version if (artifacts_dir / "models" / version).exists() else None


def load_model(artifacts_dir: Path, version: str, name: str) -> Any:
    return joblib.load(artifacts_dir / "models" / version / f"{name}.joblib")


def load_payload(artifacts_dir: Path, version: str, name: str) -> Any:
    return read_json(artifacts_dir / "app" / version / f"{name}.json")


def environment_info() -> dict:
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
