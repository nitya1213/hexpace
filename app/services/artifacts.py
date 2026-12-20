"""Loads the published artifact version; exposes a clear 'not ready' state instead of fake data."""
from __future__ import annotations

import threading
from functools import cached_property
from pathlib import Path
from typing import Any

from src.models.artifacts import latest_version, load_model, load_payload
from src.utils.config import Config
from src.utils.logging import get_logger

logger = get_logger(__name__)

PAYLOADS = ("overview", "zones", "zones_geojson", "routes", "clusters", "reliability", "model", "examples", "figures")


class ArtifactsNotReady(RuntimeError):
    pass


class ArtifactService:
    def __init__(self, config: Config):
        self.config = config
        self.root: Path = config.path("artifacts_dir")
        self.version = latest_version(self.root)
        self._lock = threading.Lock()
        self._payloads: dict[str, Any] = {}
        if self.version:
            logger.info("Serving artifact version %s", self.version)
        else:
            logger.warning("No trained artifacts found in %s — app will show setup instructions", self.root)

    @property
    def ready(self) -> bool:
        return self.version is not None

    def _require(self) -> str:
        if not self.version:
            raise ArtifactsNotReady("Models have not been trained yet. Run `python run.py pipeline`.")
        return self.version

    def payload(self, name: str) -> Any:
        if name not in PAYLOADS:
            raise KeyError(name)
        version = self._require()
        with self._lock:
            if name not in self._payloads:
                self._payloads[name] = load_payload(self.root, version, name)
        return self._payloads[name]

    @cached_property
    def model_card(self) -> dict:
        return self.payload("model")["card"]

    @cached_property
    def point_model(self):
        return load_model(self.root, self._require(), "point_model")

    @cached_property
    def quantile_ensemble(self):
        return load_model(self.root, self._require(), "quantile_ensemble")

    @cached_property
    def history_snapshot(self) -> dict:
        return load_model(self.root, self._require(), "history_snapshot")

    @cached_property
    def route_stats(self):
        return load_model(self.root, self._require(), "route_observed_stats").set_index(["route_from", "route_to"])

    def figure_path(self, name: str) -> Path | None:
        rel = self.payload("figures").get(name)
        if not rel:
            return None
        path = self.root / rel if not rel.startswith("/") else Path(rel)
        return path if path.exists() else None
