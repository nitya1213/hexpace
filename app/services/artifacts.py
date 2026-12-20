"""!
@file app/services/artifacts.py
@brief Loads the published artifact version; exposes a clear 'not ready' state instead of fake data.

The version is read once, at start-up, from the `LATEST` pointer in the artifacts directory.
JSON payloads are loaded on first use and cached (thread-safe); models are loaded lazily and
cached per service instance.

@author nitya
"""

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
    """!
    @brief Raised when artifacts are needed but no trained version is published.

    The app maps it to HTTP 503: a JSON error under `/api/` and the setup page elsewhere.
    """

    pass


class ArtifactService:
    """!
    @brief Read-only access to the published artifact version (JSON payloads and models).
    @par Fields
    - `config`: project configuration.
    - `root`: artifacts directory (`paths.artifacts_dir`).
    - `version`: published version name, or None when nothing is published.
    - `_lock`: lock guarding the payload cache.
    - `_payloads`: cache of loaded payloads, keyed by name.
    """

    def __init__(self, config: Config):
        """!
        @brief Resolve the artifacts directory and find the published version.

        Logs the version being served, or a warning that the app will show setup instructions.
        @param config Project configuration; `paths.artifacts_dir` locates the artifacts.
        @throws KeyError If the config has no `paths.artifacts_dir` entry.
        """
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
        """!
        @brief Whether a trained artifact version is published.
        @return True when `version` is set.
        @throws None.
        """
        return self.version is not None

    def _require(self) -> str:
        """!
        @brief Return the published version, or fail when there is none.
        @return The artifact version name.
        @throws ArtifactsNotReady If no version is published.
        """
        if not self.version:
            raise ArtifactsNotReady("Models have not been trained yet. Run `python run.py pipeline`.")
        return self.version

    def payload(self, name: str) -> Any:
        """!
        @brief Return a JSON payload of the published version, loading and caching it on first use.
        @param name Payload name; must be one of `PAYLOADS`.
        @return The parsed JSON of `app/{version}/{name}.json` in the artifacts directory.
        @throws KeyError If `name` is not in `PAYLOADS`.
        @throws ArtifactsNotReady If no version is published.
        @throws FileNotFoundError If the payload file is missing.
        """
        if name not in PAYLOADS:
            raise KeyError(name)
        version = self._require()
        with self._lock:
            if name not in self._payloads:
                self._payloads[name] = load_payload(self.root, version, name)
        return self._payloads[name]

    @cached_property
    def model_card(self) -> dict:
        """!
        @brief Model card: the `card` section of the `model` payload (cached).
        @return The model card dict.
        @throws ArtifactsNotReady If no version is published.
        """
        return self.payload("model")["card"]

    @cached_property
    def point_model(self):
        """!
        @brief Point-prediction model of the published version (loaded once with joblib).
        @return The `point_model` artifact (a `TrainedModel`).
        @throws ArtifactsNotReady If no version is published.
        @throws FileNotFoundError If the model file is missing.
        """
        return load_model(self.root, self._require(), "point_model")

    @cached_property
    def quantile_ensemble(self):
        """!
        @brief Calibrated quantile models of the published version (loaded once with joblib).
        @return The `quantile_ensemble` artifact (a `QuantileEnsemble`).
        @throws ArtifactsNotReady If no version is published.
        @throws FileNotFoundError If the model file is missing.
        """
        return load_model(self.root, self._require(), "quantile_ensemble")

    @cached_property
    def history_snapshot(self) -> dict:
        """!
        @brief Frozen historical-feature snapshot used to build features for live requests.
        @return The `history_snapshot` artifact.
        @throws ArtifactsNotReady If no version is published.
        @throws FileNotFoundError If the snapshot file is missing.
        """
        return load_model(self.root, self._require(), "history_snapshot")

    @cached_property
    def route_stats(self):
        """!
        @brief Observed trip-duration statistics per route (pickup cell, drop-off cell).
        @return DataFrame from the `route_observed_stats` artifact, indexed by
                (`route_from`, `route_to`).
        @throws ArtifactsNotReady If no version is published.
        @throws FileNotFoundError If the artifact file is missing.
        """
        return load_model(self.root, self._require(), "route_observed_stats").set_index(["route_from", "route_to"])

    def figure_path(self, name: str) -> Path | None:
        """!
        @brief Resolve a figure name to its PNG file.
        @param name Figure key in the `figures` payload.
        @return Absolute path of the file, or None when the name is not listed or the file does not exist.
        @throws ArtifactsNotReady If no version is published.
        """
        rel = self.payload("figures").get(name)
        if not rel:
            return None
        path = self.root / rel
        return path if path.exists() else None
