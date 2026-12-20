"""!
@file src/utils/config.py
@brief Configuration loading and project-relative path resolution.

`PROJECT_ROOT` is the repository root (two levels above this file) and
`DEFAULT_CONFIG_PATH` points to `configs/config.yaml`.

@author nitya
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


class Config(dict):
    """!
    @brief Dictionary with attribute access and project-relative path helpers.

    Item access (`config["features"]`) returns the stored value as is; attribute access
    (`config.features`) wraps nested dicts in `Config`.
    """

    def __getattr__(self, item: str) -> Any:
        """!
        @brief Attribute-style access to top-level keys.
        @param item Key name.
        @return The value, wrapped in a new `Config` if it is a dict.
        @throws AttributeError If `item` is not a key.
        """
        try:
            value = self[item]
        except KeyError as exc:
            raise AttributeError(item) from exc
        return Config(value) if isinstance(value, dict) else value

    def path(self, key: str) -> Path:
        """!
        @brief Resolve a key from the `paths` section to an absolute path.
        @param key Entry of the `paths` section, e.g. `raw_train`.
        @return `PROJECT_ROOT` joined with the configured relative path.
        @throws KeyError If there is no `paths` section or no such key.
        """
        return PROJECT_ROOT / self["paths"][key]

    def fingerprint(self) -> str:
        """!
        @brief Short hash of the full configuration, used to tag artifacts.

        The config is serialised as JSON with sorted keys (non-JSON values via `str`) and
        hashed with SHA-256.
        @return The first 12 hex characters of the digest.
        @throws None.
        """
        payload = json.dumps(self, sort_keys=True, default=str).encode()
        return hashlib.sha256(payload).hexdigest()[:12]


def _deep_update(base: dict, overrides: dict) -> dict:
    """!
    @brief Recursively merge `overrides` into `base`, in place.

    Nested dicts present on both sides are merged key by key; any other value in
    `overrides` replaces the one in `base`.
    @param base Dict to update (modified in place).
    @param overrides Values to apply.
    @return `base`, after the update.
    @throws None.
    """
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: Path | str | None = None, overrides: dict | None = None) -> Config:
    """!
    @brief Load a YAML configuration file, optionally applying overrides.
    @param path Config file; `DEFAULT_CONFIG_PATH` when `None` or empty.
    @param overrides Nested dict deep-merged into a copy of the loaded config.
    @return The configuration as a `Config`.
    @throws OSError If the file cannot be opened (e.g. `FileNotFoundError`).
    @throws yaml.YAMLError If the file is not valid YAML.
    """
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(config_path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if overrides:
        raw = _deep_update(copy.deepcopy(raw), overrides)
    return Config(raw)
