"""!
@file src/utils/io.py
@brief Small, dependency-free helpers for reading and writing JSON artifacts.

@author nitya
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _to_serializable(obj: Any) -> Any:
    """!
    @brief Recursively convert NumPy, pandas and path objects to JSON-compatible values.

    NumPy integers become `int`; NumPy and Python floats become `float`, with NaN and
    infinities mapped to `None`; arrays, lists and tuples become lists; `pd.Timestamp`
    becomes an ISO-8601 string; dict keys become strings; `Path` becomes `str`. Any other
    object is returned unchanged.
    @param obj Value to convert.
    @return The converted value.
    @throws None.
    """
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        return None if math.isnan(value) or math.isinf(value) else value
    if isinstance(obj, np.ndarray):
        return [_to_serializable(v) for v in obj.tolist()]
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {str(k): _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serializable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json(obj: Any, path: Path) -> Path:
    """!
    @brief Write `obj` as indented UTF-8 JSON, creating parent directories as needed.
    @param obj Value to write; converted with `_to_serializable` first.
    @param path Destination file (overwritten if it exists).
    @return `path`.
    @throws TypeError If a value is still not JSON-serialisable after conversion.
    @throws OSError If the directory or file cannot be created.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_to_serializable(obj), fh, indent=2)
    return path


def read_json(path: Path) -> Any:
    """!
    @brief Read a UTF-8 JSON file.
    @param path File to read.
    @return The decoded JSON value.
    @throws OSError If the file cannot be opened.
    @throws json.JSONDecodeError If the content is not valid JSON.
    """
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def records(df: pd.DataFrame, decimals: int = 4) -> list[dict]:
    """!
    @brief Convert a DataFrame to a JSON-safe list of row dicts with rounded floats.
    @param df Frame to convert (not modified; a copy is rounded).
    @param decimals Number of decimals kept for float columns.
    @return One dict per row, passed through `_to_serializable`.
    @throws None.
    """
    out = df.copy()
    float_cols = out.select_dtypes(include="float").columns
    out[float_cols] = out[float_cols].round(decimals)
    return _to_serializable(out.to_dict(orient="records"))
