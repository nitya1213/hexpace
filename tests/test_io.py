"""!
@file tests/test_io.py
@brief Config and JSON files are UTF-8 on every OS (Windows defaults to cp1252 otherwise).

@author nitya
"""

from src.utils.config import load_config
from src.utils.io import read_json

TEXT = "Łódź — Mobilität ›"


def test_config_is_read_as_utf8(tmp_path):
    """!
    @brief `load_config` reads a YAML file containing non-ASCII text as UTF-8.
    @param tmp_path pytest temporary directory for the config file.
    @return None.
    @throws AssertionError If the text read back differs from `TEXT`.
    """
    path = tmp_path / "config.yaml"
    path.write_bytes(f"project:\n  name: {TEXT}\n".encode("utf-8"))
    assert load_config(path)["project"]["name"] == TEXT


def test_json_is_read_as_utf8(tmp_path):
    """!
    @brief `read_json` reads a JSON file containing non-ASCII text as UTF-8.
    @param tmp_path pytest temporary directory for the JSON file.
    @return None.
    @throws AssertionError If the text read back differs from `TEXT`.
    """
    path = tmp_path / "payload.json"
    path.write_bytes(f'{{"zone": "{TEXT}"}}'.encode("utf-8"))
    assert read_json(path)["zone"] == TEXT
