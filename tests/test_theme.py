"""Light/dark theming: the toggle is wired into every page and the light theme covers every colour token."""

import re
from pathlib import Path

import pytest

from app.app import create_app
from app.services.artifacts import ArtifactService
from src.utils.config import load_config

STATIC = Path(__file__).resolve().parents[1] / "app" / "static"
CSS = re.sub(
    r"/\*.*?\*/", "", (STATIC / "css" / "app.css").read_text(encoding="utf-8"), flags=re.S
)  # comments stripped
# Variables that describe layout/typography rather than colour, so the light theme need not redefine them.
NON_COLOUR = re.compile(r"^--(font-|s\d+$|radius|sidebar$|ease$)")


def _block(selector: str) -> str:
    start = CSS.index(selector + " {") + len(selector) + 2
    return CSS[start : CSS.index("\n}", start)]


def _vars(block: str) -> set[str]:
    return set(re.findall(r"(--[a-z0-9-]+)\s*:", block))


def test_light_theme_overrides_every_colour_token():
    dark, light = _vars(_block(":root")), _vars(_block(':root[data-theme="light"]'))
    colour_tokens = {v for v in dark if not NON_COLOUR.match(v)}
    # -soft/-line are derived from the -rgb triplet and so follow it automatically.
    derived = {"--accent-soft", "--accent-line"}
    missing = colour_tokens - light - derived
    assert not missing, f"light theme does not redefine: {sorted(missing)}"


def test_every_variable_used_is_defined():
    defined = _vars(_block(":root"))
    used = set(re.findall(r"var\((--[a-z0-9-]+)", CSS))
    assert used <= defined, f"undefined CSS variables: {sorted(used - defined)}"


def test_stylesheet_has_no_stray_dark_only_surfaces():
    """Dark hex literals outside the token blocks would be unreadable in light mode."""
    body = CSS[CSS.index(':root[data-theme="light"]') :]
    body = body[body.index("\n}") + 2 :]  # everything after the token blocks
    stray = re.findall(r"#(?:0[0-9a-f]{5}|1[0-9a-f]{5})\b", body)
    assert not stray, f"dark-only colours outside tokens: {stray}"


def test_charts_read_theme_from_css_variables():
    core = (STATIC / "js" / "core.js").read_text(encoding="utf-8")
    assert 'getAttribute("data-theme")' in core and "carto-positron" in core and "carto-darkmatter" in core
    assert 'css("--text")' in core


@pytest.fixture
def empty_client(tmp_path):
    config = load_config(overrides={"paths": {"artifacts_dir": str(tmp_path)}})
    app = create_app(config, ArtifactService(config))
    app.testing = True
    return app.test_client()


def test_toggle_and_early_theme_script_on_every_page(empty_client):
    for page in ["/", "/trip", "/zones", "/reliability", "/model", "/docs"]:
        html = empty_client.get(page).get_data(as_text=True)
        assert 'id="theme-toggle"' in html, page
        # theme.js must run before the stylesheet so the right theme is painted first (no flash).
        assert html.index("js/theme.js") < html.index("css/app.css"), page
    assert empty_client.get("/static/js/theme.js").status_code == 200
