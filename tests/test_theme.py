"""!
@file tests/test_theme.py
@brief Light/dark theming: the toggle is wired into every page and the light theme covers every colour token.

@author nitya
"""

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
    """!
    @brief Return the body of the first CSS rule for `selector` (text between `{` and a closing brace at line start).
    @param selector Exact CSS selector, e.g. `:root`.
    @return The rule body.
    @throws ValueError If the selector or the closing brace is not found.
    """
    start = CSS.index(selector + " {") + len(selector) + 2
    return CSS[start : CSS.index("\n}", start)]


def _vars(block: str) -> set[str]:
    """!
    @brief Collect the CSS custom properties defined in a rule body.
    @param block CSS rule body.
    @return Set of variable names (`--name`).
    @throws None.
    """
    return set(re.findall(r"(--[a-z0-9-]+)\s*:", block))


def test_light_theme_overrides_every_colour_token():
    """!
    @brief The light theme redefines every colour variable of `:root`.

    Layout and typography variables (`NON_COLOUR`) and `--accent-soft` / `--accent-line`, which are
    derived from the accent RGB triplet, are exempt.
    @return None.
    @throws AssertionError If a colour variable is missing from the light theme; the names are listed.
    """
    dark, light = _vars(_block(":root")), _vars(_block(':root[data-theme="light"]'))
    colour_tokens = {v for v in dark if not NON_COLOUR.match(v)}
    # -soft/-line are derived from the -rgb triplet and so follow it automatically.
    derived = {"--accent-soft", "--accent-line"}
    missing = colour_tokens - light - derived
    assert not missing, f"light theme does not redefine: {sorted(missing)}"


def test_every_variable_used_is_defined():
    """!
    @brief Every `var(--name)` used in the stylesheet is defined in `:root`.
    @return None.
    @throws AssertionError If a variable is used but not defined; the names are listed.
    """
    defined = _vars(_block(":root"))
    used = set(re.findall(r"var\((--[a-z0-9-]+)", CSS))
    assert used <= defined, f"undefined CSS variables: {sorted(used - defined)}"


def test_stylesheet_has_no_stray_dark_only_surfaces():
    """!
    @brief Dark hex literals outside the token blocks would be unreadable in light mode.

    Searches the CSS after the light-theme block for very dark hex colours (`#0xxxxx`, `#1xxxxx`).
    @return None.
    @throws AssertionError If such a colour is found; the colours are listed.
    """
    body = CSS[CSS.index(':root[data-theme="light"]') :]
    body = body[body.index("\n}") + 2 :]  # everything after the token blocks
    stray = re.findall(r"#(?:0[0-9a-f]{5}|1[0-9a-f]{5})\b", body)
    assert not stray, f"dark-only colours outside tokens: {stray}"


def test_charts_read_theme_from_css_variables():
    """!
    @brief `core.js` reads the `data-theme` attribute, has light and dark map styles and takes chart colours from CSS variables.
    @return None.
    @throws AssertionError If one of the expected snippets is missing from `core.js`.
    """
    core = (STATIC / "js" / "core.js").read_text(encoding="utf-8")
    assert 'getAttribute("data-theme")' in core and "carto-positron" in core and "carto-darkmatter" in core
    assert 'css("--text")' in core


@pytest.fixture
def empty_client(tmp_path):
    """!
    @brief Fixture: test client of an app whose artifacts directory is empty (untrained install).
    @param tmp_path pytest temporary directory used as `paths.artifacts_dir`.
    @return Flask test client.
    @throws None.
    """
    config = load_config(overrides={"paths": {"artifacts_dir": str(tmp_path)}})
    app = create_app(config, ArtifactService(config))
    app.testing = True
    return app.test_client()


def test_toggle_and_early_theme_script_on_every_page(empty_client):
    """!
    @brief Every page has the theme toggle and loads `theme.js` before `app.css`; `theme.js` is served.

    Loading the script first applies the saved theme before the first paint (no flash). The pages
    are the untrained setup pages, which use the same base layout.
    @param empty_client Client of an untrained app.
    @return None.
    @throws AssertionError If a page lacks the toggle, loads the stylesheet first, or `theme.js` is not served.
    @throws ValueError If a page does not reference `js/theme.js` or `css/app.css` at all.
    """
    for page in ["/", "/trip", "/zones", "/reliability", "/model", "/docs"]:
        html = empty_client.get(page).get_data(as_text=True)
        assert 'id="theme-toggle"' in html, page
        # theme.js must run before the stylesheet so the right theme is painted first (no flash).
        assert html.index("js/theme.js") < html.index("css/app.css"), page
    assert empty_client.get("/static/js/theme.js").status_code == 200
