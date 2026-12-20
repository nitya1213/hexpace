/**
 * @file app/static/js/theme.js
 * @brief Theme bootstrap and light/dark toggle.
 *
 * Runs in the page `head` so the right theme is applied before first paint (no flash).
 * Order of precedence: the user's saved choice, then the operating-system preference, then dark.
 * Sets `data-theme` on the root element and `window.MMI_THEME`, wires the `#theme-toggle` button
 * and follows OS changes live while no explicit choice is saved.
 *
 * @author nitya
 */
(function () {
  "use strict";
  var KEY = "mmi-theme";
  var root = document.documentElement;

  /**
   * @brief Read the saved theme choice from `localStorage`.
   * @return The stored value (normally `light` or `dark`), or `null` if none is stored or storage is blocked.
   * @throws None.
   */
  function saved() {
    try { return localStorage.getItem(KEY); } catch (e) { return null; }
  }
  /**
   * @brief Theme requested by the operating system via `prefers-color-scheme`.
   * @return `light` if the OS prefers light, otherwise `dark` (also when `matchMedia` is unavailable).
   * @throws None.
   */
  function systemTheme() {
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
  }
  /**
   * @brief Effective theme: the saved choice if it is valid, otherwise the system theme.
   * @return `light` or `dark`.
   * @throws None.
   */
  function current() {
    var s = saved();
    return s === "light" || s === "dark" ? s : systemTheme();
  }
  /**
   * @brief Apply a theme to the page: set `data-theme` on the root and update the `theme-color` meta tag.
   * @param theme `light` or `dark`.
   * @return None.
   * @throws None.
   */
  function apply(theme) {
    root.setAttribute("data-theme", theme);
    var meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.setAttribute("content", theme === "light" ? "#f3f5f9" : "#060a13");
  }

  apply(current());
  window.MMI_THEME = current();

  /* Charts and maps are built from theme colours when a page loads, so switching re-renders the page
     (scroll position is restored by the browser). Pages without charts just switch in place. */
  /**
   * @brief Whether the page has Plotly loaded (and therefore charts built from theme colours).
   * @return `true` if `window.Plotly` is defined.
   * @throws None.
   */
  function hasCharts() { return typeof window.Plotly !== "undefined"; }
  /**
   * @brief Switch to a theme, optionally saving it; reloads the page if it has charts.
   * @param theme `light` or `dark`.
   * @param persist If true, store the choice in `localStorage` (failures are ignored).
   * @return None.
   * @throws None.
   */
  function set(theme, persist) {
    if (persist) { try { localStorage.setItem(KEY, theme); } catch (e) { /* storage blocked: still switch */ } }
    apply(theme);
    window.MMI_THEME = theme;
    syncButton(theme);
    if (hasCharts()) window.location.reload();
  }
  /**
   * @brief Update the `#theme-toggle` button's ARIA attributes and label to match the theme.
   * @param theme The theme now in effect, `light` or `dark`.
   * @return None.
   * @throws None.
   */
  function syncButton(theme) {
    var b = document.getElementById("theme-toggle");
    if (!b) return;
    var next = theme === "light" ? "dark" : "light";
    b.setAttribute("aria-label", "Switch to " + next + " mode");
    b.setAttribute("aria-pressed", theme === "light" ? "true" : "false");
    var label = b.querySelector(".tt-label");
    if (label) label.textContent = theme === "light" ? "Light theme" : "Dark theme";
  }

  document.addEventListener("DOMContentLoaded", function () {
    var b = document.getElementById("theme-toggle");
    syncButton(current());
    if (b) b.addEventListener("click", function () { set(current() === "light" ? "dark" : "light", true); });
  });

  /* Follow the OS setting live, but only while the user hasn't made an explicit choice. */
  if (window.matchMedia) {
    var mq = window.matchMedia("(prefers-color-scheme: light)");
    /**
     * @brief Follow an OS theme change, but only while no explicit choice is saved.
     * @return None.
     * @throws None.
     */
    var onChange = function () { if (!saved()) set(systemTheme(), false); };
    if (mq.addEventListener) mq.addEventListener("change", onChange);
  }
})();
