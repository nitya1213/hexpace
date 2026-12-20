/* Theme bootstrap: runs in <head> so the right theme is applied before first paint (no flash).
   Order of precedence: the user's saved choice, then the operating-system preference, then dark. */
(function () {
  "use strict";
  var KEY = "mmi-theme";
  var root = document.documentElement;

  function saved() {
    try { return localStorage.getItem(KEY); } catch (e) { return null; }
  }
  function systemTheme() {
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
  }
  function current() {
    var s = saved();
    return s === "light" || s === "dark" ? s : systemTheme();
  }
  function apply(theme) {
    root.setAttribute("data-theme", theme);
    var meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.setAttribute("content", theme === "light" ? "#f3f5f9" : "#060a13");
  }

  apply(current());
  window.MMI_THEME = current();

  /* Charts and maps are built from theme colours when a page loads, so switching re-renders the page
     (scroll position is restored by the browser). Pages without charts just switch in place. */
  function hasCharts() { return typeof window.Plotly !== "undefined"; }
  function set(theme, persist) {
    if (persist) { try { localStorage.setItem(KEY, theme); } catch (e) { /* storage blocked: still switch */ } }
    apply(theme);
    window.MMI_THEME = theme;
    syncButton(theme);
    if (hasCharts()) window.location.reload();
  }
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
    var onChange = function () { if (!saved()) set(systemTheme(), false); };
    if (mq.addEventListener) mq.addEventListener("change", onChange);
  }
})();
