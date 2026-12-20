/**
 * @file app/static/js/core.js
 * @brief Shared helpers: theme colours, API client, formatting, DOM helpers, Plotly layouts and H3 map traces.
 *
 * Loaded on every page before the page scripts. Everything is exported on `window.MMI`
 * (`THEME`, `LIGHT`, `C`, `CLUSTER_COLORS`, `SCALES`, `api`, `fmt`, `$`, `$$`, `el`, `escapeHtml`,
 * `showError`, `segmented`, `layout`, `plot`, `PLOT_CONFIG`, `mapLayout`, `hexTrace`, `routeTraces`,
 * `quantileRange`, `gradientCss`).
 *
 * @author nitya
 */
(function (global) {
  "use strict";

  /* Theme: theme.js (loaded in <head>) has already set data-theme. Colours are read from the same CSS
     variables the stylesheet uses, so charts and maps can never drift from the page. */
  const THEME = document.documentElement.getAttribute("data-theme") === "light" ? "light" : "dark";
  const LIGHT = THEME === "light";
  /**
   * @brief Read a CSS custom property from the document root.
   * @param name Variable name including the leading dashes, e.g. `--text`.
   * @return The computed value as a trimmed string (empty if the variable is not defined).
   * @throws None.
   */
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

  const C = {
    text: css("--text"), text2: css("--text-2"), muted: css("--muted"), faint: css("--faint"),
    grid: css("--chart-grid"), border: css("--border-strong"), surface: css("--surface"), bg: css("--bg"),
    accent: css("--accent"), sky: css("--sky"), amber: css("--amber"), rose: css("--rose"),
    violet: css("--violet"), green: css("--green"),
    // map-specific
    unclustered: LIGHT ? "#cbd5e1" : "#334155",
    hexLine: LIGHT ? "rgba(255,255,255,0.75)" : "rgba(6,10,19,0.6)",
    tripLine: LIGHT ? "rgba(15,23,42,0.55)" : "rgba(231,237,247,0.5)",
    routeColors: LIGHT
      ? ["rgba(2,132,199,0.65)", "rgba(11,138,127,0.85)", "rgba(194,98,10,0.9)", "rgba(225,29,72,0.95)"]
      : ["rgba(56,189,248,0.55)", "rgba(45,212,191,0.75)", "rgba(251,191,36,0.85)", "rgba(251,113,133,0.95)"],
    rampFrom: LIGHT ? [194, 98, 10] : [251, 191, 36],   // low → high P90/P50 colour ramp (amber → rose)
    rampTo: LIGHT ? [225, 29, 72] : [251, 113, 133],
  };

  const CLUSTER_COLORS = LIGHT
    ? ["#0b8a7f", "#2563eb", "#d97706", "#db2777", "#7c3aed", "#059669", "#ea580c", "#c026d3", "#0891b2", "#ca8a04"]
    : ["#2dd4bf", "#60a5fa", "#fbbf24", "#f472b6", "#a78bfa", "#34d399", "#fb923c", "#e879f9", "#22d3ee", "#facc15"];

  /* Sequential scales: on the dark basemap low values fade into the background and high values glow;
     on the light basemap it is the reverse (low = pale, high = deep), so both stay legible. */
  const SCALES = LIGHT ? {
    activity: [[0, "#e0f2fe"], [0.35, "#7dd3fc"], [0.65, "#0284c7"], [1, "#0b2a55"]],
    duration: [[0, "#ccfbf1"], [0.4, "#5eead4"], [0.75, "#0d9488"], [1, "#134e4a"]],
    variability: [[0, "#f3e8ff"], [0.45, "#c084fc"], [0.8, "#7e22ce"], [1, "#3b0764"]],
    error: [[0, "#ffe4e6"], [0.4, "#fda4af"], [0.75, "#e11d48"], [1, "#7f1d1d"]],
    uncertainty: [[0, "#fef3c7"], [0.4, "#fcd34d"], [0.75, "#d97706"], [1, "#78350f"]],
    bias: [[0, "#2563eb"], [0.5, "#f1f5f9"], [1, "#e11d48"]],
  } : {
    activity: [[0, "#0b1e3a"], [0.35, "#0c4a6e"], [0.65, "#0ea5e9"], [1, "#a5f3fc"]],
    duration: [[0, "#10263a"], [0.4, "#0f766e"], [0.75, "#2dd4bf"], [1, "#ccfbf1"]],
    variability: [[0, "#1a1d3a"], [0.45, "#6d28d9"], [0.8, "#c084fc"], [1, "#f5d0fe"]],
    error: [[0, "#1f1630"], [0.4, "#9d174d"], [0.75, "#fb7185"], [1, "#ffe4e6"]],
    uncertainty: [[0, "#1f1a0e"], [0.4, "#92400e"], [0.75, "#fbbf24"], [1, "#fef3c7"]],
    bias: [[0, "#2563eb"], [0.5, "#1e293b"], [1, "#f43f5e"]],
  };

  /* ------------------------------------------------------------ data */
  const cache = {};
  /**
   * @fn api(path)
   * @brief Fetch JSON from an API path, caching the promise per path for the page's lifetime.
   * @param path Request URL, e.g. `/api/zones`.
   * @return Promise resolving to the parsed JSON body; repeated calls with the same path share one request.
   * @throws Error The returned promise rejects with the server's `message` (or `Request failed (status)`)
   *         when the response is not OK, or with the fetch/JSON error.
   */
  async function api(path) {
    if (cache[path]) return cache[path];
    cache[path] = fetch(path).then(async (r) => {
      if (!r.ok) {
        const body = await r.json().catch(() => ({}));
        throw new Error(body.message || `Request failed (${r.status})`);
      }
      return r.json();
    });
    return cache[path];
  }

  /* ------------------------------------------------------------ format */
  const nf0 = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });
  /**
   * @brief Display formatters. Every formatter returns an em dash for `null` / `undefined` (and `NaN` where checked).
   *
   * - `int(v)`: integer with thousands separators.
   * - `num(v, d = 2)`: fixed `d` decimals.
   * - `pct(v, d = 1)`: fraction `v` as a percentage with `d` decimals.
   * - `min(s, d = 1)`: seconds `s` as minutes with `d` decimals (no unit).
   * - `dur(s)`: seconds as `N min`, or `Hh MMm` from one hour up.
   * - `compact(v)`: compact notation such as `1.2M`.
   * - `signedPct(logv)`: a log ratio as a signed percentage change, `(exp(logv) - 1) * 100`.
   */
  const fmt = {
    int: (v) => (v == null ? "—" : nf0.format(v)),
    num: (v, d = 2) => (v == null || isNaN(v) ? "—" : Number(v).toFixed(d)),
    pct: (v, d = 1) => (v == null || isNaN(v) ? "—" : (v * 100).toFixed(d) + "%"),
    min: (s, d = 1) => (s == null || isNaN(s) ? "—" : (s / 60).toFixed(d)),
    dur: (s) => {
      if (s == null || isNaN(s)) return "—";
      const m = Math.round(s / 60);
      return m >= 60 ? `${Math.floor(m / 60)}h ${String(m % 60).padStart(2, "0")}m` : `${m} min`;
    },
    compact: (v) => (v == null ? "—" : Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 }).format(v)),
    signedPct: (logv) => (logv == null ? "—" : `${logv >= 0 ? "+" : ""}${((Math.exp(logv) - 1) * 100).toFixed(1)}%`),
  };

  /* ------------------------------------------------------------ dom */
  /**
   * @brief Shorthand for `querySelector`.
   * @param sel CSS selector.
   * @param root Element or document to search in (defaults to `document`).
   * @return The first matching element, or `null`.
   * @throws DOMException If `sel` is not a valid selector.
   */
  const $ = (sel, root = document) => root.querySelector(sel);
  /**
   * @brief Shorthand for `querySelectorAll` returning a real array.
   * @param sel CSS selector.
   * @param root Element or document to search in (defaults to `document`).
   * @return Array of all matching elements (possibly empty).
   * @throws DOMException If `sel` is not a valid selector.
   */
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  /**
   * @brief Create an element with attributes and inner HTML.
   * @param tag Tag name, e.g. `option`.
   * @param attrs Attribute map; the `class` key sets `className`, other keys go through `setAttribute`.
   * @param html Inner HTML (not escaped: callers escape untrusted text with `escapeHtml`).
   * @return The new, detached element.
   * @throws None.
   */
  function el(tag, attrs = {}, html = "") {
    const n = document.createElement(tag);
    Object.entries(attrs).forEach(([k, v]) => (k === "class" ? (n.className = v) : n.setAttribute(k, v)));
    n.innerHTML = html;
    return n;
  }
  /**
   * @brief Escape the five HTML-special characters so text can be inserted into markup safely.
   * @param s Any value; `null` / `undefined` become an empty string, others are stringified.
   * @return The escaped string.
   * @throws None.
   */
  function escapeHtml(s) {
    return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }
  /**
   * @brief Replace a container's content with an "Unable to load data" empty state.
   * @param container Element to fill; nothing happens if it is missing.
   * @param message Error text shown under the heading (HTML-escaped).
   * @return None.
   * @throws None.
   */
  function showError(container, message) {
    if (!container) return;
    container.innerHTML = `<div class="empty"><svg viewBox="0 0 24 24" fill="none" stroke-width="1.5"><circle cx="12" cy="12" r="9"/><path d="M12 7v6M12 16.5v.5"/></svg><h4>Unable to load data</h4><div>${escapeHtml(message)}</div></div>`;
  }
  /**
   * @brief Wire up a segmented control: clicking a `button[data-value]` marks it active and reports its value.
   * @param container Element holding the buttons (click events are delegated to it).
   * @param onChange Callback receiving the clicked button's `data-value`.
   * @return None.
   * @throws None.
   */
  function segmented(container, onChange) {
    container.addEventListener("click", (e) => {
      const b = e.target.closest("button[data-value]");
      if (!b) return;
      $$("button", container).forEach((x) => x.classList.toggle("active", x === b));
      onChange(b.dataset.value);
    });
  }

  /* ------------------------------------------------------------ plotly */
  /**
   * @brief Build a themed Plotly layout (transparent background, theme fonts, colours and axes).
   * @param extra Layout overrides, deep-merged on top of the defaults.
   * @return The merged layout object.
   * @throws None.
   */
  function layout(extra = {}) {
    const base = {
      paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
      font: { family: "Inter, system-ui, sans-serif", size: 11.5, color: C.text2 },
      margin: { l: 52, r: 16, t: 12, b: 42 },
      colorway: [C.accent, C.sky, C.amber, C.rose, C.violet, C.green],
      hoverlabel: { bgcolor: C.surface, bordercolor: C.border, font: { family: "JetBrains Mono, monospace", size: 11.5, color: C.text } },
      legend: { orientation: "h", y: 1.12, x: 0, font: { size: 11, color: C.text2 }, bgcolor: "rgba(0,0,0,0)" },
      xaxis: { gridcolor: C.grid, zerolinecolor: C.border, linecolor: C.grid, tickfont: { family: "JetBrains Mono, monospace", size: 10.5, color: C.muted }, title: { font: { size: 11.5, color: C.muted } } },
      yaxis: { gridcolor: C.grid, zerolinecolor: C.border, linecolor: C.grid, tickfont: { family: "JetBrains Mono, monospace", size: 10.5, color: C.muted }, title: { font: { size: 11.5, color: C.muted } } },
      hovermode: "closest",
    };
    return deepMerge(base, extra);
  }
  /**
   * @brief Recursively merge plain objects; arrays and scalars in `b` replace those in `a`.
   * @param a Base object or array (not modified).
   * @param b Overrides; may be `null` / `undefined`.
   * @return A new merged object (shallow copy of `a` with `b` applied).
   * @throws None.
   */
  function deepMerge(a, b) {
    const out = Array.isArray(a) ? a.slice() : { ...a };
    Object.entries(b || {}).forEach(([k, v]) => {
      out[k] = v && typeof v === "object" && !Array.isArray(v) && a[k] && typeof a[k] === "object" ? deepMerge(a[k], v) : v;
    });
    return out;
  }
  const PLOT_CONFIG = { displayModeBar: false, responsive: true };
  /**
   * @brief Render (or update) a Plotly chart with the themed layout and default config.
   * @param id Element id or the element itself.
   * @param traces Plotly trace array.
   * @param lay Layout overrides passed to `layout`.
   * @param cfg Plotly config overrides merged over `PLOT_CONFIG`.
   * @return The promise from `Plotly.react`, or `null` if the element does not exist.
   * @throws None.
   */
  function plot(id, traces, lay = {}, cfg = {}) {
    const node = typeof id === "string" ? document.getElementById(id) : id;
    if (!node) return null;
    return Plotly.react(node, traces, layout(lay), { ...PLOT_CONFIG, ...cfg });
  }

  /* ------------------------------------------------------------ map */
  const NYC_CENTER = { lat: 40.728, lon: -73.925 };
  /**
   * @brief Build a Plotly map layout centred on NYC with the theme's Carto basemap.
   * @param extra Layout overrides, deep-merged on top of the defaults (e.g. `{ map: { zoom } }`).
   * @return The merged map layout.
   * @throws None.
   */
  function mapLayout(extra = {}) {
    return deepMerge({
      paper_bgcolor: "rgba(0,0,0,0)", margin: { l: 0, r: 0, t: 0, b: 0 },
      map: { style: LIGHT ? "carto-positron" : "carto-darkmatter", center: NYC_CENTER, zoom: 10.8 },
      showlegend: false,
      hoverlabel: { bgcolor: C.surface, bordercolor: C.border, font: { family: "Inter, sans-serif", size: 12, color: C.text } },
      dragmode: "pan",
    }, extra);
  }

  /**
   * @brief Build a `choroplethmap` trace that colours H3 hexagons.
   * @param geojson Hexagon GeoJSON whose feature `id` is the H3 index.
   * @param ids H3 indexes to draw.
   * @param values One colour value per id.
   * @param opts Optional `colorscale`, `zmin`, `zmax`, `opacity`, `lineWidth`, `lineColor`,
   *        `customdata`, `hovertemplate` and `name`.
   * @return The Plotly trace object (colour bar hidden).
   * @throws None.
   */
  function hexTrace(geojson, ids, values, opts = {}) {
    return {
      type: "choroplethmap", geojson, featureidkey: "id", locations: ids, z: values,
      colorscale: opts.colorscale || SCALES.activity, zmin: opts.zmin, zmax: opts.zmax,
      marker: { opacity: opts.opacity ?? 0.78, line: { width: opts.lineWidth ?? 0.3, color: opts.lineColor || C.hexLine } },
      showscale: false, customdata: opts.customdata, hovertemplate: opts.hovertemplate || "%{z}<extra></extra>",
      name: opts.name || "zones",
    };
  }

  /**
   * @brief Draw routes as straight lines, one `scattermap` trace per value bin.
   * @param routes Route rows with `from_lat`, `from_lon`, `to_lat`, `to_lon`, `from_zone`, `to_zone`,
   *        `n` and `uncertainty_ratio`.
   * @param valueKey Route field used for binning.
   * @param bins Ascending bin edges; bin `i` holds values in `[bins[i], bins[i + 1])`.
   * @param colors Line colour for each bin.
   * @param widthFn Optional function mapping a bin index to a line width (default `1.4 + 0.6 * i`).
   * @return Array of traces; empty bins are skipped.
   * @throws None.
   */
  function routeTraces(routes, valueKey, bins, colors, widthFn) {
    const traces = [];
    for (let i = 0; i < bins.length - 1; i++) {
      const lat = [], lon = [], text = [];
      routes.filter((r) => r[valueKey] >= bins[i] && r[valueKey] < bins[i + 1]).forEach((r) => {
        lat.push(r.from_lat, r.to_lat, null);
        lon.push(r.from_lon, r.to_lon, null);
        const t = `${r.from_zone} → ${r.to_zone}<br>${r.n} June trips · P90/P50 ${fmt.num(r.uncertainty_ratio)}`;
        text.push(t, t, null);
      });
      if (!lat.length) continue;
      traces.push({
        type: "scattermap", mode: "lines", lat, lon, text, hoverinfo: "text",
        line: { width: widthFn ? widthFn(i) : 1.4 + i * 0.6, color: colors[i] }, opacity: 0.85, name: `routes-${i}`,
      });
    }
    return traces;
  }

  /**
   * @brief Robust colour range: the `lo` and `hi` quantiles of the finite values (nearest-rank, rounded down).
   * @param values Numbers; `null` and `NaN` are ignored.
   * @param lo Lower quantile (default 0.02).
   * @param hi Upper quantile (default 0.98).
   * @return `[low, high]`, or `[0, 1]` if there are no usable values.
   * @throws None.
   */
  function quantileRange(values, lo = 0.02, hi = 0.98) {
    const v = values.filter((x) => x != null && !isNaN(x)).sort((a, b) => a - b);
    if (!v.length) return [0, 1];
    return [v[Math.floor(lo * (v.length - 1))], v[Math.floor(hi * (v.length - 1))]];
  }

  /**
   * @brief Turn a Plotly colour scale into a horizontal CSS `linear-gradient` (used for legends and swatches).
   * @param scale Array of `[position, colour]` pairs with positions in 0..1.
   * @return The CSS gradient string.
   * @throws None.
   */
  function gradientCss(scale) {
    return `linear-gradient(90deg, ${scale.map(([p, c]) => `${c} ${p * 100}%`).join(", ")})`;
  }

  global.MMI = { THEME, LIGHT, C, CLUSTER_COLORS, SCALES, api, fmt, $, $$, el, escapeHtml, showError, segmented, layout, plot, PLOT_CONFIG, mapLayout, hexTrace, routeTraces, quantileRange, gradientCss };
})(window);
