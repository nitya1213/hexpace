/**
 * @file app/static/js/reliability.js
 * @brief Reliability page: quantile coverage, uncertainty by hour and weekday, error by distance and
 *        weekday, least reliable routes and zones, and the buffer-policy simulation.
 *
 * Loads `/api/reliability` and `/api/routes`; if either fails an error is shown in `#coverage-strip`.
 *
 * @author nitya
 */
(async function () {
  "use strict";
  const { api, fmt, $, plot, C, escapeHtml, showError, segmented, SCALES, mapLayout } = window.MMI;

  let rel, routes;
  try {
    [rel, routes] = await Promise.all([api("/api/reliability"), api("/api/routes")]);
  } catch (e) {
    showError($("#coverage-strip"), e.message);
    return;
  }

  /* ------------------------------------------------------------ coverage strip */
  const raw = rel.intervals.test_raw.quantiles, cal = rel.intervals.test_calibrated.quantiles;
  const c80 = rel.intervals.test_calibrated.central_80;
  const cells = ["0.1", "0.5", "0.8", "0.9"].map((q) => ({
    k: `P${Math.round(q * 100)} coverage`, v: fmt.pct(cal[q].empirical_coverage, 1),
    s: `target ${fmt.pct(+q, 0)} · raw ${fmt.pct(raw[q].empirical_coverage, 1)}`, bar: cal[q].empirical_coverage,
  }));
  cells.push({ k: "P10–P90 interval", v: fmt.pct(c80.coverage, 1), s: `median width ${fmt.min(c80.median_width_s)} min`, bar: c80.coverage });
  $("#coverage-strip").innerHTML = cells.map((i) => `<div class="instrument"><div class="kicker">${i.k}</div><div class="value">${i.v}</div><div class="sub">${i.s}</div><div class="bar"><i style="width:${i.bar * 100}%"></i></div></div>`).join("");

  /* ------------------------------------------------------------ by hour */
  /**
   * @brief `m(k)`: one by-hour column converted from seconds to minutes.
   * @param k Column name of the by-hour rows, e.g. `q50_median_s`.
   * @return Array of minutes, one per pickup hour.
   * @throws None.
   */
  const bh = rel.by_hour, h = bh.map((r) => r.pickup_hour), m = (k) => bh.map((r) => r[k] / 60);
  plot("by-hour", [
    { x: h, y: m("q90_median_s"), mode: "lines", line: { width: 0 }, hoverinfo: "skip", showlegend: false, type: "scatter" },
    { x: h, y: m("q50_median_s"), mode: "lines", line: { color: C.accent, width: 2.4, shape: "spline" }, fill: "tonexty", fillcolor: "rgba(45,212,191,0.10)", name: "Predicted P50", type: "scatter" },
    { x: h, y: m("q90_median_s"), mode: "lines", line: { color: C.amber, width: 1.8, dash: "dash", shape: "spline" }, name: "Predicted P90", type: "scatter" },
    { x: h, y: m("actual_median_s"), mode: "markers", marker: { color: C.text, size: 6 }, name: "Observed median", type: "scatter" },
    { x: h, y: m("actual_p90_s"), mode: "markers", marker: { color: C.rose, size: 6, symbol: "triangle-up" }, name: "Observed p90", type: "scatter" },
    { x: h, y: bh.map((r) => r.uncertainty_ratio), mode: "lines", yaxis: "y2", line: { color: C.amber, width: 1.2, dash: "dot" }, name: "Mean P90/P50", type: "scatter" },
  ], {
    margin: { l: 48, r: 52, t: 36, b: 40 }, hovermode: "x unified",
    xaxis: { title: { text: "pickup hour" }, dtick: 2 }, yaxis: { title: { text: "minutes" }, rangemode: "tozero" },
    yaxis2: { overlaying: "y", side: "right", gridcolor: "rgba(0,0,0,0)", title: { text: "P90/P50", font: { color: C.amber } }, tickfont: { color: C.amber, family: "JetBrains Mono", size: 10.5 } },
  });

  /* ------------------------------------------------------------ heatmap */
  const hw = rel.hour_weekday;
  const hwCfg = { uncertainty_ratio: [SCALES.uncertainty, ".2f"], rmsle: [SCALES.error, ".3f"], coverage_90: [SCALES.duration, ".1%"] };
  /**
   * @brief Draw the hour-by-weekday reliability heatmap for one metric.
   * @param k Key of `hwCfg`: `uncertainty_ratio`, `rmsle` or `coverage_90`.
   * @return None.
   * @throws None.
   */
  function drawHw(k) {
    plot("hw-heat", [{
      type: "heatmap", z: hw[k], x: [...Array(24).keys()].map((x) => `${String(x).padStart(2, "0")}h`), y: hw.days,
      colorscale: hwCfg[k][0], xgap: 2, ygap: 2,
      colorbar: { thickness: 8, outlinewidth: 0, tickfont: { family: "JetBrains Mono", size: 10, color: C.muted }, tickformat: hwCfg[k][1] },
      hovertemplate: `%{y} %{x}<br><b>%{z:${hwCfg[k][1]}}</b><extra></extra>`,
    }], { margin: { l: 40, r: 10, t: 6, b: 34 }, yaxis: { autorange: "reversed", gridcolor: "rgba(0,0,0,0)" }, xaxis: { dtick: 3, gridcolor: "rgba(0,0,0,0)" } });
  }
  drawHw("uncertainty_ratio");
  segmented($("#hw-seg"), drawHw);

  /* ------------------------------------------------------------ coverage chart */
  const qs = ["0.1", "0.5", "0.8", "0.9"];
  plot("coverage-chart", [
    { type: "bar", x: qs.map((q) => `P${q * 100}`), y: qs.map((q) => raw[q].empirical_coverage), name: "Raw", marker: { color: "rgba(122,135,163,0.5)" } },
    { type: "bar", x: qs.map((q) => `P${q * 100}`), y: qs.map((q) => cal[q].empirical_coverage), name: "Calibrated", marker: { color: C.accent } },
    { type: "scatter", mode: "markers", x: qs.map((q) => `P${q * 100}`), y: qs.map((q) => +q), name: "Target", marker: { symbol: "line-ew", size: 34, line: { width: 2.5, color: C.amber } } },
  ], { barmode: "group", margin: { l: 44, r: 10, t: 30, b: 34 }, yaxis: { tickformat: ".0%", range: [0, 1] }, hovermode: "x unified" });

  /* ------------------------------------------------------------ distance / weekday */
  /**
   * @brief Combined chart of RMSLE bars and mean P90/P50 line (second axis) per segment.
   * @param id Chart element id.
   * @param rows Segment rows with `rmsle`, `uncertainty_ratio` and the segment column.
   * @param key Segment column used for the x axis.
   * @return None.
   * @throws None.
   */
  function errSpread(id, rows, key) {
    plot(id, [
      { type: "bar", x: rows.map((r) => r[key]), y: rows.map((r) => r.rmsle), name: "RMSLE", marker: { color: C.rose, opacity: 0.8 } },
      { type: "scatter", mode: "lines+markers", x: rows.map((r) => r[key]), y: rows.map((r) => r.uncertainty_ratio), name: "P90/P50", yaxis: "y2", line: { color: C.amber, width: 2 }, marker: { size: 7 } },
    ], {
      margin: { l: 44, r: 44, t: 30, b: 44 }, hovermode: "x unified", yaxis: { title: { text: "RMSLE" } },
      yaxis2: { overlaying: "y", side: "right", gridcolor: "rgba(0,0,0,0)", tickfont: { color: C.amber, family: "JetBrains Mono", size: 10.5 } },
    });
  }
  errSpread("by-distance", rel.by_distance, "distance_band");
  errSpread("by-weekday", rel.by_weekday, "weekday");

  /* ------------------------------------------------------------ routes */
  const lr = routes.least_reliable;
  $("#routes-sub").textContent = `${routes.total_routes} H3 r${routes.resolution} routes had ≥ ${routes.min_trips} June trips. Ranked by mean P90/P50; the buffer column is how much longer the conservative estimate is than the median.`;
  const rmin = Math.min(...lr.map((r) => r.uncertainty_ratio)), rmax = Math.max(...lr.map((r) => r.uncertainty_ratio));
  /**
   * @brief Colour for a route's P90/P50 ratio, linearly interpolated from `C.rampFrom` to `C.rampTo`
   *        across the range of the listed routes.
   * @param v P90/P50 ratio.
   * @return CSS `rgb(...)` colour string.
   * @throws None.
   */
  const colorFor = (v) => {
    const t = (v - rmin) / Math.max(rmax - rmin, 1e-9);
    const a = C.rampFrom, b = C.rampTo;
    return `rgb(${a.map((x, i) => Math.round(x + (b[i] - x) * t)).join(",")})`;
  };
  const traces = lr.map((r) => ({
    type: "scattermap", mode: "lines+markers", lat: [r.from_lat, r.to_lat], lon: [r.from_lon, r.to_lon],
    line: { width: 2.5, color: colorFor(r.uncertainty_ratio) }, marker: { size: [5, 9], color: colorFor(r.uncertainty_ratio) },
    hovertext: `${r.from_zone} → ${r.to_zone}<br>P90/P50 ${fmt.num(r.uncertainty_ratio)} · ${r.n} trips`, hoverinfo: "text",
  }));
  Plotly.react($("#routes-map"), traces, mapLayout({ map: { zoom: 11.2, center: { lat: 40.75, lon: -73.97 } } }), { displayModeBar: false, responsive: true, scrollZoom: true });
  $("#routes-table").innerHTML = `<thead><tr><th>Route</th><th class="n">trips</th><th class="n">P50</th><th class="n">P90</th><th class="n">buffer</th><th class="n">P90/P50</th><th class="n">cov.</th></tr></thead><tbody>` +
    lr.map((r) => `<tr><td style="font-size:12px;line-height:1.35">${escapeHtml(r.from_zone)}<div class="muted">→ ${escapeHtml(r.to_zone)}</div></td><td class="n">${r.n}</td><td class="n">${fmt.min(r.q50_median_s)}</td><td class="n">${fmt.min(r.q90_median_s)}</td><td class="n">+${fmt.min(r.buffer_s)}</td><td class="n" style="color:${colorFor(r.uncertainty_ratio)}">${fmt.num(r.uncertainty_ratio)}</td><td class="n">${fmt.pct(r.coverage_90, 0)}</td></tr>`).join("") + "</tbody>";

  /* ------------------------------------------------------------ zone tables */
  /**
   * @brief Fill a zone ranking table with the first 10 rows: zone, trips, the ranking metric and bias.
   * @param id Selector of the table element, e.g. `#z-err`.
   * @param rows Zone rows with `taxi_zone`, `borough`, `h3`, `n`, `bias_log` and the metric column.
   * @param key Metric column (`rmsle` or `uncertainty_ratio`); also picks the column header.
   * @param f Formatter for the metric value.
   * @return None.
   * @throws None.
   */
  function zoneTable(id, rows, key, f) {
    $(id).innerHTML = `<thead><tr><th>Zone</th><th class="n">trips</th><th class="n">${key === "rmsle" ? "RMSLE" : "P90/P50"}</th><th class="n">bias</th></tr></thead><tbody>` +
      rows.slice(0, 10).map((r) => `<tr><td>${escapeHtml(r.taxi_zone || r.h3)}<div class="muted" style="font-size:11px">${escapeHtml(r.borough || "")} · <span class="mono">hex ${escapeHtml(r.h3.replace(/f+$/, "").slice(-4))}</span></div></td><td class="n">${fmt.int(r.n)}</td><td class="n">${f(r[key])}</td><td class="n">${fmt.signedPct(r.bias_log)}</td></tr>`).join("") + "</tbody>";
  }
  zoneTable("#z-unrel", rel.pickup_zones_least_reliable, "uncertainty_ratio", (v) => fmt.num(v, 2));
  zoneTable("#z-err", rel.pickup_zones_highest_error, "rmsle", (v) => fmt.num(v, 3));
  zoneTable("#z-derr", rel.dropoff_zones_highest_error, "rmsle", (v) => fmt.num(v, 3));

  /* ------------------------------------------------------------ simulation */
  const sim = rel.simulation;
  $("#sim-label").textContent = sim.label;
  $("#sim-assumptions").innerHTML = sim.assumptions.map((a) => `<li>${escapeHtml(a)}</li>`).join("");
  $("#sim-table").innerHTML = `<thead><tr><th>Policy</th><th class="n">on-time</th><th class="n">avg buffer</th><th class="n">slack if early</th><th class="n">late by (if late)</th><th class="n">p95 lateness</th></tr></thead><tbody>` +
    sim.policies.map((p) => `<tr class="${p.policy.startsWith("Quantile P90") ? "hl" : ""}"><td>${escapeHtml(p.policy)}</td><td class="n">${fmt.pct(p.on_time_rate, 1)}</td><td class="n">${fmt.num(p.mean_buffer_over_point_min, 1)} min</td><td class="n">${fmt.num(p.mean_slack_when_early_min, 1)} min</td><td class="n">${fmt.num(p.mean_lateness_when_late_min, 1)} min</td><td class="n">${fmt.num(p.p95_lateness_min, 1)} min</td></tr>`).join("") + "</tbody>";
  const bd = sim.by_distance;
  plot("sim-distance", [
    { type: "bar", x: bd.map((r) => r.distance_band), y: bd.map((r) => r.buffer_uniform_90_min), name: "Uniform buffer (min)", marker: { color: "rgba(122,135,163,0.55)" } },
    { type: "bar", x: bd.map((r) => r.distance_band), y: bd.map((r) => r.buffer_p90_min), name: "P90 buffer (min)", marker: { color: C.accent } },
    { type: "scatter", mode: "lines+markers", x: bd.map((r) => r.distance_band), y: bd.map((r) => r.on_time_uniform_90), name: "On-time · uniform", yaxis: "y2", line: { color: C.muted, width: 1.6, dash: "dot" } },
    { type: "scatter", mode: "lines+markers", x: bd.map((r) => r.distance_band), y: bd.map((r) => r.on_time_p90), name: "On-time · P90", yaxis: "y2", line: { color: C.amber, width: 2 } },
  ], {
    barmode: "group", margin: { l: 44, r: 50, t: 40, b: 44 }, hovermode: "x unified", yaxis: { title: { text: "buffer (min)" } },
    yaxis2: { overlaying: "y", side: "right", tickformat: ".0%", range: [0.7, 1], gridcolor: "rgba(0,0,0,0)", tickfont: { color: C.amber, family: "JetBrains Mono", size: 10.5 } },
  });
})();
