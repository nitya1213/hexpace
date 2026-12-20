/**
 * @file app/static/js/overview.js
 * @brief Overview page: headline instruments, insights, hour-by-weekday heatmap, daily volume,
 *        duration histogram, data-quality waterfall and the Mobility Network Map.
 *
 * Loads `/api/overview`, then `/api/zones`, `/api/zones/geojson` and `/api/routes` for the map. A
 * failed overview request shows an error in `#instruments`; a failed map load shows one over the map.
 *
 * @author nitya
 */
(async function () {
  "use strict";
  const { api, fmt, $, el, plot, C, escapeHtml, showError, segmented, SCALES, gradientCss } = window.MMI;

  let ov;
  try {
    ov = await api("/api/overview");
  } catch (e) {
    showError($("#instruments"), e.message);
    return;
  }

  /* ------------------------------------------------------------ instruments */
  const d = ov.dataset, m = ov.model;
  const improvement = 1 - m.test.rmsle / m.baseline.rmsle;
  const inst = [
    { k: "Trips analysed", v: fmt.compact(d.clean_rows), s: `${fmt.int(d.raw_rows)} raw · ${fmt.num(d.removed_pct, 2)}% filtered`, bar: d.clean_rows / d.raw_rows },
    { k: "Median trip", v: fmt.min(d.median_duration_s), u: "min", s: `P90 ${fmt.min(d.p90_duration_s)} min · ${fmt.num(d.median_distance_km, 2)} km median`, bar: d.median_duration_s / d.p90_duration_s },
    { k: "Mean trip", v: fmt.min(d.mean_duration_s), u: "min", s: `${fmt.compact(d.total_taxi_hours)} taxi-hours analysed`, bar: d.mean_duration_s / d.p90_duration_s },
    { k: "Holdout RMSLE", v: fmt.num(m.test.rmsle, 3), s: `<span class="up">−${fmt.pct(improvement, 0)}</span> vs mean baseline (${fmt.num(m.baseline.rmsle, 3)})`, bar: improvement },
    { k: "Within ±20%", v: fmt.pct(m.test.within_20pct, 1), s: `Median abs. error ${fmt.min(m.test.medae_s)} min`, bar: m.test.within_20pct },
    { k: "P90 coverage", v: fmt.pct(m.p90_coverage, 1), s: "Calibrated quantile · target 90%", bar: m.p90_coverage },
  ];
  $("#instruments").innerHTML = inst.map((i) => `
    <div class="instrument">
      <div class="kicker">${i.k}</div>
      <div class="value">${i.v}${i.u ? `<small>${i.u}</small>` : ""}</div>
      <div class="sub">${i.s}</div>
      <div class="bar"><i style="width:0%" data-w="${Math.max(0, Math.min(1, i.bar)) * 100}%"></i></div>
    </div>`).join("");
  requestAnimationFrame(() => document.querySelectorAll(".instrument .bar i").forEach((b) => (b.style.width = b.dataset.w)));

  /* ------------------------------------------------------------ insights */
  $("#insights").innerHTML = ov.insights.map((x, i) => `
    <article class="insight fade-in" style="animation-delay:${i * 50}ms">
      <span class="idx">${String(i + 1).padStart(2, "0")}</span>
      <div class="kicker">${escapeHtml(x.kicker)}</div>
      <h3>${escapeHtml(x.headline)}</h3>
      <p>${escapeHtml(x.detail)}</p>
    </article>`).join("");

  /* ------------------------------------------------------------ heatmap */
  const hm = ov.heatmap;
  const heatCfg = {
    trips: { title: "trips", scale: SCALES.activity, f: (v) => fmt.int(v) },
    median_duration_s: { title: "min", scale: SCALES.duration, f: (v) => fmt.min(v), tr: (v) => v / 60 },
    median_speed_kmh: { title: "km/h", scale: SCALES.duration, f: (v) => fmt.num(v, 1) },
  };
  /**
   * @brief Draw the hour-by-weekday heatmap for one metric.
   * @param metric Key of `heatCfg`: `trips`, `median_duration_s` (shown in minutes) or `median_speed_kmh`.
   * @return None.
   * @throws None.
   */
  function drawHeat(metric) {
    const cfg = heatCfg[metric];
    const z = hm[metric].map((row) => row.map((v) => (v == null ? null : cfg.tr ? cfg.tr(v) : v)));
    plot("heatmap", [{
      type: "heatmap", z, x: [...Array(24).keys()].map((h) => `${String(h).padStart(2, "0")}h`), y: hm.days,
      colorscale: cfg.scale, xgap: 2, ygap: 2,
      colorbar: { thickness: 8, outlinewidth: 0, tickfont: { family: "JetBrains Mono", size: 10, color: C.muted }, title: { text: cfg.title, font: { size: 10, color: C.muted } } },
      hovertemplate: "%{y} %{x}<br><b>%{z:.1f}</b> " + cfg.title + "<extra></extra>",
    }], { margin: { l: 44, r: 10, t: 6, b: 34 }, yaxis: { autorange: "reversed", gridcolor: "rgba(0,0,0,0)" }, xaxis: { gridcolor: "rgba(0,0,0,0)", dtick: 2 } });
  }
  drawHeat("trips");
  segmented($("#heat-seg"), drawHeat);

  /* ------------------------------------------------------------ daily + hist */
  plot("daily", [{
    type: "scatter", mode: "lines", x: ov.daily_trips.dates, y: ov.daily_trips.trips, fill: "tozeroy",
    line: { color: C.accent, width: 1.4 }, fillcolor: "rgba(45,212,191,0.08)", hovertemplate: "%{x}<br><b>%{y:,}</b> trips<extra></extra>",
  }], { margin: { l: 48, r: 10, t: 6, b: 30 }, yaxis: { tickformat: "~s" } });

  const e = ov.duration_hist.edges_min;
  plot("durhist", [{
    type: "bar", x: e.slice(0, -1).map((v, i) => (v + e[i + 1]) / 2), y: ov.duration_hist.counts,
    marker: { color: C.sky, opacity: 0.75 }, hovertemplate: "%{x:.0f} min<br><b>%{y:,}</b> trips<extra></extra>",
  }], { margin: { l: 48, r: 10, t: 6, b: 34 }, bargap: 0.08, xaxis: { title: { text: "minutes" } }, yaxis: { tickformat: "~s" } });

  /* ------------------------------------------------------------ waterfall */
  const wf = ov.quality_waterfall;
  const steps = wf.slice(1).map((s, i) => ({ step: s.step.replaceAll("_", " "), removed: wf[i].remaining - s.remaining })).filter((s) => s.removed > 0);
  plot("waterfall", [{
    type: "waterfall", orientation: "h",
    y: ["raw records", ...steps.map((s) => s.step), "model-ready"],
    x: [wf[0].remaining, ...steps.map((s) => -s.removed), 0],
    measure: ["absolute", ...steps.map(() => "relative"), "total"],
    text: [fmt.int(wf[0].remaining), ...steps.map((s) => "−" + fmt.int(s.removed)), fmt.int(wf[wf.length - 1].remaining)],
    textposition: "outside", textfont: { family: "JetBrains Mono", size: 10.5, color: C.text2 },
    connector: { line: { color: C.border, width: 1 } },
    increasing: { marker: { color: C.accent } }, decreasing: { marker: { color: C.rose } }, totals: { marker: { color: C.accent } },
    hovertemplate: "%{y}: %{text}<extra></extra>",
  }], { margin: { l: 150, r: 70, t: 6, b: 30 }, yaxis: { autorange: "reversed", gridcolor: "rgba(0,0,0,0)" }, xaxis: { type: "log", title: { text: "records (log scale)" } } });

  /* ------------------------------------------------------------ map */
  try {
    const [zones, geojson, routes] = await Promise.all([api("/api/zones"), api("/api/zones/geojson"), api("/api/routes")]);
    window.MMI_ZONE_RES = zones.resolution;
    $("#zone-res").textContent = zones.resolution;
    const map = new MobilityMap({ node: $("#map"), legend: $("#legend"), inspector: $("#inspector"), zones, geojson, routes, layer: "pickups" });
    const sw = $("#layer-switch");
    Object.entries(window.MOBILITY_LAYERS).forEach(([k, cfg]) => {
      const swatch = cfg.categorical ? "linear-gradient(90deg,#2dd4bf,#60a5fa,#fbbf24,#f472b6)" : gradientCss(cfg.scale);
      const b = el("button", { class: `layer-btn${k === map.layer ? " active" : ""}`, "data-layer": k }, `<span>${cfg.label}</span><span class="sw" style="background:${swatch}"></span>`);
      b.addEventListener("click", () => {
        sw.querySelectorAll(".layer-btn").forEach((x) => x.classList.toggle("active", x === b));
        map.setLayer(k);
      });
      sw.appendChild(b);
    });
    const tr = el("label", { class: "toggle-row" }, `<span>Route overlay</span><span class="switch"><input type="checkbox" id="routes-toggle"><span></span></span>`);
    sw.appendChild(tr);
    $("#routes-toggle").addEventListener("change", (ev) => map.setRoutes(ev.target.checked));
    map.render();
    $("#map-loading").classList.add("done");
  } catch (err) {
    showError($("#map").parentElement, err.message);
  }
})();
