/**
 * @file app/static/js/zones.js
 * @brief Zones page: cluster map with borough and layer filters, cluster list and profile
 *        (centroid, hourly patterns, model error, composition), and clustering diagnostics
 *        (k sweep, DBSCAN sweep, H3 resolution choice, borough summary).
 *
 * Loads `/api/zones`, `/api/zones/geojson`, `/api/clusters` and `/api/model`; if any fails an error is
 * shown over the map.
 *
 * @author nitya
 */
(async function () {
  "use strict";
  const { api, fmt, $, el, plot, C, CLUSTER_COLORS, escapeHtml, showError } = window.MMI;

  let zones, geojson, clusters, model;
  try {
    [zones, geojson, clusters, model] = await Promise.all([api("/api/zones"), api("/api/zones/geojson"), api("/api/clusters"), api("/api/model")]);
  } catch (e) {
    showError($("#map").parentElement, e.message);
    return;
  }
  window.MMI_ZONE_RES = zones.resolution;
  const profiles = clusters.profiles;
  /**
   * @brief Colour of a cluster (cycles through `CLUSTER_COLORS`).
   * @param c Cluster id.
   * @return CSS colour string.
   * @throws None.
   */
  const colorOf = (c) => CLUSTER_COLORS[c % CLUSTER_COLORS.length];
  const FEATURE_LABELS = {
    log_trips: "Trip volume", log_median_distance_km: "Trip distance", median_speed_kmh: "Pace",
    speed_variability: "Pace variability", peak_share: "Peak-hour share", night_share: "Night share",
    weekend_share: "Weekend share", peak_slowdown: "Peak slowdown",
  };

  $("#zone-chips").innerHTML = `
    <span class="chip accent">k = ${clusters.choice.k}</span>
    <span class="chip">Zones profiled <b>${fmt.int(zones.zones.length)}</b></span>
    <span class="chip">H3 <b>r${zones.resolution}</b></span>`;

  /* ------------------------------------------------------------ map */
  const map = new MobilityMap({ node: $("#map"), legend: $("#legend"), inspector: $("#inspector"), zones, geojson, layer: "clusters", zoom: 10.6 });
  const boroughs = [...new Set(zones.zones.map((z) => z.borough))].sort();
  boroughs.forEach((b) => $("#borough-filter").appendChild(el("option", { value: b }, b)));
  $("#borough-filter").addEventListener("change", (e) => map.setFilter({ borough: e.target.value }));
  Object.entries(window.MOBILITY_LAYERS).forEach(([k, cfg]) => {
    const o = el("option", { value: k }, cfg.label);
    if (k === "clusters") o.selected = true;
    $("#layer-select").appendChild(o);
  });
  $("#layer-select").addEventListener("change", (e) => map.setLayer(e.target.value));
  map.render();
  $("#map-loading").classList.add("done");

  /* ------------------------------------------------------------ cluster list */
  let selected = null;
  $("#cluster-list").innerHTML = profiles.map((p) => `
    <button class="cluster-item" data-c="${p.cluster}">
      <span class="sw" style="background:${colorOf(p.cluster)}"></span>
      <span><h4>${escapeHtml(p.name)}</h4><span class="sub">${p.zones} zones · ${fmt.min(p.median_duration_s)} min median · ${fmt.num(p.median_speed_kmh, 1)} km/h</span></span>
      <span class="share">${fmt.pct(p.trip_share, 0)}</span>
    </button>`).join("");
  $("#cluster-list").addEventListener("click", (e) => {
    const b = e.target.closest(".cluster-item");
    if (!b) return;
    const c = +b.dataset.c;
    selected = selected === c ? null : c;
    document.querySelectorAll(".cluster-item").forEach((x) => x.classList.toggle("active", +x.dataset.c === selected));
    map.setFilter({ clusters: selected == null ? null : new Set([selected]) });
    renderProfile(selected == null ? profiles[0].cluster : selected);
  });

  /* ------------------------------------------------------------ profile */
  /**
   * @brief Show one cluster's profile: title, key stats, centroid z-scores, hourly trip share and pace
   *        against the other clusters, error per cluster (this one highlighted), borough mix and busiest zones.
   * @param c Cluster id.
   * @return None.
   * @throws TypeError If no profile exists for `c`.
   */
  function renderProfile(c) {
    const p = profiles.find((x) => x.cluster === c);
    const color = colorOf(c);
    $("#profile-title").innerHTML = `<span style="color:${color}">●</span> ${escapeHtml(p.name)}`;
    $("#profile-sub").textContent = `${p.zones} zones · ${fmt.int(p.trips)} pickups (${fmt.pct(p.trip_share, 1)} of profiled trips)`;
    const err = p.model_error || {};
    const stats = [
      ["Median duration", fmt.min(p.median_duration_s), "min"], ["Median distance", fmt.num(p.median_distance_km, 2), "km"],
      ["Median pace", fmt.num(p.median_speed_kmh, 1), "km/h"], ["Pace variability", fmt.num(p.speed_variability, 3), "σ log"],
      ["Peak share", fmt.pct(p.peak_share, 1), ""], ["Peak slowdown", fmt.num(p.peak_slowdown, 2), "×"],
      ["June RMSLE", fmt.num(err.rmsle, 3), ""], ["P90 coverage", fmt.pct(err.coverage_90, 1), ""],
    ];
    $("#profile-stats").innerHTML = stats.map(([k, v, u]) => `<div class="stat"><div class="kicker">${k}</div><div class="v">${v}<small>${u}</small></div></div>`).join("");

    const feats = clusters.features;
    const z = feats.map((f) => p.centroid_z[f]);
    plot("centroid-chart", [{
      type: "bar", orientation: "h", y: feats.map((f) => FEATURE_LABELS[f] || f), x: z,
      marker: { color: z.map((v) => (v >= 0 ? color : "rgba(122,135,163,0.55)")) },
      hovertemplate: "%{y}: %{x:+.2f} σ<extra></extra>",
    }], { margin: { l: 120, r: 16, t: 6, b: 34 }, yaxis: { autorange: "reversed", gridcolor: "rgba(0,0,0,0)" }, xaxis: { zeroline: true, zerolinecolor: C.muted, title: { text: "standard deviations" } } });

    const hours = [...Array(24).keys()];
    const others = profiles.filter((x) => x.cluster !== c);
    plot("hourly-chart", [
      ...others.map((o) => ({ x: hours, y: o.hourly_trip_share, mode: "lines", line: { color: "rgba(122,135,163,0.28)", width: 1 }, hoverinfo: "skip", type: "scatter" })),
      { x: hours, y: p.hourly_trip_share, mode: "lines", line: { color, width: 2.6, shape: "spline" }, fill: "tozeroy", fillcolor: color + "18", type: "scatter", hovertemplate: "%{x}:00 · %{y:.1%}<extra></extra>" },
    ], { showlegend: false, margin: { l: 44, r: 10, t: 6, b: 34 }, yaxis: { tickformat: ".0%" }, xaxis: { dtick: 3, title: { text: "pickup hour" } } });
    plot("speed-chart", [
      ...others.map((o) => ({ x: hours, y: o.hourly_median_speed_kmh, mode: "lines", line: { color: "rgba(122,135,163,0.28)", width: 1 }, hoverinfo: "skip", type: "scatter" })),
      { x: hours, y: p.hourly_median_speed_kmh, mode: "lines", line: { color, width: 2.6, shape: "spline" }, type: "scatter", hovertemplate: "%{x}:00 · %{y:.1f} km/h<extra></extra>" },
    ], { showlegend: false, margin: { l: 44, r: 10, t: 6, b: 34 }, xaxis: { dtick: 3, title: { text: "pickup hour" } }, yaxis: { title: { text: "km/h" } } });

    const names = profiles.map((x) => x.name);
    /**
     * @brief One June model-error metric for every cluster, in profile order.
     * @param k Metric key of `model_error`, e.g. `rmsle`.
     * @return Array of values (`undefined` where a cluster has no error stats).
     * @throws None.
     */
    const metric = (k) => profiles.map((x) => (x.model_error || {})[k]);
    plot("cluster-error", [
      { type: "bar", x: names, y: metric("rmsle"), name: "RMSLE", marker: { color: profiles.map((x) => (x.cluster === c ? colorOf(x.cluster) : "rgba(122,135,163,0.35)")) }, hovertemplate: "%{x}<br>RMSLE %{y:.3f}<extra></extra>" },
      { type: "scatter", mode: "markers+lines", x: names, y: metric("uncertainty_ratio"), name: "Mean P90/P50", yaxis: "y2", line: { color: C.amber, width: 1.5, dash: "dot" }, marker: { size: 8, color: C.amber }, hovertemplate: "%{x}<br>P90/P50 %{y:.2f}<extra></extra>" },
    ], {
      margin: { l: 48, r: 48, t: 30, b: 80 }, xaxis: { tickangle: -18, tickfont: { family: "Inter", size: 10.5 } },
      yaxis: { title: { text: "RMSLE (June)" } },
      yaxis2: { overlaying: "y", side: "right", title: { text: "P90 / P50", font: { color: C.amber } }, gridcolor: "rgba(0,0,0,0)", tickfont: { color: C.amber, family: "JetBrains Mono", size: 10.5 } },
    });

    const mix = Object.entries(p.borough_mix).map(([b, s]) => `<div style="display:grid;grid-template-columns:110px 1fr 52px;gap:10px;align-items:center;margin:6px 0;font-size:12.5px">
      <span class="muted">${escapeHtml(b)}</span><div style="height:8px;background:var(--surface-3);border-radius:4px"><div style="width:${s * 100}%;height:100%;background:${color};border-radius:4px"></div></div><span class="num" style="text-align:right">${fmt.pct(s, 0)}</span></div>`).join("");
    const top = p.top_zones.map((t) => `<tr><td>${escapeHtml(t.taxi_zone)}</td><td class="muted">${escapeHtml(t.borough)}</td><td class="n">${t.cells ?? 1}</td><td class="n">${fmt.int(t.trips)}</td></tr>`).join("");
    $("#composition").innerHTML = `<div class="kicker" style="margin-bottom:6px">Borough mix (by trips)</div>${mix}
      <div class="kicker" style="margin:16px 0 6px">Busiest zones in this regime</div>
      <table class="data"><thead><tr><th>TLC zone</th><th>Borough</th><th class="n">H3 cells</th><th class="n">Pickups</th></tr></thead><tbody>${top}</tbody></table>`;
  }
  renderProfile(profiles[0].cluster);

  /* ------------------------------------------------------------ diagnostics */
  const sw = clusters.sweep;
  $("#k-rule").textContent = `Selection rule: ${clusters.choice.rule}.${clusters.choice.fallback_used ? " No k met the stability bar, so the highest-silhouette solution overall was used." : ""} Geographic coherence lift ${fmt.num(clusters.coherence.lift, 2)}× (adjacent zones share a regime ${fmt.pct(clusters.coherence.neighbour_agreement, 0)} of the time vs ${fmt.pct(clusters.coherence.random_baseline, 0)} by chance).`;
  plot("k-chart", [
    { x: sw.map((r) => r.k), y: sw.map((r) => r.silhouette), name: "Silhouette", mode: "lines+markers", line: { color: C.accent, width: 2 }, marker: { size: 7 }, type: "scatter" },
    { x: sw.map((r) => r.k), y: sw.map((r) => r.stability_ari_mean), name: "Bootstrap ARI", mode: "lines+markers", line: { color: C.sky, width: 2, dash: "dot" }, marker: { size: 7 }, type: "scatter" },
    { x: sw.map((r) => r.k), y: sw.map((r) => r.geo_coherence_lift), name: "Geo coherence lift", yaxis: "y2", mode: "lines+markers", line: { color: C.amber, width: 1.5 }, marker: { size: 6 }, type: "scatter" },
  ], {
    margin: { l: 48, r: 48, t: 30, b: 40 }, hovermode: "x unified",
    shapes: [{ type: "line", x0: clusters.choice.k, x1: clusters.choice.k, yref: "paper", y0: 0, y1: 1, line: { color: C.border, width: 2 } }],
    xaxis: { title: { text: "k" }, dtick: 1 }, yaxis: { title: { text: "score" }, range: [0, 1] },
    yaxis2: { overlaying: "y", side: "right", gridcolor: "rgba(0,0,0,0)", tickfont: { color: C.amber, family: "JetBrains Mono", size: 10.5 }, title: { text: "lift", font: { color: C.amber } } },
  });

  const db = clusters.dbscan;
  $("#db-note").textContent = db.best.role === "outlier detection"
    ? `No eps produced two or more dense groups: zone behaviour forms one continuous density core. DBSCAN is therefore used to flag low-density "atypical" zones (eps at the ${Math.round(db.best.eps_quantile * 100)}th percentile of the k-distance curve, ${fmt.pct(db.best.noise_share, 1)} of zones), which the inspector marks.`
    : `Best DBSCAN configuration (highest silhouette with ≤ 30% noise): eps = ${fmt.num(db.best.eps, 2)}, ${db.best.n_clusters} dense groups, ${fmt.pct(db.best.noise_share, 1)} noise.` +
      (db.best.largest_cluster_share > 0.8
        ? ` The largest group holds ${fmt.pct(db.best.largest_cluster_share, 0)} of zones: density-based clustering sees one continuous core plus a small distinct pocket, so K-Means provides the regimes and DBSCAN noise points are marked as atypical zones in the inspector.`
        : "");
  $("#db-table").innerHTML = `<thead><tr><th class="n">eps quantile</th><th class="n">eps</th><th class="n">clusters</th><th class="n">noise</th><th class="n">largest</th><th class="n">silhouette</th></tr></thead><tbody>` +
    db.sweep.map((r) => `<tr class="${r.eps_quantile === db.best.eps_quantile ? "hl" : ""}"><td class="n">${r.eps_quantile}</td><td class="n">${fmt.num(r.eps, 2)}</td><td class="n">${r.n_clusters}</td><td class="n">${fmt.pct(r.noise_share, 1)}</td><td class="n">${fmt.pct(r.largest_cluster_share, 0)}</td><td class="n">${r.silhouette_non_noise == null ? "—" : fmt.num(r.silhouette_non_noise, 3)}</td></tr>`).join("") + "</tbody>";

  const zr = model.experiments.zone_resolution;
  if (zr) {
    $("#res-rule").textContent = `Rule: ${zr.rule}. A stable zone profile needs ≥ 300 pickups; finer grids fragment activity.`;
    $("#res-table").innerHTML = `<thead><tr><th>H3</th><th class="n">zones</th><th class="n">≥300 trips</th><th class="n">trip coverage</th><th class="n">median trips / zone</th></tr></thead><tbody>` +
      zr.table.map((r) => `<tr class="${r.resolution === zr.resolution ? "hl" : ""}"><td>r${r.resolution}</td><td class="n">${fmt.int(r.zones_total)}</td><td class="n">${fmt.int(r.zones_eligible)}</td><td class="n">${fmt.pct(r.trip_coverage, 1)}</td><td class="n">${fmt.int(r.median_trips_per_eligible_zone)}</td></tr>`).join("") + "</tbody>";
  }
  $("#borough-table").innerHTML = `<thead><tr><th>Borough</th><th class="n">zones</th><th class="n">trip share</th><th class="n">median dur.</th><th class="n">pace</th><th class="n">variability</th></tr></thead><tbody>` +
    zones.boroughs.map((b) => `<tr><td>${escapeHtml(b.borough)}</td><td class="n">${fmt.int(b.zones)}</td><td class="n">${fmt.pct(b.trip_share, 1)}</td><td class="n">${fmt.min(b.trip_weighted_median_duration_s)} min</td><td class="n">${fmt.num(b.trip_weighted_speed_kmh, 1)} km/h</td><td class="n">${fmt.num(b.trip_weighted_speed_variability, 3)}</td></tr>`).join("") + "</tbody>";
})();
