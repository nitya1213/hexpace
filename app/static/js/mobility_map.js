/**
 * @file app/static/js/mobility_map.js
 * @brief Mobility Network Map: H3 hexagon layers, route overlay, legend and zone inspector.
 *
 * Exports `window.MobilityMap` (the map class) and `window.MOBILITY_LAYERS` (the layer catalogue).
 * Used by the Overview and Zones pages.
 *
 * @author nitya
 */
(function (global) {
  "use strict";
  const { C, CLUSTER_COLORS, SCALES, fmt, $, escapeHtml, gradientCss } = global.MMI;

  /**
   * @brief Catalogue of map layers keyed by layer id.
   *
   * Each entry has a `label`, a zone `field`, a `desc`, and either `categorical: true` (clusters) or a
   * sequential `scale` with a `unit` and a value formatter `fmtv`. Optional flags: `log` (colour by
   * `log10` of the value), `transform` (e.g. seconds to minutes) and `diverging` (symmetric range
   * around zero).
   */
  const LAYERS = {
    pickups: { label: "Pickup activity", field: "trips", scale: SCALES.activity, log: true, unit: "pickups (Jan–Jun)",
      desc: "Trips originating in each zone, log scale.", fmtv: fmt.compact },
    dropoffs: { label: "Drop-off activity", field: "dropoffs", scale: SCALES.activity, log: true, unit: "drop-offs (Jan–Jun)",
      desc: "Trips ending in each zone, log scale.", fmtv: fmt.compact },
    clusters: { label: "Mobility clusters", field: "cluster", categorical: true,
      desc: "K-Means regimes discovered from zone behaviour profiles." },
    duration: { label: "Median trip duration", field: "median_duration_s", scale: SCALES.duration, transform: (v) => v / 60,
      unit: "minutes", desc: "Median duration of trips starting in the zone.", fmtv: (v) => fmt.num(v, 1) },
    variability: { label: "Travel-time variability", field: "speed_variability", scale: SCALES.variability,
      unit: "σ of log pace", desc: "Spread of distance-normalised pace — how unpredictable trips from here are.", fmtv: (v) => fmt.num(v, 2) },
    error: { label: "Prediction error", field: "test_rmsle", scale: SCALES.error, unit: "RMSLE · June holdout",
      desc: "Observed model error on unseen June trips (zones with ≥100 trips).", fmtv: (v) => fmt.num(v, 3) },
    bias: { label: "Over / under-prediction", field: "test_bias_log", scale: SCALES.bias, diverging: true,
      unit: "mean log(pred/actual)", desc: "Blue = model under-predicts, red = over-predicts.", fmtv: fmt.signedPct },
    uncertainty: { label: "Prediction uncertainty", field: "test_uncertainty_ratio", scale: SCALES.uncertainty,
      unit: "mean P90 / P50", desc: "How much wider the conservative estimate is than the median (forecast spread, not congestion).", fmtv: (v) => fmt.num(v, 2) },
  };

  /**
   * @brief Interactive Plotly map of H3 zones with switchable layers, filters, a route overlay and a
   *        hover/click zone inspector.
   */
  class MobilityMap {
    /**
     * @brief Create the map (nothing is drawn until `render`).
     * @param opts Options: `node` (map element), `legend` and `inspector` (optional elements), `zones`
     *        (the `/api/zones` payload), `geojson`, optional `routes` (the `/api/routes` payload),
     *        `layer` (default `pickups`), `showRoutes`, `onSelect` (called with the clicked zone) and `zoom`.
     * @return None.
     * @throws TypeError If `opts.zones` is missing.
     */
    constructor(opts) {
      this.node = opts.node;
      this.legendNode = opts.legend;
      this.inspectorNode = opts.inspector;
      this.zones = opts.zones.zones;
      this.clusterNames = opts.zones.cluster_names;
      this.geojson = opts.geojson;
      this.routes = opts.routes || null;
      this.layer = opts.layer || "pickups";
      this.showRoutes = !!opts.showRoutes;
      this.filter = { borough: "all", clusters: null };
      this.onSelect = opts.onSelect || null;
      this.byId = Object.fromEntries(this.zones.map((z) => [z.h3, z]));
      this.pinned = null;
      this.zoom = opts.zoom;
    }

    /**
     * @brief Zones passing the current borough and cluster filters.
     * @return Array of zone rows.
     * @throws None.
     */
    visibleZones() {
      return this.zones.filter((z) =>
        (this.filter.borough === "all" || z.borough === this.filter.borough) &&
        (!this.filter.clusters || this.filter.clusters.has(z.cluster)));
    }

    /**
     * @brief Colour values for a layer: the field value, transformed and log10-scaled if the layer asks for it.
     * @param cfg Layer config from `LAYERS`.
     * @param zs Zone rows.
     * @return One value per zone (`null` where the field is missing).
     * @throws None.
     */
    _values(cfg, zs) {
      return zs.map((z) => {
        let v = z[cfg.field];
        if (v == null) return null;
        if (cfg.transform) v = cfg.transform(v);
        return cfg.log ? Math.log10(Math.max(v, 1)) : v;
      });
    }

    /**
     * @brief Stepped colour scale for the cluster layer: one flat band per cluster plus a first band for
     *        unclustered zones (cluster -1, drawn as value 0).
     * @param k Number of clusters.
     * @return Plotly colour scale with `k + 1` equal bands.
     * @throws None.
     */
    _clusterScale(k) {
      const n = k + 1, scale = [];
      const colors = [C.unclustered, ...Array.from({ length: k }, (_, i) => CLUSTER_COLORS[i % CLUSTER_COLORS.length])];
      colors.forEach((c, i) => { scale.push([i / n, c], [(i + 1) / n, c]); });
      return scale;
    }

    /**
     * @brief Build all traces for the current state: the hexagon layer, the optional route overlay
     *        (busiest routes binned by P90/P50) and an outline around the pinned zone.
     *
     * For continuous layers this also stores the colour range in `this._range` for the legend.
     *
     * @return Array of Plotly traces.
     * @throws None.
     */
    traces() {
      const cfg = LAYERS[this.layer];
      let zs = this.visibleZones();
      let vals = this._values(cfg, zs);
      const keep = vals.map((v) => v != null);
      zs = zs.filter((_, i) => keep[i]);
      vals = vals.filter((v) => v != null);
      const ids = zs.map((z) => z.h3);
      const custom = zs.map((z) => [z.taxi_zone, z.borough, z.cluster_name]);
      let trace;
      if (cfg.categorical) {
        const k = Object.keys(this.clusterNames).length;
        trace = global.MMI.hexTrace(this.geojson, ids, zs.map((z) => z.cluster + 1), {
          colorscale: this._clusterScale(k), zmin: 0, zmax: k + 1, customdata: custom, opacity: 0.8,
          hovertemplate: "<b>%{customdata[0]}</b><br>%{customdata[1]}<br>%{customdata[2]}<extra></extra>",
        });
      } else {
        let [lo, hi] = global.MMI.quantileRange(vals);
        if (cfg.diverging) { const m = Math.max(Math.abs(lo), Math.abs(hi)); lo = -m; hi = m; }
        this._range = [lo, hi];
        const shown = zs.map((z) => cfg.fmtv(z[cfg.field] != null && cfg.transform ? cfg.transform(z[cfg.field]) : z[cfg.field]));
        trace = global.MMI.hexTrace(this.geojson, ids, vals, {
          colorscale: cfg.scale, zmin: lo, zmax: hi, customdata: custom.map((c, i) => [...c, shown[i]]),
          hovertemplate: `<b>%{customdata[0]}</b><br>%{customdata[1]}<br>${cfg.label}: <b>%{customdata[3]}</b><extra></extra>`,
        });
      }
      const traces = [trace];
      if (this.showRoutes && this.routes) {
        const bins = [0, 1.45, 1.6, 1.8, 99];
        const colors = C.routeColors;
        traces.push(...global.MMI.routeTraces(this.routes.busiest, "uncertainty_ratio", bins, colors));
      }
      if (this.pinned && this.byId[this.pinned]) {
        traces.push(global.MMI.hexTrace(this.geojson, [this.pinned], [1], {
          colorscale: [[0, "rgba(0,0,0,0)"], [1, "rgba(0,0,0,0)"]], lineWidth: 2.5, lineColor: C.text,
          opacity: 1, hovertemplate: "<extra></extra>", name: "pinned",
        }));
      }
      return traces;
    }

    /**
     * @brief Draw or update the map, keeping the user's viewport, and refresh the legend.
     *
     * On the first call it binds Plotly events: relayout remembers the viewport, hover inspects a zone
     * (unless one is pinned), click pins/unpins a zone, re-renders and calls `onSelect`.
     *
     * @return None.
     * @throws None.
     */
    render() {
      const lay = global.MMI.mapLayout(this.zoom ? { map: { zoom: this.zoom } } : {});
      if (this._viewport) lay.map = { ...lay.map, ...this._viewport };
      Plotly.react(this.node, this.traces(), lay, { displayModeBar: false, responsive: true, scrollZoom: true });
      if (!this._bound) {
        this._bound = true;
        this.node.on("plotly_relayout", (e) => {
          if (e["map.center"]) this._viewport = { center: e["map.center"], zoom: e["map.zoom"] };
        });
        this.node.on("plotly_hover", (e) => { if (!this.pinned) this.inspect(e.points[0].location); });
        this.node.on("plotly_click", (e) => {
          const id = e.points[0].location;
          if (!id || !this.byId[id]) return;
          this.pinned = this.pinned === id ? null : id;
          this.inspect(id);
          this.render();
          if (this.onSelect) this.onSelect(this.byId[id]);
        });
      }
      this.renderLegend();
    }

    /**
     * @brief Switch the displayed layer and re-render.
     * @param key Layer id from `LAYERS`.
     * @return None.
     * @throws None.
     */
    setLayer(key) { this.layer = key; this.render(); }
    /**
     * @brief Show or hide the route overlay and re-render.
     * @param on Whether routes are shown.
     * @return None.
     * @throws None.
     */
    setRoutes(on) { this.showRoutes = on; this.render(); }
    /**
     * @brief Merge filter changes and re-render.
     * @param f Partial filter: `borough` (`all` or a borough name) and/or `clusters` (a `Set` of cluster ids, or `null` for all).
     * @return None.
     * @throws None.
     */
    setFilter(f) { this.filter = { ...this.filter, ...f }; this.render(); }

    /**
     * @brief Fill the legend element: title, description, then cluster swatches or a gradient bar with
     *        min/max labels, plus a note when routes are shown.
     * @return None.
     * @throws None.
     */
    renderLegend() {
      if (!this.legendNode) return;
      const cfg = LAYERS[this.layer];
      let html = `<div class="legend-title">${cfg.label}</div><div class="legend-sub">${cfg.desc}</div>`;
      if (cfg.categorical) {
        html += `<div class="legend-cats">` + Object.entries(this.clusterNames).map(([k, n]) =>
          `<div class="legend-cat"><i style="background:${CLUSTER_COLORS[k % CLUSTER_COLORS.length]}"></i>${escapeHtml(n)}</div>`).join("") +
          `<div class="legend-cat"><i style="background:${C.unclustered}"></i>Below clustering threshold</div></div>`;
      } else {
        const [lo, hi] = this._range || [0, 1];
        /*
         * @brief Format a colour-range endpoint, undoing the log10 scaling for log layers.
         * @param v Range endpoint in colour-value space.
         * @return Display string.
         * @throws None.
         */
        const show = (v) => cfg.log ? fmt.compact(Math.pow(10, v)) : cfg.fmtv(v);
        html += `<div class="legend-bar" style="background:${gradientCss(cfg.scale)}"></div>
                 <div class="legend-scale"><span>${show(lo)}</span><span>${cfg.unit}</span><span>${show(hi)}</span></div>`;
      }
      if (this.showRoutes && this.routes) {
        html += `<div style="margin-top:10px;border-top:1px solid var(--border);padding-top:8px" class="legend-sub">Routes: ${this.routes.busiest.length} busiest H3 r${this.routes.resolution} pairs, coloured by P90/P50 (blue → red)</div>`;
      }
      this.legendNode.innerHTML = html;
    }

    /**
     * @brief Show a zone's profile (activity, duration, pace, cluster and June model error) in the inspector panel.
     * @param id H3 index of the zone; unknown ids are ignored.
     * @return None.
     * @throws None.
     */
    inspect(id) {
      if (!this.inspectorNode) return;
      const z = this.byId[id];
      if (!z) return;
      const cl = z.cluster >= 0 ? `<span class="tag" style="color:${CLUSTER_COLORS[z.cluster % CLUSTER_COLORS.length]}">${escapeHtml(z.cluster_name)}</span>` : `<span class="tag">${escapeHtml(z.cluster_name)}</span>`;
      const err = z.test_rmsle != null
        ? `<span>June RMSLE</span><b>${fmt.num(z.test_rmsle, 3)}</b><span>Bias</span><b>${fmt.signedPct(z.test_bias_log)}</b><span>P90 / P50</span><b>${fmt.num(z.test_uncertainty_ratio, 2)}</b><span>P90 coverage</span><b>${fmt.pct(z.test_coverage_90)}</b>`
        : `<span>June error</span><b>&lt;100 trips</b>`;
      this.inspectorNode.innerHTML = `
        <div class="kicker">${this.pinned ? "Pinned zone" : "Zone inspector"} · H3 r${global.MMI_ZONE_RES || ""}</div>
        <h4>${escapeHtml(z.taxi_zone)}</h4>
        <div class="sub">${escapeHtml(z.borough)} · ${z.h3}</div>
        <div style="margin-bottom:10px">${cl}${z.atypical_zone ? ' <span class="tag" title="Low-density point in DBSCAN">Atypical</span>' : ""}</div>
        <div class="kv">
          <span>Pickups</span><b>${fmt.int(z.trips)}</b>
          <span>Drop-offs</span><b>${fmt.int(z.dropoffs)}</b>
          <span>Median duration</span><b>${fmt.min(z.median_duration_s)} min</b>
          <span>P90 duration</span><b>${fmt.min(z.p90_duration_s)} min</b>
          <span>Median distance</span><b>${fmt.num(z.median_distance_km, 2)} km</b>
          <span>Median pace</span><b>${fmt.num(z.median_speed_kmh, 1)} km/h</b>
          <span>Pace variability</span><b>${fmt.num(z.speed_variability, 3)}</b>
          <span>Peak share</span><b>${fmt.pct(z.peak_share)}</b>
          <span>Peak slowdown</span><b>${fmt.num(z.peak_slowdown, 2)}×</b>
          ${err}
        </div>
        <div class="hint" style="margin-top:10px">${this.pinned ? "Click the zone again to unpin." : "Click a zone to pin it."}</div>`;
    }
  }

  global.MobilityMap = MobilityMap;
  global.MOBILITY_LAYERS = LAYERS;
})(window);
