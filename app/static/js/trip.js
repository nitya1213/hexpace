/**
 * @file app/static/js/trip.js
 * @brief Trip Intelligence page: trip form with presets and a click-to-set pick map, and the prediction
 *        result (ETA and quantiles, zones, caveats, reliability profile, day profile, SHAP explanation
 *        and route map).
 *
 * Posts the form to `/api/predict`. Validation errors (HTTP 422) are shown next to the fields; other
 * failures are shown in `#form-error`. A prediction for the default form values is made on load.
 *
 * @author nitya
 */
(function () {
  "use strict";
  const { api, fmt, $, $$, el, plot, C, escapeHtml, segmented, mapLayout, hexTrace } = window.MMI;

  const PRESETS = [
    { label: "Penn Station → JFK", p: [40.7505, -73.9934], d: [40.6413, -73.7781] },
    { label: "Times Sq → Wall St", p: [40.7580, -73.9855], d: [40.7064, -74.0094] },
    { label: "Upper East Side → Grand Central", p: [40.7736, -73.9566], d: [40.7527, -73.9772] },
    { label: "Williamsburg → LaGuardia", p: [40.7081, -73.9571], d: [40.7769, -73.8740] },
    { label: "Union Sq → Harlem", p: [40.7359, -73.9911], d: [40.8075, -73.9465] },
  ];
  const FIELDS = ["pickup_lat", "pickup_lon", "dropoff_lat", "dropoff_lon", "pickup_datetime", "passenger_count", "vendor_id"];
  let actualSeconds = null;
  let pickMode = "pickup";

  /* ------------------------------------------------------------ form helpers */
  /**
   * @brief Write a coordinate pair into the pickup or drop-off inputs (5 decimals).
   * @param side `pickup` or `dropoff`.
   * @param lat Latitude.
   * @param lon Longitude.
   * @return None.
   * @throws None.
   */
  function setPoint(side, lat, lon) {
    $(`#${side}_lat`).value = Number(lat).toFixed(5);
    $(`#${side}_lon`).value = Number(lon).toFixed(5);
  }
  /**
   * @brief Read the current form values for every field in `FIELDS`.
   * @return Object mapping field name to its input value (strings), as sent to `/api/predict`.
   * @throws None.
   */
  function values() {
    return Object.fromEntries(FIELDS.map((f) => [f, $(`#${f}`).value]));
  }
  /**
   * @brief Clear all field error messages and invalid-input highlighting.
   * @return None.
   * @throws None.
   */
  function clearErrors() {
    $$(".field-error").forEach((n) => (n.textContent = ""));
    $$(".input").forEach((n) => n.classList.remove("invalid"));
  }
  /**
   * @brief Show validation messages next to their fields and mark the inputs invalid.
   * @param fields Object mapping field name to error message (the `fields` of a 422 response).
   * @return None.
   * @throws None.
   */
  function showErrors(fields) {
    Object.entries(fields).forEach(([k, msg]) => {
      const box = document.querySelector(`.field-error[data-for="${k}"]`);
      if (box) box.textContent = msg;
      const input = $(`#${k}`);
      if (input) input.classList.add("invalid");
    });
  }

  PRESETS.forEach((p) => {
    const b = el("button", { class: "btn sm", type: "button" }, p.label);
    b.addEventListener("click", () => { setPoint("pickup", ...p.p); setPoint("dropoff", ...p.d); actualSeconds = null; drawPickMap(); });
    $("#presets").appendChild(b);
  });
  $("#swap-btn").addEventListener("click", () => {
    const v = values();
    setPoint("pickup", v.dropoff_lat, v.dropoff_lon);
    setPoint("dropoff", v.pickup_lat, v.pickup_lon);
    actualSeconds = null;
    drawPickMap();
  });
  $("#sample-btn").addEventListener("click", async () => {
    const list = await api("/api/examples");
    const pick = list.examples[Math.floor(Math.random() * list.examples.length)];
    const ex = await fetch(`/api/examples/${pick.id}`).then((r) => r.json());
    setPoint("pickup", ex.pickup_lat, ex.pickup_lon);
    setPoint("dropoff", ex.dropoff_lat, ex.dropoff_lon);
    $("#pickup_datetime").value = ex.pickup_datetime.replace(" ", "T");
    $("#passenger_count").value = ex.passenger_count;
    $("#vendor_id").value = ex.vendor_id;
    actualSeconds = ex.actual_s;
    drawPickMap();
    submit();
  });
  ["pickup_lat", "pickup_lon", "dropoff_lat", "dropoff_lon"].forEach((f) => $(`#${f}`).addEventListener("input", () => { actualSeconds = null; }));

  /* ------------------------------------------------------------ pick map */
  let zones = null, geojson = null;
  /**
   * @fn drawPickMap()
   * @brief Draw the pick map: all profiled hexagons (clickable), the straight pickup to drop-off line and
   *        both markers. Zones are loaded on first use; the user's viewport is kept between redraws.
   *
   * On the first draw it binds relayout (remember viewport) and click (set the point selected by the
   * pick-mode control to the clicked zone's centre, then redraw).
   *
   * @return Promise that resolves once the map is drawn.
   * @throws Error The promise rejects if the zone or GeoJSON request fails.
   */
  async function drawPickMap() {
    if (!zones) [zones, geojson] = await Promise.all([api("/api/zones"), api("/api/zones/geojson")]);
    const v = values();
    const ids = zones.zones.map((z) => z.h3);
    const traces = [
      hexTrace(geojson, ids, ids.map(() => 1), {
        colorscale: [[0, "rgba(45,212,191,0.10)"], [1, "rgba(45,212,191,0.10)"]], opacity: 0.6, lineColor: "rgba(45,212,191,0.25)", lineWidth: 0.5,
        customdata: zones.zones.map((z) => [z.taxi_zone, z.borough]), hovertemplate: "<b>%{customdata[0]}</b><br>%{customdata[1]}<extra>click to set</extra>",
      }),
      { type: "scattermap", mode: "lines", lat: [+v.pickup_lat, +v.dropoff_lat], lon: [+v.pickup_lon, +v.dropoff_lon], line: { color: C.tripLine, width: 1.5 }, hoverinfo: "skip" },
      { type: "scattermap", mode: "markers", lat: [+v.pickup_lat], lon: [+v.pickup_lon], marker: { size: 13, color: C.accent }, hovertext: ["Pickup"], hoverinfo: "text" },
      { type: "scattermap", mode: "markers", lat: [+v.dropoff_lat], lon: [+v.dropoff_lon], marker: { size: 13, color: C.amber }, hovertext: ["Drop-off"], hoverinfo: "text" },
    ];
    const node = $("#pick-map");
    const lay = mapLayout({ map: { zoom: 9.6, center: { lat: 40.72, lon: -73.92 } } });
    if (node._view) lay.map = { ...lay.map, ...node._view };
    await Plotly.react(node, traces, lay, { displayModeBar: false, responsive: true, scrollZoom: true });
    if (!node._bound) {
      node._bound = true;
      node.on("plotly_relayout", (e) => { if (e["map.center"]) node._view = { center: e["map.center"], zoom: e["map.zoom"] }; });
      node.on("plotly_click", (e) => {
        const z = zones.zones.find((x) => x.h3 === e.points[0].location);
        if (!z) return;
        setPoint(pickMode, z.center_lat, z.center_lon);
        actualSeconds = null;
        drawPickMap();
      });
    }
  }
  segmented($("#pick-mode"), (v) => (pickMode = v));
  drawPickMap();

  /* ------------------------------------------------------------ predict */
  $("#trip-form").addEventListener("submit", (e) => { e.preventDefault(); submit(); });

  /**
   * @fn submit()
   * @brief Send the form to `/api/predict` and render the result; disables the button while scoring.
   * @return Promise that resolves when the request has finished.
   * @throws None. Validation errors are shown per field and other errors in `#form-error`.
   */
  async function submit() {
    clearErrors();
    const btn = $("#predict-btn");
    btn.disabled = true; btn.textContent = "Scoring…";
    try {
      const r = await fetch("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(values()) });
      const body = await r.json();
      if (r.status === 422) { showErrors(body.fields); return; }
      if (!r.ok) throw new Error(body.message || `Prediction failed (${r.status})`);
      render(body);
    } catch (err) {
      $("#form-error").textContent = err.message;
    } finally {
      btn.disabled = false; btn.textContent = "Predict travel time";
    }
  }

  /* ------------------------------------------------------------ render */
  /**
   * @brief Render a prediction response: ETA cells, pickup/drop-off zone cards, caveats, the
   *        reliability and day profiles, the SHAP waterfall and table, and the route map.
   * @param res Response body of `/api/predict`.
   * @return None.
   * @throws None.
   */
  function render(res) {
    $("#result-empty").style.display = "none";
    $("#result").style.display = "";
    const q = res.quantiles_s;
    const buffer = q["0.9"] - q["0.5"];
    $("#eta-hero").innerHTML = `
      <div class="eta-cell primary"><div class="kicker">Expected duration</div>
        <div class="eta-value">${fmt.min(res.prediction_s)}<small>min</small></div>
        <div class="eta-note">${fmt.int(res.prediction_s)} s · ${escapeHtml(res.model.name)} point estimate</div></div>
      <div class="eta-cell"><div class="kicker">Likely range · P10–P90</div>
        <div class="eta-value" style="font-size:30px">${fmt.min(q["0.1"])}–${fmt.min(q["0.9"])}<small>min</small></div>
        <div class="eta-note">Median P50 ${fmt.min(q["0.5"])} min · ${fmt.num(res.distance_km, 2)} km straight-line</div></div>
      <div class="eta-cell cons"><div class="kicker">Conservative plan · P90</div>
        <div class="eta-value">${fmt.min(q["0.9"])}<small>min</small></div>
        <div class="eta-note">+${fmt.min(buffer)} min buffer over the median · P80 ${fmt.min(q["0.8"])} min</div></div>`;

    /*
     * @brief HTML card for a pickup or drop-off zone (name, borough and cluster, or an unprofiled note).
     * @param z Zone info from the response.
     * @param label Card label, e.g. `Pickup`.
     * @param pin CSS modifier class for the pin dot (`pick` or `drop`).
     * @return HTML string.
     * @throws None.
     */
    const zc = (z, label, pin) => `<div class="zone-card"><div class="kicker"><span class="pin ${pin}"></span> ${label}</div>
      <h4>${escapeHtml(z.profiled ? z.taxi_zone : "Unprofiled zone")}</h4>
      <div class="sub">${z.profiled ? `${escapeHtml(z.borough)} · ${escapeHtml(z.cluster_name)}` : `H3 ${z.h3} · fewer than 100 trips`}</div></div>`;
    $("#zone-pair").innerHTML = zc(res.pickup_zone, "Pickup", "pick") + `<div class="arrow">→</div>` + zc(res.dropoff_zone, "Drop-off", "drop");
    const hc = res.history_context;
    const cav = [...res.caveats, `History features use a frozen 28-day snapshot as of ${hc.snapshot_as_of}: ${fmt.int(hc.route_trips_28d)} route trips, ${fmt.int(hc.pickup_zone_trips_28d)} pickup-zone trips.`];
    $("#caveats").innerHTML = cav.map((c) => `<div class="caveat">${escapeHtml(c)}</div>`).join("");

    drawReliability(res);
    drawDayProfile(res);
    const ex = res.explanation;
    window.Explain.waterfall("waterfall", ex.contributions, ex.base_value_log, 0, 12);
    window.Explain.table($("#contrib-table"), ex.contributions);
    drawRouteMap(res);
  }

  /**
   * @brief Draw the reliability profile: the model's P10-P90 band with P50/P80 marks and point estimate,
   *        the route's historical spread when available, and the actual duration if known.
   * @param res Response body of `/api/predict`.
   * @return None.
   * @throws None.
   */
  function drawReliability(res) {
    const q = res.quantiles_s, h = res.route_history;
    /*
     * @brief Convert seconds to minutes.
     * @param s Seconds.
     * @return Minutes.
     * @throws None.
     */
    const m = (s) => s / 60;
    const rows = ["Model forecast"];
    const traces = [
      { x: [m(q["0.1"]), m(q["0.9"])], y: ["Model forecast", "Model forecast"], mode: "lines", line: { color: "rgba(45,212,191,0.28)", width: 22 }, hoverinfo: "skip", type: "scatter" },
      { x: [m(q["0.5"]), m(q["0.8"])], y: ["Model forecast", "Model forecast"], mode: "lines", line: { color: "rgba(251,191,36,0.35)", width: 22 }, hoverinfo: "skip", type: "scatter" },
      { x: [m(q["0.1"]), m(q["0.5"]), m(q["0.8"]), m(q["0.9"])], y: Array(4).fill("Model forecast"), mode: "markers+text", type: "scatter",
        text: ["P10", "P50", "P80", "P90"], textposition: "top center", textfont: { family: "JetBrains Mono", size: 10, color: C.text2 },
        marker: { size: [8, 13, 9, 13], color: [C.sky, C.accent, C.amber, C.amber], symbol: ["line-ns-open", "diamond", "line-ns-open", "diamond"], line: { width: 2, color: [C.sky, C.accent, C.amber, C.amber] } },
        hovertemplate: "%{text}: %{x:.1f} min<extra></extra>" },
      { x: [m(res.prediction_s)], y: ["Model forecast"], mode: "markers", type: "scatter", marker: { size: 16, symbol: "line-ns", line: { width: 3, color: C.text } }, hovertemplate: "Point estimate: %{x:.1f} min<extra></extra>" },
    ];
    if (h) {
      rows.push(`Historical route (n=${fmt.int(h.n)})`);
      const y = rows[1];
      traces.push(
        { x: [m(h.p10), m(h.p90)], y: [y, y], mode: "lines", type: "scatter", line: { color: "rgba(122,135,163,0.6)", width: 3 }, hoverinfo: "skip" },
        { x: [m(h.p25), m(h.p75)], y: [y, y], mode: "lines", type: "scatter", line: { color: "rgba(122,135,163,0.45)", width: 18 }, hoverinfo: "skip" },
        { x: [m(h.p10), m(h.p50), m(h.p90)], y: [y, y, y], mode: "markers", type: "scatter", text: ["p10", "median", "p90"],
          marker: { size: [8, 12, 8], color: C.text2, symbol: ["line-ns-open", "diamond", "line-ns-open"], line: { width: 2, color: C.text2 } },
          hovertemplate: "Observed %{text}: %{x:.1f} min<extra></extra>" });
    }
    const shapes = [];
    if (actualSeconds) {
      shapes.push({ type: "line", x0: m(actualSeconds), x1: m(actualSeconds), yref: "paper", y0: 0, y1: 1, line: { color: C.rose, width: 2, dash: "dot" } });
    }
    plot("reliability-profile", traces, {
      showlegend: false, margin: { l: 150, r: 20, t: 18, b: 40 }, shapes,
      annotations: actualSeconds ? [{ x: m(actualSeconds), yref: "paper", y: 1.08, text: `Actual ${fmt.min(actualSeconds)} min`, showarrow: false, font: { color: C.rose, size: 11, family: "JetBrains Mono" } }] : [],
      xaxis: { title: { text: "minutes" }, rangemode: "tozero" },
      yaxis: { categoryorder: "array", categoryarray: rows.slice().reverse(), gridcolor: "rgba(0,0,0,0)", tickfont: { family: "Inter", size: 11.5, color: C.text2 } },
    });
  }

  /**
   * @brief Draw predicted P10-P90 band, P50, P90 and point estimate for the same trip at every pickup
   *        hour, with the selected hour marked.
   * @param res Response body of `/api/predict` (uses `day_profile` and `input.pickup_datetime`).
   * @return None.
   * @throws None.
   */
  function drawDayProfile(res) {
    /*
     * @brief `m(a)`: convert an array of seconds to minutes.
     * @param a Array of seconds.
     * @return Array of minutes.
     * @throws None.
     */
    const d = res.day_profile, m = (a) => a.map((s) => s / 60);
    const hour = parseInt(res.input.pickup_datetime.slice(11, 13), 10);
    plot("day-profile", [
      { x: d.hours, y: m(d.q90_s), mode: "lines", line: { width: 0 }, hoverinfo: "skip", showlegend: false, type: "scatter" },
      { x: d.hours, y: m(d.q10_s), mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: "rgba(45,212,191,0.12)", name: "P10–P90", type: "scatter", hoverinfo: "skip" },
      { x: d.hours, y: m(d.q50_s), mode: "lines", line: { color: C.accent, width: 2.4, shape: "spline" }, name: "P50", type: "scatter", hovertemplate: "%{x}:00 · P50 %{y:.1f} min<extra></extra>" },
      { x: d.hours, y: m(d.q90_s), mode: "lines", line: { color: C.amber, width: 1.6, dash: "dash", shape: "spline" }, name: "P90 (conservative)", type: "scatter", hovertemplate: "%{x}:00 · P90 %{y:.1f} min<extra></extra>" },
      { x: d.hours, y: m(d.point_s), mode: "lines", line: { color: C.text2, width: 1.2, dash: "dot", shape: "spline" }, name: "Point estimate", type: "scatter", hovertemplate: "%{x}:00 · point %{y:.1f} min<extra></extra>" },
    ], {
      margin: { l: 48, r: 16, t: 30, b: 40 }, hovermode: "x unified",
      shapes: [{ type: "line", x0: hour, x1: hour, yref: "paper", y0: 0, y1: 1, line: { color: C.border, width: 1.5 } }],
      annotations: [{ x: hour, yref: "paper", y: 1.02, text: "selected", showarrow: false, font: { size: 10, color: C.muted, family: "JetBrains Mono" } }],
      xaxis: { title: { text: "pickup hour" }, dtick: 2 }, yaxis: { title: { text: "minutes" }, rangemode: "tozero" },
    });
  }

  /**
   * @brief Draw the pickup and drop-off points and the straight line between them, zoomed to the trip distance.
   * @param res Response body of `/api/predict`.
   * @return None.
   * @throws None.
   */
  function drawRouteMap(res) {
    const i = res.input;
    const midLat = (i.pickup_lat + i.dropoff_lat) / 2, midLon = (i.pickup_lon + i.dropoff_lon) / 2;
    const zoom = Math.max(9.2, Math.min(14, 13.2 - Math.log2(Math.max(res.distance_km, 0.3))));
    Plotly.react($("#route-map"), [
      { type: "scattermap", mode: "lines", lat: [i.pickup_lat, i.dropoff_lat], lon: [i.pickup_lon, i.dropoff_lon], line: { color: "rgba(45,212,191,0.8)", width: 3 }, hoverinfo: "skip" },
      { type: "scattermap", mode: "markers+text", lat: [i.pickup_lat, i.dropoff_lat], lon: [i.pickup_lon, i.dropoff_lon],
        marker: { size: 14, color: [C.accent, C.amber] }, text: ["Pickup", "Drop-off"], textposition: "top right",
        textfont: { color: C.text, size: 12 }, hoverinfo: "text" },
    ], mapLayout({ map: { center: { lat: midLat, lon: midLon }, zoom } }), { displayModeBar: false, responsive: true, scrollZoom: true });
  }

  submit();
})();
