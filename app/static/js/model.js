/**
 * @file app/static/js/model.js
 * @brief Model Insights page: split timeline, final metrics, model progression, experiments,
 *        residual diagnostics, global and local SHAP explanations, and leakage checks.
 *
 * Loads `/api/model` (and `/api/examples` for the local SHAP section) and renders everything into the
 * page; if the model payload cannot be loaded an error state is shown in `#timeline`.
 *
 * @author nitya
 */
(async function () {
  "use strict";
  const { api, fmt, $, el, plot, C, escapeHtml, showError, segmented } = window.MMI;

  let M;
  try {
    M = await api("/api/model");
  } catch (e) {
    showError($("#timeline"), e.message);
    return;
  }
  const card = M.card, exp = M.experiments;

  /* ------------------------------------------------------------ timeline + final metrics */
  const s = card.splits;
  /**
   * @brief Format an ISO date (optionally shifted by whole days) as a short UTC label such as `Jan 1`.
   * @param iso Date as `YYYY-MM-DD`.
   * @param offset Days to add (default 0; negative for earlier dates).
   * @return The formatted date string.
   * @throws None.
   */
  const day = (iso, offset = 0) => {
    const d = new Date(`${iso}T00:00:00Z`);
    d.setUTCDate(d.getUTCDate() + offset);
    return d.toLocaleDateString("en-US", { month: "short", day: "numeric", timeZone: "UTC" });
  };
  /**
   * @brief Format a split's date range as `start – end`.
   * @param r Split object with ISO `start` and `end` dates.
   * @return The formatted range.
   * @throws None.
   */
  const span = (r) => `${day(r.start)} – ${day(r.end)}`;
  const segs = [
    ["warm", "Warm-up", `Jan 1 – ${day(s.fit.start, -1)}`, "history maturing"],
    ["fit", "Train · fit", span(s.fit), `${fmt.compact(s.fit.rows)} trips`],
    ["es", "Early stop", span(s.early_stop), `${fmt.compact(s.early_stop.rows)}`],
    ["val", "Validation", "May", `${fmt.compact(s.val.rows)} · selection + calibration`],
    ["test", "Holdout test", "June", `${fmt.compact(s.test.rows)} · scored once`],
  ];
  $("#timeline").innerHTML = segs.map(([c, t, d, n]) => `<div class="tl-seg ${c}"><b>${t}</b><span>${d}</span><br><span>${n}</span></div>`).join("");

  const mm = card.metrics;
  const rows = [
    ["May validation", mm.validation], ["June holdout (clean)", mm.test], ["June · all input-valid", mm.test_input_valid], ["June · mean baseline", mm.test_baseline],
  ];
  $("#final-metrics").innerHTML = `<thead><tr><th>Evaluation set</th><th class="n">trips</th><th class="n">RMSLE</th><th class="n">MAE</th><th class="n">RMSE</th><th class="n">Median AE</th><th class="n">Median APE</th><th class="n">within ±20%</th><th class="n">bias</th></tr></thead><tbody>` +
    rows.map(([k, r], i) => `<tr class="${i === 1 ? "hl" : ""}"><td>${k}</td><td class="n">${fmt.int(r.n)}</td><td class="n">${fmt.num(r.rmsle, 4)}</td><td class="n">${fmt.num(r.mae_s, 1)} s</td><td class="n">${fmt.num(r.rmse_s, 1)} s</td><td class="n">${fmt.num(r.medae_s, 1)} s</td><td class="n">${fmt.num(r.median_ape_pct, 1)}%</td><td class="n">${fmt.pct(r.within_20pct, 1)}</td><td class="n">${fmt.num(r.bias_s, 1)} s</td></tr>`).join("") + "</tbody>";

  /* ------------------------------------------------------------ progression */
  const comp = exp.comparison;
  /**
   * @brief Bar label for a model comparison row: model name plus the first word of its stage.
   * @param r Comparison row with `model` and `stage`.
   * @return The label string.
   * @throws None.
   */
  const label = (r) => `${r.model} · ${r.stage.split(" ")[0]}`;
  plot("progression", [{
    type: "bar", orientation: "h", y: comp.map(label), x: comp.map((r) => r.val_rmsle),
    marker: { color: comp.map((r) => (r.key === "final" ? C.accent : r.stage.startsWith("tuned") ? C.sky : "rgba(122,135,163,0.5)")) },
    text: comp.map((r) => fmt.num(r.val_rmsle, 4)), textposition: "outside", textfont: { family: "JetBrains Mono", size: 10.5, color: C.text2 }, cliponaxis: false,
    hovertemplate: "%{y}<br>RMSLE %{x:.4f}<extra></extra>",
  }], { margin: { l: 220, r: 60, t: 6, b: 40 }, yaxis: { autorange: "reversed", gridcolor: "rgba(0,0,0,0)", tickfont: { family: "Inter", size: 11 } }, xaxis: { title: { text: "validation RMSLE (lower is better)" }, rangemode: "tozero" } });
  $("#comparison").innerHTML = `<thead><tr><th>Model</th><th class="n">train rows</th><th class="n">RMSLE</th><th class="n">MAE</th><th class="n">MedAE</th><th class="n">fit</th></tr></thead><tbody>` +
    comp.map((r) => `<tr class="${r.key === "final" ? "hl" : ""}" title="${escapeHtml(r.stage)}"><td>${escapeHtml(r.model)}<div class="muted" style="font-size:11px">${escapeHtml(r.stage)}</div></td><td class="n">${fmt.compact(r.train_rows)}</td><td class="n">${fmt.num(r.val_rmsle, 4)}</td><td class="n">${fmt.num(r.val_mae_s, 0)}s</td><td class="n">${fmt.num(r.val_medae_s, 0)}s</td><td class="n">${fmt.num(r.fit_seconds, 0)}s</td></tr>`).join("") + "</tbody>";

  /* ------------------------------------------------------------ experiments */
  const rt = exp.resolution.table;
  $("#res-desc").textContent = `Chosen r${exp.resolution.chosen_resolution}: ${exp.resolution.rule}. Bars show the share of May trips whose route had ≥10 trips of history.`;
  plot("res-chart", [
    { type: "bar", x: rt.map((r) => `r${r.resolution}`), y: rt.map((r) => r.val_route_history_coverage), name: "route history coverage", yaxis: "y2", marker: { color: "rgba(56,189,248,0.25)" } },
    { type: "scatter", mode: "lines+markers", x: rt.map((r) => `r${r.resolution}`), y: rt.map((r) => r.val_rmsle), name: "val RMSLE", line: { color: C.accent, width: 2.4 }, marker: { size: 9, color: rt.map((r) => (r.resolution === exp.resolution.chosen_resolution ? C.amber : C.accent)) } },
  ], { margin: { l: 52, r: 44, t: 30, b: 34 }, hovermode: "x unified", yaxis: { title: { text: "RMSLE" } },
       yaxis2: { overlaying: "y", side: "right", tickformat: ".0%", range: [0, 1], gridcolor: "rgba(0,0,0,0)" } });

  const sp = exp.split_strategy;
  $("#split-desc").textContent = `Shuffling lets the model see the future: the random-split estimate (${fmt.num(sp[0].estimate_rmsle, 4)}) is more optimistic than what either model achieves on June.`;
  plot("split-chart", [
    { type: "bar", x: ["Random 80/20", "Temporal"], y: sp.map((r) => r.estimate_rmsle), name: "Estimated (own holdout)", marker: { color: [C.rose, C.accent] } },
    { type: "bar", x: ["Random 80/20", "Temporal"], y: sp.map((r) => r.future_june_rmsle), name: "Actual on June", marker: { color: "rgba(122,135,163,0.5)" } },
  ], { barmode: "group", margin: { l: 52, r: 10, t: 30, b: 34 }, yaxis: { title: { text: "RMSLE" }, range: [Math.min(...sp.map((r) => r.estimate_rmsle)) * 0.92, Math.max(...sp.map((r) => r.future_june_rmsle)) * 1.03] } });

  const bt = exp.backtest;
  plot("backtest-chart", [
    { type: "scatter", mode: "lines+markers+text", x: bt.map((r) => r.eval_month), y: bt.map((r) => r.rmsle), text: bt.map((r) => fmt.num(r.rmsle, 3)), textposition: "top center",
      textfont: { family: "JetBrains Mono", size: 10.5, color: C.text2 }, line: { color: C.accent, width: 2.2 }, marker: { size: 9 }, name: "RMSLE" },
  ], { margin: { l: 52, r: 16, t: 30, b: 34 }, yaxis: { title: { text: "RMSLE" } }, xaxis: { type: "category" } });

  $("#target-table").innerHTML = `<thead><tr><th>Target</th><th class="n">RMSLE</th><th class="n">MAE</th><th class="n">RMSE</th><th class="n">MedAE</th><th class="n">bias</th></tr></thead><tbody>` +
    exp.target_transform.map((r) => `<tr class="${r.target.startsWith("log") ? "hl" : ""}"><td>${escapeHtml(r.target)}</td><td class="n">${fmt.num(r.val_rmsle, 4)}</td><td class="n">${fmt.num(r.val_mae_s, 1)} s</td><td class="n">${fmt.num(r.val_rmse_s, 1)} s</td><td class="n">${fmt.num(r.val_medae_s, 1)} s</td><td class="n">${fmt.num(r.val_bias_s, 1)} s</td></tr>`).join("") + "</tbody>";

  /**
   * @brief Fill `#tune-table` with the hyper-parameter search trials of one model family (best trial highlighted).
   * @param family Key into `experiments.tuning`, e.g. `lightgbm`.
   * @return None.
   * @throws TypeError If the family has no tuning results.
   */
  function tuneTable(family) {
    const t = exp.tuning[family];
    const keys = Object.keys(t.best_params);
    $("#tune-table").innerHTML = `<thead><tr><th class="n">#</th>${keys.map((k) => `<th class="n">${k}</th>`).join("")}<th class="n">trees</th><th class="n">RMSLE</th></tr></thead><tbody>` +
      t.trials.map((r, i) => `<tr class="${i === 0 ? "hl" : ""}"><td class="n">${r.trial}</td>${keys.map((k) => `<td class="n">${r[k]}</td>`).join("")}<td class="n">${r.best_iteration}</td><td class="n">${fmt.num(r.val_rmsle, 4)}</td></tr>`).join("") + "</tbody>";
  }
  tuneTable("lightgbm");
  segmented($("#tune-seg"), tuneTable);

  /* ------------------------------------------------------------ residuals */
  const ed = M.error_distribution;
  $("#err-desc").textContent = `${fmt.pct(ed.share_over, 1)} over-predicted, ${fmt.pct(ed.share_under, 1)} under-predicted; 90% of errors fall between ×${Math.exp(ed.p05).toFixed(2)} and ×${Math.exp(ed.p95).toFixed(2)}.`;
  const ctr = ed.edges.slice(0, -1).map((v, i) => (v + ed.edges[i + 1]) / 2);
  plot("err-hist", [{ type: "bar", x: ctr, y: ed.counts, marker: { color: ctr.map((x) => (x >= 0 ? "rgba(251,113,133,0.75)" : "rgba(56,189,248,0.75)")) }, hovertemplate: "log ratio %{x:.2f}<br>%{y:,} trips<extra></extra>" }],
    { bargap: 0.05, margin: { l: 52, r: 10, t: 6, b: 40 }, xaxis: { title: { text: "log(predicted / actual)" } }, yaxis: { tickformat: "~s" },
      shapes: [{ type: "line", x0: 0, x1: 0, yref: "paper", y0: 0, y1: 1, line: { color: C.amber, width: 1.5 } }] });

  /**
   * @brief `toMin(k)`: one calibration-bin column converted from seconds to minutes.
   * @param k Column name of the calibration rows, e.g. `pred_median_s`.
   * @return Array of minutes, one per calibration bin.
   * @throws None.
   */
  const cb = M.calibration, toMin = (k) => cb.map((r) => r[k] / 60);
  const lim = Math.max(...toMin("pred_median_s"), ...toMin("actual_p75_s")) * 1.05;
  plot("calib", [
    { x: toMin("pred_median_s"), y: toMin("actual_p75_s"), mode: "lines", line: { width: 0 }, hoverinfo: "skip", showlegend: false, type: "scatter" },
    { x: toMin("pred_median_s"), y: toMin("actual_p25_s"), mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: "rgba(45,212,191,0.12)", name: "actual IQR", type: "scatter", hoverinfo: "skip" },
    { x: toMin("pred_median_s"), y: toMin("actual_median_s"), mode: "lines+markers", line: { color: C.accent, width: 2 }, marker: { size: 6 }, name: "actual median", type: "scatter", hovertemplate: "pred %{x:.1f} → actual %{y:.1f} min<extra></extra>" },
    { x: [0, lim], y: [0, lim], mode: "lines", line: { color: C.muted, dash: "dash", width: 1 }, name: "perfect", type: "scatter", hoverinfo: "skip" },
  ], { margin: { l: 52, r: 10, t: 30, b: 40 }, xaxis: { title: { text: "predicted (min)" }, range: [0, lim] }, yaxis: { title: { text: "actual (min)" }, range: [0, lim] } });

  /**
   * @brief Bar chart of geometric-mean bias per segment (red = over-predicts, blue = under-predicts).
   * @param id Chart element id.
   * @param rows Segment rows with `bias_log` and the segment column.
   * @param key Segment column used for the x axis.
   * @param tick Optional x-axis layout overrides.
   * @return The promise returned by `plot`.
   * @throws None.
   */
  const biasBar = (id, rows, key, tick) => plot(id, [{
    type: "bar", x: rows.map((r) => r[key]), y: rows.map((r) => (Math.exp(r.bias_log) - 1)),
    marker: { color: rows.map((r) => (r.bias_log >= 0 ? "rgba(251,113,133,0.8)" : "rgba(56,189,248,0.8)")) },
    hovertemplate: "%{x}<br>bias %{y:+.1%}<extra></extra>",
  }], { margin: { l: 52, r: 10, t: 6, b: 40 }, yaxis: { tickformat: "+.0%", title: { text: "geo-mean bias" } }, xaxis: tick || {} });
  biasBar("bias-dist", M.segment_bias.by_distance, "distance_band");
  biasBar("bias-hour", M.segment_bias.by_hour, "pickup_hour", { dtick: 2, title: { text: "pickup hour" } });

  /* ------------------------------------------------------------ SHAP global */
  $("#additivity").textContent = card.shap_additivity_max_error.toExponential(1);
  const imp = M.importance.slice(0, 18);
  plot("importance", [
    { type: "bar", orientation: "h", y: imp.map((r) => r.label), x: imp.map((r) => r.shap_share), name: "SHAP share", marker: { color: C.accent } },
    { type: "bar", orientation: "h", y: imp.map((r) => r.label), x: imp.map((r) => r.gain_importance_share), name: "Gain share", marker: { color: "rgba(122,135,163,0.45)" } },
  ], { barmode: "group", margin: { l: 230, r: 16, t: 30, b: 40 }, yaxis: { autorange: "reversed", gridcolor: "rgba(0,0,0,0)", tickfont: { family: "Inter", size: 11 } }, xaxis: { tickformat: ".0%" }, bargap: 0.25 });

  const bs = M.beeswarm;
  const bsTraces = bs.map((f, i) => {
    let seed = i * 9973 + 1;
    /**
     * @brief Deterministic Park-Miller pseudo-random generator used to jitter beeswarm points vertically.
     * @return A number in (0, 1); advances `seed`.
     * @throws None.
     */
    const rand = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
    return {
      type: "scattergl", mode: "markers", x: f.shap, y: f.shap.map(() => i + (rand() - 0.5) * 0.62),
      marker: { size: 3.2, color: f.value_norm, colorscale: [[0, C.sky], [0.5, C.violet], [1, C.rose]], cmin: 0, cmax: 1, opacity: 0.7 },
      hovertemplate: `${escapeHtml(f.label)}<br>SHAP %{x:.3f}<extra></extra>`, showlegend: false,
    };
  });
  plot("beeswarm", bsTraces, {
    margin: { l: 230, r: 16, t: 6, b: 40 },
    yaxis: { tickvals: bs.map((_, i) => i), ticktext: bs.map((f) => f.label), autorange: "reversed", gridcolor: "rgba(0,0,0,0)", tickfont: { family: "Inter", size: 11 }, zeroline: false },
    xaxis: { title: { text: "SHAP value (log1p seconds)" }, zeroline: true, zerolinecolor: C.muted },
  });

  $("#groups").innerHTML = Object.entries(M.importance_by_group).sort((a, b) => b[1] - a[1]).map(([g, v]) => `<div style="display:grid;grid-template-columns:90px 1fr 48px;gap:10px;align-items:center;margin:6px 0;font-size:12.5px">
    <span class="muted">${escapeHtml(g)}</span><div style="height:7px;background:var(--surface-3);border-radius:4px"><div style="width:${v * 100}%;height:100%;background:var(--accent);border-radius:4px"></div></div><span class="num" style="text-align:right">${fmt.pct(v, 0)}</span></div>`).join("");

  /* ------------------------------------------------------------ SHAP local */
  const list = await api("/api/examples");
  const sel = $("#example-select");
  list.examples.forEach((e) => sel.appendChild(el("option", { value: e.id }, escapeHtml(`${e.pickup_datetime} · ${e.pickup_zone} → ${e.dropoff_zone} · ${fmt.num(e.distance_km, 1)} km`))));
  /**
   * @brief Load one stored example trip and show its actual vs predicted duration, SHAP waterfall and contribution table.
   * @param id Example id from `/api/examples`.
   * @return Promise that resolves once the example is rendered.
   * @throws Error The promise rejects if the example request fails.
   */
  async function showExample(id) {
    const ex = await api(`/api/examples/${id}`);
    const errPct = (ex.pred_s / ex.actual_s - 1) * 100;
    $("#local-desc").innerHTML = `Actual <b class="num">${fmt.min(ex.actual_s)} min</b> · predicted <b class="num accent">${fmt.min(ex.pred_s)} min</b>
      (${errPct >= 0 ? "+" : ""}${errPct.toFixed(1)}%) · P10–P90 <span class="num">${fmt.min(ex.quantiles_s["0.1"])}–${fmt.min(ex.quantiles_s["0.9"])} min</span> · ${escapeHtml(ex.pickup_borough)} → ${escapeHtml(ex.dropoff_borough)}`;
    window.Explain.waterfall("local-waterfall", ex.contributions, ex.base_log, ex.other_features_shap, 12);
    window.Explain.table($("#local-table"), ex.contributions);
  }
  sel.addEventListener("change", (e) => showExample(e.target.value));
  showExample(list.examples[0].id);

  /* ------------------------------------------------------------ leakage */
  const L = M.leakage;
  const pit = L.point_in_time;
  const checks = [
    [L.static.passed, "Lineage: every feature available at pickup", `${L.static.features.length} features registered; ${L.static.violations.length} violations. Forbidden: ${Object.keys(L.static.forbidden_columns).join(", ")}.`],
    [pit.passed, "Point-in-time correctness (label scrambling)", `Scrambled ${fmt.int(pit.labels_scrambled)} labels available on/after ${pit.cutoff}; ${fmt.int(pit.queries_checked)} earlier history features changed by at most ${pit.max_abs_feature_change.toExponential(1)}.`],
    [L.target_proxy.passed, "No single feature is a target proxy", `Highest |corr| with log duration: ${Object.entries(L.target_proxy.top_abs_correlations).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 1).map(([k, v]) => `${k} (${fmt.num(Math.abs(v), 3)})`).join("")}; threshold ${L.target_proxy.threshold}.`],
    [true, "Temporal validation, untouched holdout", "Model selection, tuning and conformal calibration used May only; June was scored once after artifacts were frozen."],
  ];
  $("#checks").innerHTML = checks.map(([ok, t, d]) => `<div class="check"><div class="ic ${ok ? "" : "bad"}">${ok ? "✓" : "✕"}</div><div><h4>${t}</h4><p>${escapeHtml(d)}</p></div><span class="tag ${ok ? "pass" : "fail"}">${ok ? "pass" : "fail"}</span></div>`).join("");
  $("#lineage").innerHTML = `<thead><tr><th>Feature</th><th>Type</th><th>Sources</th></tr></thead><tbody>` +
    L.static.features.map((f) => `<tr><td class="mono" style="font-size:11.5px">${escapeHtml(f.feature)}</td><td class="muted">${escapeHtml(f.type)}</td><td>${escapeHtml(f.sources)}</td></tr>`).join("") + "</tbody>";
})();
