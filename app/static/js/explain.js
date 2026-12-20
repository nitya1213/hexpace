/* SHAP waterfall + contribution table shared by Trip Intelligence and Model Insights. */
(function (global) {
  "use strict";
  const { plot, C, fmt, escapeHtml } = global.MMI;

  const MINUTE_TICKS = [1, 2, 3, 5, 8, 10, 15, 20, 30, 45, 60, 90, 120];

  function formatValue(feature, v) {
    if (v == null) return "—";
    if (feature.startsWith("hist_") && feature.endsWith("_log_n")) return `${fmt.int(Math.expm1(v))} trips`;
    if (feature.startsWith("hist_") && feature.endsWith("logdur")) return `${fmt.min(Math.expm1(v))} min`;
    if (feature.startsWith("hist_") && feature.endsWith("logspeed")) return `${fmt.num(Math.exp(v), 1)} km/h`;
    if (feature === "log_haversine_km") return `log1p(${fmt.num(Math.expm1(v), 2)} km)`;
    if (feature.endsWith("_km")) return `${fmt.num(v, 2)} km`;
    if (["is_weekend", "is_holiday", "is_peak_morning", "is_peak_evening", "is_night", "pickup_airport", "dropoff_airport"].includes(feature)) return v ? "yes" : "no";
    if (feature === "pickup_hour") return `${String(v).padStart(2, "0")}:00`;
    if (feature === "pickup_dow") return ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][v] || v;
    if (Number.isInteger(v)) return String(v);
    return fmt.num(v, 4);
  }

  /** contributions: [{feature,label,value,shap}], baseLog, other (sum of remaining shap) */
  function waterfall(nodeId, contributions, baseLog, other, maxBars = 12) {
    const top = contributions.slice(0, maxBars);
    const rest = contributions.slice(maxBars).reduce((s, c) => s + c.shap, 0) + (other || 0);
    const labels = ["Reference (avg. trip)", ...top.map((c) => `${c.label} = ${formatValue(c.feature, c.value)}`)];
    const xs = [baseLog, ...top.map((c) => c.shap)];
    const measure = ["absolute", ...top.map(() => "relative")];
    if (Math.abs(rest) > 1e-6) { labels.push("All other features"); xs.push(rest); measure.push("relative"); }
    labels.push("Prediction"); xs.push(0); measure.push("total");
    const final = xs.slice(0, -1).reduce((a, b) => a + b, 0);
    const text = xs.map((v, i) => {
      if (i === 0) return `${fmt.min(Math.expm1(v))} min`;
      if (i === xs.length - 1) return `${fmt.min(Math.expm1(final))} min`;
      return `×${Math.exp(v).toFixed(2)}`;
    });
    const lo = Math.min(baseLog, final, ...cumulative(xs)) - 0.15, hi = Math.max(baseLog, final, ...cumulative(xs)) + 0.15;
    const ticks = MINUTE_TICKS.filter((m) => Math.log1p(m * 60) >= lo && Math.log1p(m * 60) <= hi);
    plot(nodeId, [{
      type: "waterfall", orientation: "h", y: labels, x: xs, measure, text, textposition: "outside",
      textfont: { family: "JetBrains Mono", size: 10.5, color: C.text2 }, cliponaxis: false,
      increasing: { marker: { color: C.rose } }, decreasing: { marker: { color: C.sky } }, totals: { marker: { color: C.accent } },
      connector: { line: { color: C.border, width: 1 } }, hoverinfo: "y+text",
    }], {
      margin: { l: 250, r: 60, t: 6, b: 40 },
      yaxis: { autorange: "reversed", gridcolor: "rgba(0,0,0,0)", tickfont: { family: "Inter", size: 11, color: C.text2 } },
      xaxis: { range: [lo, hi], tickvals: ticks.map((m) => Math.log1p(m * 60)), ticktext: ticks.map((m) => `${m}m`), title: { text: "predicted duration (log scale)" } },
    });
  }

  function cumulative(xs) {
    const out = []; let s = 0;
    xs.slice(0, -1).forEach((v) => { s += v; out.push(s); });
    return out;
  }

  function table(node, contributions) {
    const max = Math.max(...contributions.map((c) => Math.abs(c.shap)), 1e-9);
    node.innerHTML = `<thead><tr><th>Feature</th><th class="n">Value</th><th class="n">Effect</th><th style="width:64px">Size</th></tr></thead><tbody>` +
      contributions.map((c) => {
        const w = (Math.abs(c.shap) / max) * 100;
        const color = c.shap >= 0 ? "var(--rose)" : "var(--sky)";
        return `<tr><td>${escapeHtml(c.label)}<div class="muted" style="font-size:11px">${escapeHtml(c.group || "")}</div></td>
          <td class="n">${escapeHtml(formatValue(c.feature, c.value))}</td>
          <td class="n" style="color:${color}">${c.shap >= 0 ? "+" : ""}${((Math.exp(c.shap) - 1) * 100).toFixed(1)}%</td>
          <td><div style="height:8px;border-radius:4px;background:var(--surface-3);position:relative"><i style="position:absolute;top:0;bottom:0;${c.shap >= 0 ? "left:50%" : "right:50%"};width:${w / 2}%;background:${color};border-radius:4px"></i><i style="position:absolute;left:50%;top:-2px;bottom:-2px;width:1px;background:var(--border-strong)"></i></div></td></tr>`;
      }).join("") + "</tbody>";
  }

  global.Explain = { waterfall, table, formatValue };
})(window);
