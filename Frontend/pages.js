// Evaluation pages: Overview, Model Performance, Cost Analysis, Explainability, Model Monitoring.
// Data comes from the API's offline evaluation of the labelled test period (see Backend/app/evaluation.py).
// Uses helpers defined in app.js (api, $, fmt, pct, esc, ICON, ACTIONS, kpiHtml, ...), resolved at call time.
const Pages = (() => {
  const cache = new Map();
  /** Cached GET for results that do not change while the API runs. */
  function get(path) {
    if (!cache.has(path)) cache.set(path, api(path).catch((e) => { cache.delete(path); throw e; }));
    return cache.get(path);
  }
  const debounce = (fn, ms = 200) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };
  const C = () => ({ genuine: Charts.SERIES.s1, fraud: Charts.SERIES.s2, third: Charts.SERIES.s3, ink: Charts.css("--ink"),
    neutral: Charts.css("--neutral-bar"), accent: Charts.css("--accent") });
  const num = (v, d = 0) => (v === null || v === undefined ? "–" : fmt(v, d));
  const pctOr = (v, d) => (v === null || v === undefined ? "–" : pct(v, d));
  const signed = (v, d = 0) => (v === null || v === undefined ? "–" : `${v >= 0 ? "+" : "−"}${fmt(Math.abs(v), d)}`);
  const tt = (...a) => Charts.ttRow(...a);
  const pctTick = (v) => (v >= 0.01 || v === 0 ? `${+(v * 100).toFixed(0)}%` : `${+(v * 100).toPrecision(1)}%`);
  const busy = (id) => { const el = $(id); if (el && !el.children.length) el.innerHTML = `<div class="loading">Loading…</div>`; };

  // ===================================================================== 1. OVERVIEW
  async function overview() {
    busy("ov-kpis");
    const o = await api("/overview");          // not cached: carries live API latency
    const ds = o.dataset, tp = o.test_period, live = o.live, c = C();
    const liveLat = live.transactions_scored > 0;
    const lat = liveLat ? live.latency_ms.avg : o.benchmark_latency_ms;
    $("ov-kpis").innerHTML = kpiHtml([
      ["Transactions analyzed", num(ds.rows), `All of creditcard.csv (${num(ds.hours_covered)} h). The latest ${num(ds.test_rows)} are the unseen test period.`],
      ["Fraud detected", `${num(tp.frauds_detected)}<small>/ ${num(tp.frauds)}</small>`, `${pct(tp.detection_rate, 0)} of test-period frauds stopped (blocked or reviewed)`, "good"],
      ["Expected cost savings", num(tp.cost_savings), `${pct(tp.savings_rate, 0)} less than approving everything (realised on test labels)`, "accent"],
      ["Average latency", `${fmt(lat, 1)} ms`, liveLat
        ? `Live API average over ${num(Math.min(live.transactions_scored, 1000))} transactions · p95 ${fmt(live.latency_ms.p95, 1)} ms`
        : "Benchmark: model + TreeSHAP for one transaction. Score transactions to see live latency."],
    ]);
    $("ov-kpis2").innerHTML = kpiHtml([
      ["Fraud rate", pct(ds.fraud_rate, 3), `${num(ds.frauds)} frauds in ${num(ds.rows)} transactions`],
      ["Fraud amount", num(ds.fraud_amount), `Median fraud ${fmt(ds.median_fraud_amount)} vs ${fmt(ds.median_amount)} overall`],
      ["PR-AUC (test)", fmt(tp.pr_auc, 3), `A random model scores ${fmt(ds.fraud_rate, 4)}`],
      ["ROC-AUC (test)", fmt(tp.roc_auc, 3), "Looks high on imbalanced data; PR-AUC is stricter"],
      ["False declines", num(tp.false_declines), `Genuine customers blocked of ${num(tp.transactions - tp.frauds)}`, tp.false_declines ? "bad" : "good"],
      ["Manual reviews", num(tp.reviews), `${pct(tp.reviews / tp.transactions, 2)} of test transactions`],
    ]);

    const dec = tp.decisions, total = ACTIONS.reduce((a, k) => a + dec[k], 0);
    $("ov-mix").innerHTML = `
      <div class="mixbar">${ACTIONS.filter((a) => dec[a] > 0).map((a) => `<i class="${a}" style="flex:${Math.max(dec[a], total * 0.004)}" data-act="${a}"></i>`).join("")}</div>
      <div class="mixrows">${ACTIONS.map((a) => `
        <div class="mixrow">
          <span><span class="action-tag ${a}">${ICON[a]} ${a}</span></span>
          <span class="n">${num(dec[a])}<small>${pct(dec[a] / total, 2)}</small></span>
          <span class="amt">${a === "APPROVE" ? "fraud gets through if wrong" : a === "REVIEW" ? `${num(o.cost_matrix.review_cost, 2)} per review` : `${num(o.cost_matrix.fp_cost, 2)} per false decline`}<small>cost driver</small></span>
        </div>`).join("")}</div>`;
    $("ov-mix").querySelectorAll(".mixbar i").forEach((seg) => {
      const a = seg.dataset.act;
      seg.addEventListener("mousemove", (e) => Charts.showTip(`<b>${a}</b>${tt("Transactions", num(dec[a]), Charts.COLORS[a])}${tt("Share", pct(dec[a] / total, 2))}`, e));
      seg.addEventListener("mouseleave", Charts.hideTip);
    });

    const h = o.hourly;
    Charts.columns($("ov-hourly"), {
      categories: h.map((r) => String(r.hour).padStart(2, "0")),
      series: [{ name: "Fraud rate", color: c.fraud, values: h.map((r) => r.frauds / r.transactions) }],
      yFormat: (v) => `${+(v * 100).toFixed(2)}%`, yTitle: "Fraud rate", height: 260,
      hlines: [{ y: ds.fraud_rate, label: "overall", right: true }],
      tip: (i) => `<b>Hour ${String(h[i].hour).padStart(2, "0")}:00</b>${tt("Fraud rate", pct(h[i].frauds / h[i].transactions, 3), c.fraud)}${tt("Frauds", num(h[i].frauds))}${tt("Transactions", num(h[i].transactions))}`,
    });

    const ah = o.amount_hist, edges = ah.edges;
    const mids = edges.slice(0, -1).map((e, i) => Math.sqrt(Math.max(e, 0.5) * edges[i + 1]));
    const share = (arr) => { const t = arr.reduce((a, b) => a + b, 0) || 1; return arr.map((v) => v / t); };
    const g = share(ah.genuine), f = share(ah.fraud);
    const amtTip = (name, color, arr, raw) => (i) => tt(name, `${pct(arr[i], 1)} (${num(raw[i])})`, color);
    Charts.xy($("ov-amount"), {
      series: [
        { name: "Genuine", color: c.genuine, x: mids, y: g, markers: true, tip: amtTip("Genuine", c.genuine, g, ah.genuine) },
        { name: "Fraud", color: c.fraud, x: mids, y: f, markers: true, tip: amtTip("Fraud", c.fraud, f, ah.fraud) },
      ],
      xLog: true, xFormat: (v) => Charts.compact(v), yFormat: pctTick, yDomain: [0, Math.ceil(Math.max(...g, ...f) * 20) / 20],
      xTitle: "Transaction amount (log scale)", yTitle: "Share of class", height: 300,
      tipHead: (x, se, i) => `Amount ${fmt(edges[i], 0)} – ${fmt(edges[i + 1], 0)}`,
    });
    const cm = o.cost_matrix;
    $("ov-foot").textContent = `Costs: a missed fraud loses its amount (min ${fmt(cm.min_fn_cost)}), a false decline costs ${fmt(cm.fp_cost)}, a review ${fmt(cm.review_cost)}${cm.use_review ? "" : " (review disabled)"}. `
      + `Chronological split: first ${num(ds.train_rows)} transactions (${ds.train_frauds} frauds) for training, last ${num(ds.test_rows)} (${ds.test_frauds} frauds) for testing. Evaluated ${new Date(o.computed_at).toLocaleString()}.`;
  }

  // ===================================================================== 3. MODEL PERFORMANCE
  let threshold = 0.5;
  async function performance() {
    busy("pf-kpis");
    const m = await get(`/performance?threshold=${threshold.toFixed(2)}`);
    const at = m.at_threshold, cm = m.confusion_matrix, best = m.best_f1, c = C();
    $("pf-kpis").innerHTML = kpiHtml([
      ["PR-AUC", fmt(m.pr_auc, 3), `Average precision; a random model scores ${fmt(m.base_rate, 4)}`, "accent"],
      ["ROC-AUC", fmt(m.roc_auc, 3), "Area under the ROC curve"],
      ["Precision", pct(at.precision, 1), `Flagged transactions that are fraud, at ${threshold.toFixed(2)}`],
      ["Recall", pct(at.recall, 1), `Frauds flagged, at ${threshold.toFixed(2)}`],
      ["F1", fmt(at.f1, 3), `Best F1 ${fmt(best.f1, 3)} at threshold ${fmt(best.threshold, 3)}`],
      ["Brier score", fmt(m.brier_score, 5), `Calibration error (ECE) ${fmt(m.ece, 5)}`],
    ]);

    const pr = m.pr_curve;
    $("pf-pr-sub").textContent = `Average precision ${fmt(m.pr_auc, 3)} on ${num(m.n)} test transactions (${m.frauds} frauds).`;
    Charts.xy($("pf-pr"), {
      series: [{ name: "XGBoost", color: c.genuine, x: pr.recall, y: pr.precision,
        tip: (i) => tt("Precision", pct(pr.precision[i], 1), c.genuine) + tt("Recall", pct(pr.recall[i], 1)) + tt("Threshold", fmt(pr.threshold[i], 3)) }],
      xDomain: [0, 1], yDomain: [0, 1.02], xFormat: pctTick, yFormat: pctTick, xTitle: "Recall", yTitle: "Precision", height: 320,
      hlines: [{ y: m.base_rate, label: `random (${pct(m.base_rate, 2)})` }],
      points: [
        { x: at.recall, y: at.precision, color: c.ink, label: `threshold ${threshold.toFixed(2)}`, legend: `Threshold ${threshold.toFixed(2)}` },
        { x: m.policy.recall, y: m.policy.precision, color: c.fraud, symbol: "diamond", legend: "Cost-sensitive policy" },
      ],
      tipHead: () => "Precision-recall",
    });
    const roc = m.roc_curve;
    $("pf-roc-sub").textContent = `AUC ${fmt(m.roc_auc, 3)}. False positive rate on a log scale: the useful region is tiny.`;
    Charts.xy($("pf-roc"), {
      series: [
        { name: "XGBoost", color: c.genuine, x: roc.fpr, y: roc.tpr,
          tip: (i) => tt("True positive rate", pct(roc.tpr[i], 1), c.genuine) + tt("False positive rate", pct(roc.fpr[i], 3)) + tt("Threshold", fmt(roc.threshold[i], 3)) },
        { name: "Random", color: Charts.css("--muted"), x: [1e-5, 1e-3, 1e-1, 1], y: [1e-5, 1e-3, 1e-1, 1], dash: "5 4", width: 1.2, noTip: true },
      ],
      xLog: true, xDomain: [1e-5, 1], yDomain: [0, 1.02], xFormat: (v) => `${+(v * 100).toPrecision(1)}%`, yFormat: pctTick,
      xTitle: "False positive rate (log scale)", yTitle: "True positive rate", height: 320,
      points: [{ x: Math.max(at.false_positive_rate, 1e-5), y: at.recall, color: c.ink, label: `threshold ${threshold.toFixed(2)}` }],
      tipHead: () => "ROC",
    });

    const rowG = cm.tn + cm.fp, rowF = cm.fn + cm.tp;
    const cell = (v, row, label, tone) => `<td class="${tone}"><b>${num(v)}</b><small>${label} · ${pct(row ? v / row : 0, 2)}</small></td>`;
    $("pf-cm-thr").textContent = `at ${threshold.toFixed(2)}`;
    $("pf-cm").innerHTML = `<table class="matrix"><thead><tr><th></th><th>Predicted genuine</th><th>Predicted fraud</th></tr></thead><tbody>
      <tr><th class="rowh">Actual genuine</th>${cell(cm.tn, rowG, "True negative", "good")}${cell(cm.fp, rowG, "False positive", "bad")}</tr>
      <tr><th class="rowh">Actual fraud</th>${cell(cm.fn, rowF, "Missed fraud", "bad")}${cell(cm.tp, rowF, "Caught", "good")}</tr></tbody></table>`;
    $("pf-cm-cap").textContent = `Precision ${pct(at.precision, 1)}, recall ${pct(at.recall, 1)}, ${pct(at.flag_rate, 3)} of transactions flagged. Percentages are of each row.`;
    $("pf-policy").innerHTML = policyMatrixHtml(m.policy.matrix);
    $("pf-policy-cap").textContent = `The policy stops ${pct(m.policy.recall, 1)} of frauds (block or review); ${pct(m.policy.precision, 1)} of the transactions it stops are fraud. Reviews are cheap, so it flags more than a 0.5 threshold.`;

    const cal = m.calibration.filter((b) => b.fraud_rate > 0), zero = m.calibration.filter((b) => b.fraud_rate === 0);
    const maxCount = Math.max(...cal.map((b) => b.count));
    Charts.xy($("pf-cal"), {
      series: [
        { name: "Perfectly calibrated", color: Charts.css("--muted"), x: [1e-4, 1], y: [1e-4, 1], dash: "5 4", width: 1.2, noTip: true },
        { name: "XGBoost", color: c.genuine, x: cal.map((b) => b.mean_predicted), y: cal.map((b) => b.fraud_rate), markers: true,
          markerR: (i) => 4 + 8 * Math.sqrt(cal[i].count / maxCount),
          tip: (i) => tt("Mean predicted", pct(cal[i].mean_predicted, 3), c.genuine) + tt("Actual fraud rate", pct(cal[i].fraud_rate, 3))
            + tt("Frauds / transactions", `${cal[i].frauds} / ${num(cal[i].count)}`) },
      ],
      xLog: true, yLog: true, xDomain: [1e-4, 1], yDomain: [1e-4, 1], xFormat: pctTick, yFormat: pctTick, nearest: "xy",
      xTitle: "Mean predicted probability (log)", yTitle: "Actual fraud rate (log)", height: 320,
      tipHead: (x, se, i) => (se.name === "XGBoost" ? `Bin ${cal[i].bin}` : ""),
    });
    $("pf-cal-cap").textContent = "Marker size = transactions in the bin. Points below the diagonal mean the model over-estimates risk."
      + (zero.length ? ` Bins with no fraud (not shown on log axes): ${zero.map((b) => b.bin).join(", ")}.` : "");

    const hs = m.score_hist, le = hs.log10_edges;
    const xs = le.slice(0, -1).map((e, i) => 10 ** ((e + le[i + 1]) / 2));
    const sh = (arr) => { const t = arr.reduce((a, b) => a + b, 0) || 1; return arr.map((v) => v / t); };
    const gs = sh(hs.genuine), fs = sh(hs.fraud);
    Charts.xy($("pf-hist"), {
      series: [
        { name: "Genuine", color: c.genuine, x: xs, y: gs, step: true, area: true, tip: (i) => tt("Genuine", `${pct(gs[i], 1)} (${num(hs.genuine[i])})`, c.genuine) },
        { name: "Fraud", color: c.fraud, x: xs, y: fs, step: true, area: true, tip: (i) => tt("Fraud", `${pct(fs[i], 1)} (${num(hs.fraud[i])})`, c.fraud) },
      ],
      xLog: true, xDomain: [1e-6, 1], yFormat: pctTick, xFormat: (v) => (v >= 0.01 ? pctTick(v) : `1e${Math.round(Math.log10(v))}`),
      xTitle: "Predicted fraud probability (log)", yTitle: "Share of class", height: 320,
      vlines: [{ x: threshold, label: `threshold ${threshold.toFixed(2)}`, solid: true, color: c.ink, width: 2 }],
      tipHead: (x) => `p ≈ ${x < 0.001 ? x.toExponential(1) : pct(x, 2)}`,
    });
  }

  // ===================================================================== 4. COST ANALYSIS
  function costInputs() {
    return { fp: +$("co-fp").value, rv: +$("co-rv").value, min: +$("co-min").value, review: $("co-review").checked };
  }
  function setCostInputs() {
    const e = state.info?.decision_engine;
    if (!e) return;
    $("co-fp").value = e.fp_cost; $("co-rv").value = e.review_cost; $("co-min").value = e.min_fn_cost; $("co-review").checked = e.use_review;
  }
  async function costs() {
    if ($("co-fp").value === "") setCostInputs();
    busy("co-kpis");
    const p = costInputs();
    if ([p.fp, p.rv, p.min].some((v) => !Number.isFinite(v) || v < 0)) throw new Error("Costs must be numbers ≥ 0.");
    const c = await get(`/cost-analysis?fp_cost=${p.fp}&review_cost=${p.rv}&min_fn_cost=${p.min}&use_review=${p.review}`);
    const s = c.strategies, engine = s["Cost-sensitive engine"], all = s["Approve everything"], t05 = s["Threshold 0.5"], best = c.best_threshold, col = C();
    $("co-kpis").innerHTML = kpiHtml([
      ["Cost-sensitive engine", num(engine.total_cost), `${num(engine.savings_vs_approve_all)} saved vs approving everything`, "accent"],
      ["Approve everything", num(all.total_cost), `Every one of the ${c.frauds} test frauds gets through`],
      ["Threshold 0.5", num(t05.total_cost), `${signed(t05.total_cost - engine.total_cost)} vs the engine · ignores the amount`],
      ["Best single threshold", num(best.total_cost), `At p ≥ ${fmt(best.threshold, 3)}, chosen with hindsight on test labels`],
    ]);

    const sw = c.threshold_sweep;
    const money = (v) => num(v);
    Charts.xy($("co-sweep"), {
      series: [
        { name: "Total cost", color: col.genuine, width: 3, x: sw.threshold, y: sw.total_cost,
          tip: (i) => tt("Total cost", money(sw.total_cost[i]), col.genuine) + tt("Frauds caught", `${sw.frauds_caught[i]} / ${c.frauds}`) + tt("False declines", num(sw.false_declines[i])) },
        { name: "Missed fraud loss", color: col.fraud, x: sw.threshold, y: sw.missed_fraud_loss, tip: (i) => tt("Missed fraud loss", money(sw.missed_fraud_loss[i]), col.fraud) },
        { name: "False decline cost", color: col.third, x: sw.threshold, y: sw.false_decline_cost, tip: (i) => tt("False decline cost", money(sw.false_decline_cost[i]), col.third) },
      ],
      xLog: true, xDomain: [1e-4, 1], yDomain: [0, Math.max(all.total_cost * 1.5, engine.total_cost * 2)],
      xFormat: (v) => (v >= 0.01 ? `${v}` : `1e${Math.round(Math.log10(v))}`), yFormat: (v) => Charts.compact(v),
      xTitle: "Block threshold (log scale)", yTitle: "Cost on the test period", height: 360,
      hlines: [{ y: engine.total_cost, label: `Cost-sensitive engine ${money(engine.total_cost)}` }],
      vlines: [{ x: best.threshold, label: `best threshold ${fmt(best.threshold, 3)}` }],
      tipHead: (x) => `Threshold ${x < 0.01 ? x.toExponential(1) : fmt(x, 3)}`,
    });
    const gap = best.total_cost - engine.total_cost;
    $("co-caption").textContent = "Low thresholds decline many genuine customers; high ones let fraud through. The y-axis is cut off where blocking almost everything gets very expensive. "
      + (gap >= 0
        ? `With these costs the engine beats even the hindsight-best threshold by ${money(gap)}: it weighs each transaction's amount${p.review ? " and sends borderline cases to review" : ""}.`
        : `With these costs the hindsight-best threshold is ${money(-gap)} cheaper than the engine. The engine trusts the probabilities as calibrated; see the calibration plot on Model Performance.`);

    let rows = Object.entries(s).map(([name, v]) => ({ name, ...v })).sort((a, b) => a.total_cost - b.total_cost);
    if ($("co-hide-block").checked) rows = rows.filter((r) => !["Block everything", "Review everything"].includes(r.name));
    Charts.hstacked($("co-strat"), rows.map((r) => ({
      label: r.name, bold: r.name === "Cost-sensitive engine", display: money(r.total_cost),
      parts: [{ name: "Missed fraud", value: r.missed_fraud_loss, color: col.fraud },
        { name: "False declines", value: r.false_decline_cost, color: col.third },
        { name: "Reviews", value: r.review_cost, color: col.genuine }],
      tip: `<b>${esc(r.name)}</b>${tt("Missed fraud", money(r.missed_fraud_loss), col.fraud)}${tt("False declines", `${money(r.false_decline_cost)} (${num(r.false_declines)})`, col.third)}`
        + `${tt("Reviews", `${money(r.review_cost)} (${num(r.reviews)})`, col.genuine)}${tt("Total", money(r.total_cost))}${tt("Frauds caught", `${r.frauds_caught} / ${c.frauds}`)}`,
    })), { labelWidth: 250, format: (v) => Charts.compact(Math.round(v)) });

    const band = c.by_amount_band;
    Charts.columns($("co-band"), {
      categories: band.map((b) => b.band),
      series: [{ name: "Approve everything", color: col.fraud, values: band.map((b) => b.approve_all) },
        { name: "Threshold 0.5", color: col.third, values: band.map((b) => b.threshold_0_5) },
        { name: "Cost-sensitive engine", color: col.genuine, values: band.map((b) => b.engine) }],
      yTitle: "Realised cost", xTitle: "Transaction amount band", height: 300,
      tip: (i) => `<b>Amount ${esc(band[i].band)}</b>${tt("Approve everything", money(band[i].approve_all), col.fraud)}${tt("Threshold 0.5", money(band[i].threshold_0_5), col.third)}`
        + `${tt("Cost-sensitive engine", money(band[i].engine), col.genuine)}${tt("Frauds / transactions", `${band[i].frauds} / ${num(band[i].transactions)}`)}`,
    });

    $("co-table").innerHTML = `<thead><tr><th>Strategy</th><th class="num">Total cost</th><th class="num">Saved vs approve-all</th><th class="num">Missed fraud loss</th>
      <th class="num">False declines</th><th class="num">Reviews</th><th class="num">Frauds caught</th></tr></thead><tbody>${Object.entries(s)
      .sort((a, b) => a[1].total_cost - b[1].total_cost).map(([k, v]) => `<tr${k === "Cost-sensitive engine" ? ' style="font-weight:700"' : ""}><td>${esc(k)}</td>
      <td class="num">${money(v.total_cost)}</td><td class="num ${v.savings_vs_approve_all >= 0 ? "delta-good" : "delta-bad"}">${signed(v.savings_vs_approve_all)}</td>
      <td class="num">${money(v.missed_fraud_loss)}</td><td class="num">${num(v.false_declines)}</td><td class="num">${num(v.reviews)}</td>
      <td class="num">${v.frauds_caught} / ${c.frauds}</td></tr>`).join("")}</tbody>`;
    $("co-note").textContent = c.note;
  }

  // ===================================================================== 5. EXPLAINABILITY
  async function explain() {
    const e = await get("/explainability?top_n=15");
    const c = C(), imp = e.importance;
    $("ex-sample").textContent = `Computed on ${e.sample.frauds} test-period frauds and ${num(e.sample.genuine)} random genuine transactions. ${e.note}`;
    Charts.hbars($("ex-imp"), imp.slice(0, 15).map((f) => ({
      label: f.feature, value: f.mean_abs_shap, display: fmt(f.mean_abs_shap, 3), color: c.genuine,
      tip: `<b>${esc(f.feature)}</b>${tt("Meaning", f.description)}${tt("Mean |SHAP|", fmt(f.mean_abs_shap, 4))}`,
    })), { labelWidth: 150, rowH: 28 });

    $("ex-ramp").innerHTML = Charts.rampLegend("low value", "high value");
    const rows = e.beeswarm, pts = [];
    let seed = 7;
    const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
    rows.forEach((r, i) => r.shap.forEach((v, j) => pts.push({
      x: v, y: i + (rnd() - 0.5) * 0.6, color: Charts.seq(r.value_pct[j]), r: r.is_fraud[j] ? 3.5 : 2.8, opacity: 0.85,
      d: { f: r.feature, shap: v, pct: r.value_pct[j], fraud: r.is_fraud[j] },
    })));
    Charts.scatter($("ex-bee"), {
      points: pts, yCats: rows.map((r) => r.feature), zeroX: true, height: rows.length * 30 + 50, left: 110,
      xTitle: "SHAP value (← lowers risk · raises risk →)",
      tip: (p) => `<b>${esc(p.d.f)}</b>${tt("SHAP", (p.d.shap >= 0 ? "+" : "") + fmt(p.d.shap, 3))}${tt("Value percentile", pct(p.d.pct, 0))}${tt("Class", p.d.fraud ? "Fraud" : "Genuine")}`,
    });

    const top = imp.slice(0, 12);
    Charts.hdiverge($("ex-push"), {
      labels: top.map((f) => f.feature),
      series: [{ name: "Genuine", color: c.genuine, values: top.map((f) => f.mean_shap_genuine) },
        { name: "Fraud", color: c.fraud, values: top.map((f) => f.mean_shap_fraud) }],
      format: (v) => fmt(v, 2), xTitle: "Average SHAP (log-odds)",
    });

    const sel = $("ex-feature");
    if (!sel.options.length) {
      sel.innerHTML = imp.map((f) => `<option value="${esc(f.feature)}">${esc(f.feature)} — ${esc(f.description)}</option>`).join("");
      sel.onchange = () => dependence().catch(showPageError);
    }
    await dependence();
    await localList();
  }

  async function dependence() {
    const feature = $("ex-feature").value, c = C();
    const d = await get(`/explainability/dependence?feature=${encodeURIComponent(feature)}`);
    const pts = d.value.map((v, i) => ({ x: v, y: d.shap[i], fraud: d.is_fraud[i] }))
      .sort((a, b) => a.fraud - b.fraud)                                 // frauds drawn on top
      .map((p) => ({ ...p, color: p.fraud ? c.fraud : c.genuine, r: p.fraud ? 4.5 : 3, opacity: p.fraud ? 0.95 : 0.45, ring: p.fraud }));
    Charts.scatter($("ex-dep"), {
      points: pts, zeroY: true, height: 330, xTitle: `${feature} value`, yTitle: "SHAP (log-odds)",
      legend: [["Genuine", c.genuine], ["Fraud", c.fraud]],
      tip: (p) => `<b>${p.fraud ? "Fraud" : "Genuine"}</b>${tt(feature, fmt(p.x, 3))}${tt("SHAP", (p.y >= 0 ? "+" : "") + fmt(p.y, 3))}`,
    });
  }

  let explainId = null;
  async function localList() {
    const txns = await api("/transactions?limit=200");
    const sel = $("ex-txn");
    if (!txns.length) { sel.innerHTML = ""; $("ex-open").disabled = true; return; }
    $("ex-open").disabled = false;
    if (!txns.some((t) => t.transaction_id === explainId)) explainId = txns[0].transaction_id;
    sel.innerHTML = txns.map((t) => `<option value="${esc(t.transaction_id)}"${t.transaction_id === explainId ? " selected" : ""}>${esc(t.transaction_id)} · ${fmt(t.amount)} · p=${pct(t.fraud_probability)} · ${t.decision}${t.outcome ? ` · ${esc(t.outcome)}` : ""}</option>`).join("");
    await renderLocal();
  }
  async function renderLocal() {
    if (!explainId) return;
    const x = await api(`/explain/${encodeURIComponent(explainId)}?top_n=12`);
    $("ex-local").innerHTML = `
      <div class="kpis" style="box-shadow:none;border:1px solid var(--line);border-radius:12px;grid-template-columns:repeat(5,minmax(0,1fr))">${kpiHtml([
        ["Fraud probability", pct(x.fraud_probability), x.risk_level.toLowerCase() + " risk"],
        ["Verdict", `<span class="verdict-tag ${x.verdict}" style="font-size:18px">${x.verdict.charAt(0) + x.verdict.slice(1).toLowerCase()}</span>`, ""],
        ["Action", `<span class="action-tag ${x.decision}" style="font-size:15px">${ICON[x.decision]} ${x.decision}</span>`, `expected cost ${fmt(x.expected_costs[x.decision], 4)}`],
        ["Amount", fmt(x.amount), `time ${num(x.time)} s`],
        ["Outcome", x.outcome ? esc(x.outcome) : "–", x.outcome ? "against the known label" : "label unknown"],
      ])}</div>
      <p class="summary" style="margin:16px 0">${esc(x.summary)}</p>
      <div class="card-head" style="margin-bottom:6px"><h3>Top contributions <span class="muted">SHAP · log-odds</span></h3>
        <div class="legend"><span><i class="sw raise"></i>Raises fraud risk</span><span><i class="sw lower"></i>Lowers fraud risk</span></div></div>
      <div class="factors">${factorsHtml(x.factors)}</div>`;
  }
  async function scoreRandom(label, btn) {
    btn.disabled = true;
    try {
      const s = await api(`/samples/random?label=${label}`);
      const r = await api("/predict", { method: "POST", body: JSON.stringify(s.transaction) });
      explainId = r.transaction_id;
      await localList();
    } catch (e) { showPageError(e); } finally { btn.disabled = false; }
  }

  // ===================================================================== 6. MONITORING
  const STATUS = { healthy: ["healthy", "✓"], watch: ["watch", "!"], investigate: ["investigate", "?"], "retrain recommended": ["retrain", "✕"] };
  async function drift() {
    busy("mo-status");
    const n = $("mo-windows").value, sim = $("mo-sim").checked, c = C();
    const m = await get(`/monitoring?windows=${n}&simulate_shift=${sim}`);
    const wins = m.windows, th = m.thresholds;
    $("mo-status").innerHTML = wins.map((w) => {
      const [cls, icon] = STATUS[w.status];
      return `<div class="win ${cls}"><span class="name">${w.window}${w.simulated_shift ? ' <span class="tag">simulated</span>' : ""}</span>
        <span class="period">Hours ${fmt(w.hours_from, 0)}–${fmt(w.hours_to, 0)} · ${num(w.rows)} txns</span>
        <span class="state"><i>${icon}</i>${w.status.charAt(0).toUpperCase() + w.status.slice(1)}</span>
        <span class="alerts-txt">${w.alerts.length ? esc(w.alerts.join(", ")) : "No drift alerts"}</span></div>`;
    }).join("");
    $("mo-note").textContent = `${m.note} Degraded = PR-AUC below ${pct(th.degradation_pr_auc_ratio, 0)} of the test-period value (${fmt(m.baseline.pr_auc, 3)}) `
      + `or policy recall ${fmt(th.degradation_recall_points * 100, 0)} points under it (${pct(m.baseline.policy_recall, 1)}). Feature drift alert: normed Wasserstein > ${th.wasserstein}; prediction drift: PSI > ${th.psi}.`;

    $("mo-table").innerHTML = `<thead><tr><th>Window</th><th class="num">Rows</th><th class="num">Drifted features</th><th class="num">Prediction PSI</th>
      <th class="num">Flag rate</th><th class="num">Mean amount Δ</th><th class="num">Max missing</th><th class="num">Frauds</th><th class="num">PR-AUC</th>
      <th class="num">Policy recall</th><th class="num">Cost / txn</th></tr></thead><tbody>${wins.map((w) => `<tr>
      <td><b>${w.window}</b></td><td class="num">${num(w.rows)}</td><td class="num">${w.drifted_columns} (${pct(w.drift_share, 0)})</td>
      <td class="num ${w.prediction_psi > th.psi ? "delta-bad" : ""}">${fmt(w.prediction_psi, 4)}</td><td class="num">${pct(w.flag_rate, 2)}</td>
      <td class="num ${Math.abs(w.amount_mean_change) > th.amount_change ? "delta-bad" : ""}">${w.amount_mean_change >= 0 ? "+" : ""}${pct(w.amount_mean_change, 1)}</td>
      <td class="num ${w.missing_columns.length ? "delta-bad" : ""}">${pct(w.max_missing_share, 1)}</td><td class="num">${w.performance.frauds}</td>
      <td class="num ${w.degraded ? "delta-bad" : ""}">${w.performance.pr_auc === null ? "–" : fmt(w.performance.pr_auc, 3)}</td>
      <td class="num">${pctOr(w.performance.policy_recall, 1)}</td><td class="num">${fmt(w.performance.realized_cost_per_txn, 4)}</td></tr>`).join("")}</tbody>`;

    const h = m.heatmap, max = Math.max(th.wasserstein * 3, ...h.values.flat().filter((v) => v !== null));
    $("mo-heat-sub").textContent = `Normalised Wasserstein distance per feature (top 15). Alert above ${th.wasserstein}.`;
    $("mo-ramp").innerHTML = Charts.rampLegend("0", fmt(max, 2));
    Charts.heatmap($("mo-heat"), {
      rows: h.columns, cols: h.windows, values: h.values, max, labelWidth: 140, cellH: 26,
      text: (i, j) => (h.values[i][j] === null ? "" : fmt(h.values[i][j], 2)),
      tip: (i, j) => `<b>${esc(h.columns[i])} · ${h.windows[j]}</b>${tt("Normed Wasserstein", fmt(h.values[i][j], 3))}${tt("Drifted", h.values[i][j] > th.wasserstein ? "yes" : "no")}`,
    });
    Charts.columns($("mo-psi"), {
      categories: wins.map((w) => w.window), series: [{ name: "Prediction PSI", color: c.genuine, values: wins.map((w) => w.prediction_psi) }],
      yFormat: (v) => fmt(v, 2), hlines: [{ y: th.psi, label: `alert ${th.psi}`, right: true }], height: 200,
    });
    Charts.xy($("mo-perf"), {
      series: [
        { name: "PR-AUC", color: c.genuine, markers: true, x: wins.map((_, i) => i + 1), y: wins.map((w) => w.performance.pr_auc) },
        { name: "Policy recall", color: c.fraud, markers: true, x: wins.map((_, i) => i + 1), y: wins.map((w) => w.performance.policy_recall) },
      ],
      xDomain: [0.7, wins.length + 0.3], yDomain: [0, 1.05], xTicks: wins.map((_, i) => i + 1), xFormat: (v) => `W${v}`, yFormat: pctTick,
      yTip: (v) => (v === null ? "–" : pct(v, 1)), height: 220, tipHead: (x) => `W${x}`,
    });

    const sel = $("mo-win"), keep = sel.value;
    sel.innerHTML = wins.map((w) => `<option>${w.window}</option>`).join("");
    sel.value = wins.some((w) => w.window === keep) ? keep : wins[wins.length - 1].window;
    sel.onchange = () => inspect(m);
    inspect(m);
    reports().catch(() => {});
  }

  function inspect(m) {
    const w = m.windows.find((x) => x.window === $("mo-win").value), c = C(), bins = m.prob_bins;
    const labels = bins.slice(0, -1).map((b, i) => `${pctTick(b)}–${pctTick(bins[i + 1])}`);
    Charts.columns($("mo-dist"), {
      categories: labels, yLog: true, yFormat: (v) => `${+(v * 100).toPrecision(2)}%`, yTitle: "Share (log)", height: 280,
      series: [{ name: "Training reference", color: c.neutral, values: m.reference.prob_dist }, { name: w.window, color: c.genuine, values: w.prob_dist }],
    });
    const th = m.thresholds.wasserstein, maxW = Math.max(th, ...w.columns.map((r) => r.wasserstein_normed || 0));
    $("mo-cols").innerHTML = `<thead><tr><th>Feature</th><th>Normed Wasserstein</th><th class="num">PSI</th><th>Drifted</th></tr></thead><tbody>${w.columns.map((r) => `<tr>
      <td class="id">${esc(r.column)}</td><td><span class="bar-cell"><i style="width:${(100 * (r.wasserstein_normed || 0)) / maxW}px"></i>${fmt(r.wasserstein_normed, 3)}</span></td>
      <td class="num">${fmt(r.psi, 3)}</td><td>${r.drifted ? '<span class="out bad">yes</span>' : '<span class="muted">no</span>'}</td></tr>`).join("")}</tbody>`;
    const ra = m.reference.amount, ca = w.amount;
    $("mo-amount").textContent = `Amount mean ${fmt(ca.mean)} vs ${fmt(ra.mean)} reference (${w.amount_mean_change >= 0 ? "+" : ""}${pct(w.amount_mean_change, 0)}); `
      + `p95 ${fmt(ca.p95)} vs ${fmt(ra.p95)}.` + (w.missing_columns.length ? ` Missing values in: ${w.missing_columns.join(", ")}.` : "");
  }

  async function reports() {
    const list = await api("/monitoring/reports");
    $("mo-reports").innerHTML = list.length
      ? `<div class="reports">${list.map((r) => `<div><a href="${API}${r.url}" target="_blank" rel="noopener">${esc(r.folder)}/${esc(r.name)}</a>
          <span class="muted small"> · ${fmt(r.size_kb, 1)} KB · ${new Date(r.modified).toLocaleString()}</span></div>`).join("")}</div>`
      : `<p class="muted">None yet. Generate them from the repo root:</p><code class="cmd">python -m monitoring.drift_monitor --simulate-shift\npython -m monitoring.performance_monitor</code>`;
  }

  async function live() {
    const m = await api("/monitoring?windows=4&simulate_shift=false");
    const lv = m.live, card = $("mo-live-card");
    card.hidden = !lv;
    if (!lv) return;
    const c = C();
    $("mo-live-kpis").innerHTML = kpiHtml([
      ["Prediction PSI", fmt(lv.prediction_psi, 3), lv.prediction_psi > 0.2 ? "Above 0.2: prediction drift" : "Below the 0.2 alert", lv.prediction_psi > 0.2 ? "bad" : "good"],
      ["Amount PSI", fmt(lv.amount_psi, 3), "Transaction amounts vs test period"],
      ["Flag rate", pct(lv.flag_rate, 2), `Test period: ${pct(lv.flag_rate_ref, 2)}`],
      ["Mean fraud probability", fmt(lv.mean_fraud_probability, 4), `Test period: ${fmt(lv.mean_fraud_probability_ref, 4)}`],
    ]);
    $("mo-live-kpis").style.gridTemplateColumns = "repeat(4,minmax(0,1fr))";
    const bins = m.prob_bins, labels = bins.slice(0, -1).map((b, i) => `${pctTick(b)}–${pctTick(bins[i + 1])}`);
    Charts.columns($("mo-live-dist"), {
      categories: labels, yLog: true, yFormat: (v) => `${+(v * 100).toPrecision(2)}%`, yTitle: "Share (log)", height: 260,
      series: [{ name: "Test period", color: c.neutral, values: lv.prob_dist_ref }, { name: `Live (${num(lv.transactions)})`, color: c.genuine, values: lv.prob_dist }],
    });
  }

  async function versions() {
    const v = await api("/monitoring/versions"), d = v.deployed, info = state.info;
    $("mo-deployed").innerHTML = kpiHtml([
      ["Deployed version", `v${esc(d.model_version)}`, info ? `${info.model_type} · ${info.n_features} features` : ""],
      ["Model file", esc(d.file), `${fmt(d.size_mb, 2)} MB · sha256 ${esc(d.sha256)}`],
      ["File modified", new Date(d.modified).toLocaleDateString(), new Date(d.modified).toLocaleTimeString()],
      ["Loaded by the API", new Date(d.loaded_at).toLocaleTimeString(), new Date(d.loaded_at).toLocaleDateString()],
    ]);
    const reg = v.registry;
    if (!reg.available || !reg.versions.length) {
      $("mo-registry").innerHTML = `<p class="muted">${esc(reg.reason || "No versions registered.")}</p>
        <code class="cmd">python -m monitoring.train_mlflow --log-existing --promote   # version the current model as champion\npython -m monitoring.train_mlflow --strategy class_weights   # retrain, register as challenger</code>`;
      return;
    }
    const f = (x, dgt) => (x === null || x === undefined ? "–" : fmt(x, dgt));
    $("mo-registry").innerHTML = `<div class="table-wrap" style="max-height:none;min-height:0"><table><thead><tr><th>Version</th><th>Aliases</th><th>Strategy</th><th>Created</th>
      <th class="num">PR-AUC</th><th class="num">ROC-AUC</th><th class="num">Policy recall</th><th class="num">Policy precision</th><th class="num">Realised cost</th><th class="num">Brier</th></tr></thead>
      <tbody>${reg.versions.map((x) => `<tr><td><b>v${x.version}</b></td><td>${x.aliases.map((a) => `<span class="tag alias">${esc(a)}</span>`).join("") || "–"}</td>
      <td>${esc(x.strategy || "–")}</td><td class="muted">${new Date(x.created).toLocaleString()}</td>
      <td class="num">${f(x.metrics.pr_auc, 4)}</td><td class="num">${f(x.metrics.roc_auc, 4)}</td><td class="num">${pctOr(x.metrics.policy_recall, 1)}</td>
      <td class="num">${pctOr(x.metrics.policy_precision, 1)}</td><td class="num">${f(x.metrics.realized_cost, 0)}</td><td class="num">${f(x.metrics.brier_score, 5)}</td></tr>`).join("")}</tbody></table></div>`;
  }

  // ===================================================================== wiring
  function init() {
    const onThr = debounce(() => performance().catch(showPageError), 180);
    $("pf-thr").addEventListener("input", (e) => { threshold = +e.target.value; $("pf-thr-out").textContent = threshold.toFixed(2); onThr(); });
    const onCost = debounce(() => costs().catch(showPageError), 350);
    ["co-fp", "co-rv", "co-min", "co-review", "co-hide-block"].forEach((id) => $(id).addEventListener("input", onCost));
    $("co-reset").onclick = () => { setCostInputs(); costs().catch(showPageError); };
    $("mo-windows").onchange = $("mo-sim").onchange = () => drift().catch(showPageError);
    $("ex-txn").onchange = (e) => { explainId = e.target.value; renderLocal().catch(showPageError); };
    $("ex-open").onclick = () => explainId && openTransaction(explainId).catch(showPageError);
    document.querySelectorAll("[data-explain-random]").forEach((b) => (b.onclick = () => scoreRandom(b.dataset.explainRandom, b)));
  }
  const invalidateLive = () => { explainId = null; };

  // Settings the page is showing, so the AI insight describes the same numbers
  function insightParams(page) {
    if (page === "performance") return { threshold };
    if (page === "costs") {
      if ($("co-fp").value === "") return {};
      const p = costInputs();
      return { fp_cost: p.fp, review_cost: p.rv, min_fn_cost: p.min, use_review: p.review };
    }
    if (page === "monitoring") return { windows: +$("mo-windows").value || 4, simulate_shift: $("mo-sim").checked };
    return {};
  }

  return { init, overview, performance, costs, explain, drift, live, versions, invalidateLive, insightParams };
})();
