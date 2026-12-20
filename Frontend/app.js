// Fraud detection UI - vanilla JS, talks to the FastAPI backend.
// API base: same origin for a deployed FastAPI site; localhost for local static-server development.
// Override with ?api=http://host:port
const params = new URLSearchParams(location.search);
const isLocalHost = ["localhost", "127.0.0.1"].includes(location.hostname);
const API =
  params.get("api") ||
  (location.protocol.startsWith("http") && (location.port === "8000" || !isLocalHost)
    ? ""
    : "http://localhost:8000");

const V_FEATURES = Array.from({ length: 28 }, (_, i) => `V${i + 1}`);
const ACTIONS = ["APPROVE", "REVIEW", "BLOCK"];
const $ = (id) => document.getElementById(id);
const fmt = (n, d = 2) => Number(n).toLocaleString(undefined, { minimumFractionDigits: d, maximumFractionDigits: d });
const pct = (p, d) => `${(p * 100).toFixed(d ?? (p > 0 && p < 0.001 ? 3 : p < 0.1 ? 2 : 1))}%`;
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const ICON = { APPROVE: "&#10003;", REVIEW: "&#9873;", BLOCK: "&#10005;", GENUINE: "&#10003;", SUSPICIOUS: "!", FRAUD: "&#10005;" };
const VERDICT_TEXT = { GENUINE: "Likely genuine", SUSPICIOUS: "Suspicious", FRAUD: "Likely fraud" };
const GOOD_OUTCOMES = ["Fraud blocked", "Fraud caught in review", "Correct approval"];
const BAD_OUTCOMES = ["Missed fraud", "False decline"];

const VIEWS = ["overview", "analyzer", "performance", "costs", "explain", "monitoring"];
const state = {
  view: "overview",
  sub: { analyzer: "analyze", monitoring: "drift" },   // active sub-tab per page
  info: null,          // /model-info
  policy: null,        // {fp, rv, useReview, minFn}
  current: null,       // explanation shown in the analyzer
  txns: [],            // cached /transactions for table + what-if
  sort: { key: "scored_at", asc: false },
  page: 0,
  lastCount: -1,
};

function setBusy(btn, busy, label) {
  btn.disabled = busy;
  btn.classList.toggle("busy", busy);
  const span = btn.querySelector("span");
  if (span) span.textContent = label; else btn.textContent = label;
}

function outcomeTone(o) {
  return GOOD_OUTCOMES.includes(o) ? "good" : BAD_OUTCOMES.includes(o) ? "bad" : "meh";
}

async function api(path, options = {}) {
  const res = await fetch(API + path, { headers: { "Content-Type": "application/json" }, ...options });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = Array.isArray(body.detail)
      ? body.detail.map((d) => `${d.loc.slice(1).join(".")}: ${d.msg}`).join("; ")
      : body.detail || res.statusText;
    throw new Error(detail);
  }
  return body;
}

// ======================= navigation =======================
function show(view, sub) {
  if (!VIEWS.includes(view)) view = "overview";
  state.view = view;
  if (sub && state.sub[view] && document.querySelector(`.subtabs[data-group="${view}"] [data-sub="${sub}"]`)) state.sub[view] = sub;
  document.querySelectorAll(".tabs button").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${view}`));
  for (const [group, active] of Object.entries(state.sub)) {
    document.querySelectorAll(`.subtabs[data-group="${group}"] button`).forEach((b) => b.classList.toggle("active", b.dataset.sub === active));
    document.querySelectorAll(`.subview[data-group="${group}"]`).forEach((v) => v.classList.toggle("active", v.dataset.sub === active));
  }
  const hash = state.sub[view] ? `#${view}/${state.sub[view]}` : `#${view}`;
  if (location.hash !== hash) history.replaceState(null, "", hash);
  window.scrollTo({ top: 0 });
  refreshView(true).catch(showPageError);
}

function showPageError(e) {
  console.error(e);
  const section = document.getElementById(`view-${state.view}`);
  let box = section.querySelector(":scope > .page-error");
  if (!box) {
    box = document.createElement("p");
    box.className = "error page-error";
    section.querySelector(".page-head").after(box);
  }
  box.textContent = e.message || String(e);
  box.hidden = false;
}

async function refreshView(force = false) {
  document.querySelectorAll(".page-error").forEach((b) => (b.hidden = true));
  const v = state.view, sub = state.sub[v];
  if (v === "overview") await Pages.overview();
  else if (v === "analyzer" && sub === "history") await refreshTransactions();
  else if (v === "analyzer" && state.current) renderPolicyMap("r-policy-map", state.current);
  else if (v === "performance") await Pages.performance();
  else if (v === "costs") { renderModel(); await Pages.costs(); }
  else if (v === "explain") await Pages.explain();
  else if (v === "monitoring" && sub === "drift") await Pages.drift();
  else if (v === "monitoring" && sub === "live") { await refreshDashboard(force); await Pages.live(); }
  else if (v === "monitoring" && sub === "versions") { renderModel(); await Pages.versions(); }
}

// ======================= analyzer: form =======================
function buildVGrid() {
  $("v-grid").innerHTML = V_FEATURES.map(
    (v) => `<label>${v}<input name="${v}" type="number" step="any" placeholder="0" /></label>`
  ).join("");
}

function updateHints() {
  const form = $("txn-form");
  const filled = V_FEATURES.filter((v) => form.elements[v].value.trim() !== "").length;
  $("v-count").textContent = `(${filled} of 28 filled · blank = 0)`;
  const t = Number(form.elements.Time.value);
  if (form.elements.Time.value !== "" && t >= 0) {
    const day = Math.floor(t / 86400) + 1, h = Math.floor((t % 86400) / 3600), m = Math.floor((t % 3600) / 60);
    $("time-hint").textContent = `Day ${day}, ${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")} into the stream`;
  } else {
    $("time-hint").textContent = "Seconds since the stream started";
  }
}

function fillForm(txn) {
  const form = $("txn-form");
  form.reset();
  for (const [k, v] of Object.entries(txn)) if (form.elements[k] && v !== null && v !== undefined) form.elements[k].value = v;
  form.elements.transaction_id.value = "";
  $("v-details").open = true;
  $("form-error").hidden = true;
  updateHints();
}

function parseCsvRow() {
  const raw = $("csv-row").value.trim().replace(/"/g, "");
  const vals = raw.split(/[,\t;]\s*/).filter((x) => x !== "").map(Number);
  if (![30, 31].includes(vals.length) || vals.some(Number.isNaN)) {
    showFormError(`Expected 30 or 31 numbers (Time, V1…V28, Amount[, Class]); got ${vals.length}.`);
    return;
  }
  const txn = { Time: vals[0], Amount: vals[29] };
  V_FEATURES.forEach((v, i) => (txn[v] = vals[i + 1]));
  if (vals.length === 31) txn.actual_class = vals[30];
  fillForm(txn);
}

function readForm() {
  const form = $("txn-form");
  const payload = { Time: Number(form.elements.Time.value), Amount: Number(form.elements.Amount.value) };
  const id = form.elements.transaction_id.value.trim();
  if (id) payload.transaction_id = id;
  if (form.elements.actual_class.value !== "") payload.actual_class = Number(form.elements.actual_class.value);
  for (const v of V_FEATURES) {
    const raw = form.elements[v].value.trim();
    if (raw !== "") payload[v] = Number(raw);
  }
  return payload;
}

function showFormError(msg) {
  $("form-error").textContent = msg;
  $("form-error").hidden = !msg;
}

async function onSubmit(e) {
  e.preventDefault();
  const btn = $("submit-btn");
  showFormError("");
  setBusy(btn, true, "Analyzing…");
  try {
    const result = await api("/predict", { method: "POST", body: JSON.stringify(readForm()) });
    await openTransaction(result.transaction_id, false);
    $("result").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (ex) {
    showFormError(ex.message);
  } finally {
    setBusy(btn, false, "Analyze transaction");
  }
}

async function loadSamples() {
  try {
    const samples = await api("/samples");
    $("samples").innerHTML = "";
    for (const s of samples) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = `chip ${s.label.toLowerCase()}`;
      b.textContent = s.name;
      b.title = `Real ${s.label.toLowerCase()} transaction from the test period (Amount ${s.transaction.Amount})`;
      b.onclick = () => fillForm({ ...s.transaction, actual_class: s.label === "Fraud" ? 1 : 0 });
      $("samples").appendChild(b);
    }
  } catch { /* samples are optional */ }
}

async function loadRandom(label) {
  try {
    const s = await api(`/samples/random?label=${label}`);
    fillForm(s.transaction);
  } catch (ex) {
    showFormError(ex.message);
  }
}

// ======================= analyzer: result =======================
async function openTransaction(id, switchView = true) {
  const exp = await api(`/explain/${encodeURIComponent(id)}?top_n=12`);
  state.current = exp;
  if (switchView) show("analyzer", "analyze");
  renderResult(exp);
}

function renderResult(exp) {
  $("result-empty").hidden = true;
  $("result").hidden = false;
  const basis = exp.decision_basis;

  // Verdict card
  const card = $("verdict-card");
  card.className = `card verdict-card ${exp.verdict}`;
  $("v-icon").innerHTML = ICON[exp.verdict];
  $("v-title").textContent = VERDICT_TEXT[exp.verdict];
  const bands = state.info?.verdict_bands || { FRAUD: 0.5, SUSPICIOUS: 0.1 };
  $("v-sub").textContent = `Genuine below ${pct(bands.SUSPICIOUS, 0)}, suspicious up to ${pct(bands.FRAUD, 0)}, fraud above.`;
  const badge = $("v-action");
  badge.className = `action-badge ${exp.decision}`;
  badge.innerHTML = `${ICON[exp.decision]} ${exp.decision}`;
  $("v-margin").textContent = basis.runner_up ? `${fmt(basis.margin, 4)} cheaper than ${basis.runner_up}` : "";
  const R = 40, C = 2 * Math.PI * R, shown = Math.min(Math.max(exp.fraud_probability, 0.012), 1);
  $("v-gauge").innerHTML = `
    <svg viewBox="0 0 96 96" aria-hidden="true">
      <circle class="track" cx="48" cy="48" r="${R}" fill="none" stroke-width="8"/>
      <circle class="arc" cx="48" cy="48" r="${R}" fill="none" stroke-width="8" stroke-linecap="round"
        stroke-dasharray="${C}" stroke-dashoffset="${C}"/>
    </svg>
    <div class="val"><b>${pct(exp.fraud_probability, exp.fraud_probability >= 0.995 || exp.fraud_probability < 0.001 ? 2 : 1)}</b><small>fraud risk</small></div>`;
  requestAnimationFrame(() => requestAnimationFrame(() => {
    const arc = $("v-gauge").querySelector(".arc");
    if (arc) arc.style.strokeDashoffset = C * (1 - shown);
  }));
  $("v-prob").textContent = exp.risk_level.charAt(0) + exp.risk_level.slice(1).toLowerCase();
  $("v-prob").title = `Fraud probability ${pct(exp.fraud_probability)}`;
  $("v-amount").textContent = fmt(exp.amount);
  $("v-cost").textContent = fmt(exp.expected_costs[exp.decision], 4);
  $("v-id").textContent = exp.transaction_id;
  $("v-id").title = exp.transaction_id;

  const out = $("v-outcome");
  if (exp.outcome) {
    const tone = outcomeTone(exp.outcome), good = tone === "good", bad = tone === "bad";
    out.className = `outcome ${tone}`;
    out.innerHTML = `${good ? "&#10003;" : bad ? "&#10005;" : "!"} Known outcome: ${exp.actual_class ? "Fraud" : "Genuine"} → <b>${esc(exp.outcome)}</b>`;
    out.hidden = false;
  } else out.hidden = true;

  const nDef = exp.defaulted_features.length;
  $("v-defaulted").hidden = nDef === 0;
  $("v-defaulted").textContent = nDef
    ? `${nDef} of 28 PCA features were blank and treated as 0. Real card transactions carry all 28, so treat this score as indicative.`
    : "";

  // Why this action
  $("r-summary").textContent = exp.summary;
  renderZoneStrip(exp);
  const costs = exp.expected_costs;
  const max = Math.max(...Object.values(costs), 1e-9);
  const formula = {
    APPROVE: `${pct(exp.fraud_probability)} × ${fmt(exp.amount)}`,
    BLOCK: `${pct(1 - exp.fraud_probability)} × ${fmt(state.policy?.fp ?? 10)}`,
    REVIEW: "flat review cost",
  };
  $("r-costs").innerHTML = ACTIONS.filter((a) => a in costs)
    .map((a) => `
      <div class="cost-row ${a} ${a === exp.decision ? "chosen" : ""}" title="${esc(formula[a])}">
        <span><span class="action-tag ${a}">${ICON[a]} ${a}</span></span>
        <div class="track"><div class="fill" style="width:${(costs[a] / max) * 100}%"></div></div>
        <span class="num">${fmt(costs[a], 4)}</span>
      </div>`).join("");
  $("r-reasons").innerHTML = basis.reasons.map((r) => `<li>${esc(r)}</li>`).join("");

  // SHAP factors
  $("r-factors").innerHTML = factorsHtml(exp.factors);

  // Context
  const c = exp.context;
  const ctx = [
    [`${fmt(c.Amount_ratio_1h, 2)}×`, "Amount vs last-hour average", `Last-hour average: ${fmt(c.Amount_mean_1h)}`],
    [fmt(c.Txn_count_10min, 0), "Transactions in prior 10 min", `${fmt(c.Txn_count_1min, 0)} in the prior minute`],
    [fmt(c.Secs_since_prev, 0) + " s", "Since previous transaction", "0 when this is the first one"],
    [fmt(c.TopV_sum, 2), "Top fraud-signal sum", "V10+V12+V14+V17; strongly negative is typical of fraud"],
  ];
  $("r-context").innerHTML = ctx.map(([v, l, t]) => `<div class="ctx" title="${esc(t)}"><strong>${v}</strong><span>${l}</span></div>`).join("");

  renderPolicyMap("r-policy-map", exp);
  AI.onResult(exp);
}

function factorsHtml(factors) {
  const maxAbs = Math.max(...factors.map((f) => Math.abs(f.contribution)), 1e-9);
  return factors.map((f) => {
    const w = (Math.abs(f.contribution) / maxAbs) * 40;
    const up = f.contribution > 0;
    const val = `${up ? "+" : "−"}${Math.abs(f.contribution).toFixed(2)}`;
    return `
      <div class="factor" title="${esc(f.feature)} = ${f.value} · SHAP ${f.contribution.toFixed(4)} (${f.effect})">
        <span class="name"><span>${esc(f.description)}</span><small>${esc(f.feature)} = ${fmt(f.value, 3)}</small></span>
        <div class="diverge">
          <div class="seg ${up ? "up" : "down"}" style="width:${w}%"></div>
          <span class="val" style="${up ? "left" : "right"}:calc(50% + ${w}% + 6px)">${val}</span>
        </div>
      </div>`;
  }).join("");
}

function renderZoneStrip(exp) {
  const zones = exp.decision_basis.zones;
  const pos = (p) => Charts.pPos(p) * 100;
  $("zone-strip").innerHTML = zones.map((z) => {
    const w = pos(z.p_to) - pos(z.p_from);
    return `<div class="zone ${z.action}" style="width:${w}%" title="${z.action}: ${pct(z.p_from)} – ${pct(z.p_to)}">${w > 9 ? `${ICON[z.action]} ${z.action}` : ""}</div>`;
  }).join("") + (() => {
    const x = pos(exp.fraud_probability), edge = x > 92 ? "edge-r" : x < 8 ? "edge-l" : "";
    return `<div class="marker ${edge}" style="left:${x}%"><span>${pct(exp.fraud_probability)}</span></div>`;
  })();
  $("zone-axis").innerHTML = Charts.P_TICKS.map((p) => `<span style="left:${pos(p)}%">${Charts.pctLabel(p)}</span>`).join("");
  $("zone-text").textContent = `For an amount of ${fmt(exp.amount)}: ` + zones.map((z, i) =>
    i === 0 ? `${z.action} below ${pct(z.p_to)}` : i === zones.length - 1 ? `${z.action} from ${pct(z.p_from)}` : `${z.action} from ${pct(z.p_from)} to ${pct(z.p_to)}`
  ).join(", ") + ". Scale is logit, so very small and very large probabilities both stay visible.";
}

function renderPolicyMap(id, exp) {
  if (!state.policy || !$(id).offsetParent) return;
  Charts.policyMap($(id), state.policy, exp ? { amount: exp.amount, p: exp.fraud_probability, decision: exp.decision } : null);
}

// ======================= dashboard =======================
async function refreshDashboard(force = false) {
  const [a, m] = await Promise.all([api("/analytics"), api("/metrics")]);
  if (!force && a.count === state.lastCount) return;
  state.lastCount = a.count;
  $("dash-empty").hidden = a.count > 0;
  $("dash").hidden = a.count === 0;
  if (!a.count) return;
  state.txns = await api("/transactions?limit=10000");
  $("dash-scope").textContent = `${a.count.toLocaleString()} transactions scored in this session · updates live.`;

  const flagged = a.decisions.REVIEW + a.decisions.BLOCK;
  const s = a.strategies, saved = s["Approve everything"] - s["Cost-sensitive engine"];
  const kpis = [
    ["Transactions scored", a.count.toLocaleString(), `${a.verdicts.GENUINE.toLocaleString()} look genuine`],
    ["Flagged for action", flagged.toLocaleString(), `${pct(flagged / a.count, 1)} · ${a.decisions.BLOCK} blocked, ${a.decisions.REVIEW} reviewed`],
    ["Fraud verdicts", a.verdicts.FRAUD.toLocaleString(), `+${a.verdicts.SUSPICIOUS} suspicious`, "bad"],
    ["Amount blocked", fmt(a.amounts.BLOCK), `+${fmt(a.amounts.REVIEW)} sent to review`],
    ["Expected cost saved", fmt(saved), s["Approve everything"] ? `${pct(saved / s["Approve everything"], 1)} less than approving all` : "", "accent"],
    ["Average latency", `${fmt(m.latency_ms.avg, 1)} ms`, `p95 ${fmt(m.latency_ms.p95, 1)} ms`],
  ];
  $("kpis").innerHTML = kpiHtml(kpis);

  const share = (act) => a.decisions[act] / a.count;
  $("c-mix").innerHTML = `
    <div class="mixbar">${ACTIONS.filter((act) => a.decisions[act] > 0).map((act) =>
      `<i class="${act}" style="flex:${a.decisions[act]}" data-act="${act}"></i>`).join("")}</div>
    <div class="mixrows">${ACTIONS.map((act) => `
      <div class="mixrow">
        <span><span class="action-tag ${act}">${ICON[act]} ${act}</span></span>
        <span class="n">${a.decisions[act].toLocaleString()}<small>${pct(share(act), 1)}</small></span>
        <span class="amt">${fmt(a.amounts[act])}<small>amount</small></span>
      </div>`).join("")}</div>`;
  $("c-mix").querySelectorAll(".mixbar i").forEach((seg) => {
    const act = seg.dataset.act;
    seg.addEventListener("mousemove", (e) => Charts.showTip(`<b>${act}</b>${Charts.ttRow("Transactions", a.decisions[act].toLocaleString(), Charts.COLORS[act])}${Charts.ttRow("Share", pct(share(act), 1))}${Charts.ttRow("Amount", fmt(a.amounts[act]))}`, e));
    seg.addEventListener("mouseleave", Charts.hideTip);
  });

  const strat = Object.entries(s).sort((x, y) => x[1] - y[1]);
  Charts.hbars($("c-strategy"), strat.map(([k, v]) => ({
    label: k, value: v, display: fmt(v), color: k === "Cost-sensitive engine" ? Charts.css("--accent") : Charts.css("--neutral-bar"),
    tip: `<b>${esc(k)}</b>${Charts.ttRow("Total expected cost", fmt(v))}${Charts.ttRow("vs engine", (v - s["Cost-sensitive engine"] >= 0 ? "+" : "") + fmt(v - s["Cost-sensitive engine"]))}`,
  })), { labelWidth: 250 });

  renderGroundTruth(a.ground_truth);

  const series = (hist) => ACTIONS.map((act) => ({ name: act, color: Charts.COLORS[act], values: hist[act] }));
  const pb = a.prob_bins.map((b) => Charts.pctLabel(b));
  const probCats = pb.slice(0, -1).map((b, i) => (i === 0 ? `<${pb[1]}` : i === pb.length - 2 ? `≥${b}` : `${b}–${pb[i + 1]}`));
  Charts.stacked($("c-prob"), { categories: probCats, series: series(a.prob_hist) });
  const ab = a.amount_bands, k = (v) => (v >= 1000 ? `${v / 1000}K` : v);
  const amtCats = ab.slice(0, -1).map((b, i) => (ab[i + 1] === null ? `≥${k(b)}` : `${k(b)}–${k(ab[i + 1])}`));
  Charts.stacked($("c-amount"), { categories: amtCats, series: series(a.amount_hist) });
  Charts.stacked($("c-hourly"), { categories: Array.from({ length: 24 }, (_, h) => String(h).padStart(2, "0")), series: series(a.hourly), height: 220 });

  Charts.hbars($("c-drivers"), a.top_drivers.map((d) => ({
    label: d.description, value: d.mean_abs, display: d.mean_abs.toFixed(3), color: Charts.css("--lower"),
    tip: `<b>${esc(d.description)}</b>${Charts.ttRow("Feature", d.feature)}${Charts.ttRow("Mean |SHAP|", d.mean_abs.toFixed(4))}${Charts.ttRow("Avg push on flagged txns", (d.flagged_mean >= 0 ? "+" : "") + d.flagged_mean.toFixed(3))}`,
  })), { labelWidth: 230, rowH: 26 });

  $("c-alerts").innerHTML = `<div class="alerts">${a.top_alerts.map((t) => `
    <div class="alert" data-id="${esc(t.transaction_id)}">
      <span class="id"><span class="mono">${esc(t.transaction_id)}</span>${t.outcome ? `<small>${esc(t.outcome)}</small>` : ""}</span>
      <span class="num muted">${fmt(t.amount)}</span>
      <span class="num prob">${pct(t.fraud_probability)}</span>
      <span class="action-tag ${t.decision}">${ICON[t.decision]} ${t.decision}</span>
    </div>`).join("")}</div>`;
  $("c-alerts").querySelectorAll(".alert").forEach((d) => (d.onclick = () => openTransaction(d.dataset.id)));

}

function renderGroundTruth(gt) {
  $("gt-card").hidden = !gt;
  if (!gt) return;
  $("gt-scope").textContent = `${gt.labelled.toLocaleString()} transactions with a known outcome (${gt.frauds} frauds)`;
  const k = [
    ["Fraud caught", gt.fraud_catch_rate != null ? pct(gt.fraud_catch_rate, 1) : "–", "Blocked or sent to review"],
    ["Fraud value caught", gt.fraud_amount_caught_rate != null ? pct(gt.fraud_amount_caught_rate, 1) : "–", "Share of fraud amount stopped"],
    ["False declines", gt.false_decline_rate != null ? pct(gt.false_decline_rate, 2) : "–", "Genuine customers blocked"],
    ["Flag precision", pct(gt.precision_flagged, 1), "Flagged transactions that were fraud"],
    ["Realized cost", fmt(gt.realized_cost), `vs ${fmt(gt.realized_cost_if_approve_all)} approving all`],
    ["Realized savings", fmt(gt.realized_savings), `Review rate ${pct(gt.review_rate, 1)}`],
  ];
  k[0][3] = "good"; k[2][3] = gt.false_decline_rate > 0.01 ? "bad" : "good"; k[5][3] = "accent";
  $("gt-kpis").innerHTML = kpiHtml(k);
  $("gt-matrix").innerHTML = policyMatrixHtml(gt.matrix);
}

/** Actual class (Fraud / Genuine) x action table, toned by whether the outcome is good. */
function policyMatrixHtml(matrix) {
  const tone = { Fraud: { APPROVE: "bad", REVIEW: "good", BLOCK: "good" }, Genuine: { APPROVE: "good", REVIEW: "meh", BLOCK: "bad" } };
  const name = { Fraud: { APPROVE: "Missed", REVIEW: "Caught", BLOCK: "Blocked" }, Genuine: { APPROVE: "Correct", REVIEW: "Extra review", BLOCK: "False decline" } };
  return `<table class="matrix"><thead><tr><th></th>${ACTIONS.map((a) => `<th><span class="action-tag ${a}">${ICON[a]} ${a}</span></th>`).join("")}</tr></thead>
    <tbody>${["Fraud", "Genuine"].map((row) => `<tr><th class="rowh">Actual ${row.toLowerCase()}</th>${ACTIONS.map((a) =>
      `<td class="${tone[row][a]}"><b>${matrix[row][a].toLocaleString()}</b><small>${name[row][a]}</small></td>`).join("")}</tr>`).join("")}</tbody></table>`;
}

function kpiHtml(items) {
  return items.map(([l, v, h, tone]) =>
    `<div class="kpi ${tone || ""}"><span class="label">${l}</span><span class="value">${v}</span><span class="hint muted" title="${esc(h)}">${h}</span></div>`).join("");
}

async function runReplay(e) {
  e.preventDefault();
  const f = e.target, btn = $("replay-btn"), msg = $("replay-msg");
  setBusy(btn, true, "Replaying…");
  msg.hidden = true;
  const t0 = performance.now();
  try {
    const r = await api("/simulate", { method: "POST", body: JSON.stringify({ n: +f.n.value, fraud_share: +f.fraud_share.value }) });
    msg.className = "error muted";
    msg.textContent = `Replayed ${r.scored.toLocaleString()} real test-period transactions (${r.frauds} known frauds) in ${((performance.now() - t0) / 1000).toFixed(1)} s: ${r.decisions.APPROVE} approved, ${r.decisions.REVIEW} reviewed, ${r.decisions.BLOCK} blocked.`;
    msg.hidden = false;
    Pages.invalidateLive();
    await refreshDashboard(true);
    await Pages.live();
  } catch (ex) {
    msg.className = "error";
    msg.textContent = ex.message;
    msg.hidden = false;
  } finally {
    setBusy(btn, false, "Run replay");
  }
}

async function resetAll() {
  if (!confirm("Clear all scored transactions, rolling-feature history and metrics?")) return;
  await api("/reset", { method: "POST" });
  state.current = null;
  state.txns = [];
  state.lastCount = -1;
  $("result").hidden = true;
  $("result-empty").hidden = false;
  $("replay-msg").hidden = true;
  Pages.invalidateLive();
  await refreshView(true);
}

// ======================= transactions =======================
async function refreshTransactions() {
  state.txns = await api("/transactions?limit=10000");
  const outcomes = [...new Set(state.txns.map((t) => t.outcome).filter(Boolean))].sort();
  const sel = $("tx-outcome"), cur = sel.value;
  sel.innerHTML = `<option value="">All outcomes</option>` + outcomes.map((o) => `<option>${esc(o)}</option>`).join("");
  sel.value = outcomes.includes(cur) ? cur : "";
  renderTable();
}

function filteredTxns() {
  const q = $("tx-search").value.trim().toLowerCase();
  const d = $("tx-decision").value, v = $("tx-verdict").value, o = $("tx-outcome").value;
  const { key, asc } = state.sort;
  return state.txns
    .filter((t) => (!q || t.transaction_id.toLowerCase().includes(q)) && (!d || t.decision === d) && (!v || t.verdict === v) && (!o || t.outcome === o))
    .sort((a, b) => {
      const x = a[key] ?? "", y = b[key] ?? "";
      return (x < y ? -1 : x > y ? 1 : 0) * (asc ? 1 : -1);
    });
}

function renderTable() {
  const rows = filteredTxns(), per = 50;
  const pages = Math.max(1, Math.ceil(rows.length / per));
  state.page = Math.min(state.page, pages - 1);
  $("tx-count").textContent = rows.length === state.txns.length ? state.txns.length.toLocaleString() : `${rows.length.toLocaleString()} of ${state.txns.length.toLocaleString()}`;
  $("tx-page").textContent = `Page ${state.page + 1} of ${pages}`;
  $("tx-prev").disabled = state.page === 0;
  $("tx-next").disabled = state.page >= pages - 1;
  document.querySelectorAll("th[data-sort]").forEach((th) => {
    th.classList.toggle("sorted", th.dataset.sort === state.sort.key);
    th.classList.toggle("asc", th.dataset.sort === state.sort.key && state.sort.asc);
  });
  const slice = rows.slice(state.page * per, state.page * per + per);
  $("tx-body").innerHTML = slice.length ? slice.map((t) => `
    <tr data-id="${esc(t.transaction_id)}">
      <td class="id">${esc(t.transaction_id)}</td>
      <td class="num muted">${fmt(t.time, 0)}</td>
      <td class="num">${fmt(t.amount)}</td>
      <td class="num prob ${t.verdict === "FRAUD" ? "hi" : t.verdict === "SUSPICIOUS" ? "mid" : ""}">${pct(t.fraud_probability)}</td>
      <td><span class="verdict-tag ${t.verdict}">${VERDICT_TEXT[t.verdict]}</span></td>
      <td><span class="action-tag ${t.decision}">${ICON[t.decision]} ${t.decision}</span></td>
      <td class="num">${fmt(t.expected_cost, 4)}</td>
      <td>${t.outcome ? `<span class="out ${outcomeTone(t.outcome)}">${esc(t.outcome)}</span>` : `<span class="muted">–</span>`}</td>
      <td><span class="src">${esc(t.source)}</span></td>
      <td class="num muted">${fmt(t.latency_ms, 1)} ms</td>
    </tr>`).join("") : `<tr><td colspan="10" class="muted" style="text-align:center;padding:40px">No transactions match these filters.</td></tr>`;
  $("tx-body").querySelectorAll("tr[data-id]").forEach((tr) => (tr.onclick = () => openTransaction(tr.dataset.id).catch((e) => alert(e.message))));
}

function exportCsv() {
  const cols = ["transaction_id", "time", "amount", "fraud_probability", "verdict", "decision", "expected_cost", "actual_class", "outcome", "source", "latency_ms", "scored_at"];
  const q = (v) => (v === null || v === undefined ? "" : /[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : v);
  const csv = [cols.join(","), ...filteredTxns().map((t) => cols.map((c) => q(t[c])).join(","))].join("\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  a.download = "scored_transactions.csv";
  a.click();
  URL.revokeObjectURL(a.href);
}

// ======================= model =======================
function renderModel() {
  const info = state.info;
  if (!info) return;
  const e = info.decision_engine, h = info.hyperparameters;
  $("verdict-bands").textContent = `genuine below ${pct(info.verdict_bands.SUSPICIOUS, 0)}, suspicious from ${pct(info.verdict_bands.SUSPICIOUS, 0)} to ${pct(info.verdict_bands.FRAUD, 0)}, fraud from ${pct(info.verdict_bands.FRAUD, 0)}`;
  $("f-fp").textContent = fmt(e.fp_cost);
  $("f-rv").textContent = fmt(e.review_cost);
  $("f-review-row").hidden = !e.use_review;
  const items = [
    ["Model", `${info.model_type} v${info.model_version}`],
    ["Features", `${info.n_features} (28 PCA + 18 engineered)`],
    ["Trees / depth / learning rate", `${h.n_estimators} / ${h.max_depth} / ${h.learning_rate}`],
    ["Class weight (scale_pos_weight)", h.scale_pos_weight ?? "–"],
    ["Cost of a false decline", fmt(e.fp_cost)],
    ["Cost of a manual review", e.use_review ? fmt(e.review_cost) : "review disabled"],
    ["Cost of a missed fraud", `Transaction amount (min ${fmt(e.min_fn_cost)})`],
    ["Explainability", info.explainability],
    ["Rolling history held", `${info.history_size.toLocaleString()} transactions`],
    ["Replay dataset", info.dataset_available ? "Available (test period)" : "Not found"],
    ["Loaded at", new Date(info.loaded_at).toLocaleString()],
  ];
  $("model-info").innerHTML = items.map(([k, v]) => `<dl><dt>${k}</dt><dd>${esc(v)}</dd></dl>`).join("");
  renderPolicyMap("m-policy-map", null);
}

async function loadModelInfo() {
  state.info = await api("/model-info");
  const e = state.info.decision_engine;
  state.policy = { fp: e.fp_cost, rv: e.review_cost, useReview: e.use_review, minFn: e.min_fn_cost };
  $("random-samples").hidden = !state.info.dataset_available;
  $("replay-form").querySelector("button.primary").disabled = !state.info.dataset_available;
  if (!state.info.dataset_available) $("replay-btn").title = "Dataset/creditcard.csv not found on the server";
}

// ======================= theme =======================
function applyThemeLabel() {
  $("theme-label").textContent = document.documentElement.dataset.theme === "dark" ? "Light mode" : "Dark mode";
}
function toggleTheme() {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  localStorage.setItem("theme", next);
  applyThemeLabel();
  // charts read their colours from CSS variables at draw time, so redraw
  if (state.view === "analyzer" && state.current) renderResult(state.current);
  refreshView(true).catch(() => {});
}

// ======================= health & init =======================
async function checkHealth() {
  try {
    const h = await api("/health");
    $("status-dot").className = "dot ok";
    $("status-text").textContent = `API online · model v${h.model_version}`;
    return true;
  } catch {
    $("status-dot").className = "dot down";
    $("status-text").textContent = `API offline (${API || location.origin})`;
    return false;
  }
}

async function init() {
  buildVGrid();
  applyThemeLabel();
  $("theme-toggle").onclick = toggleTheme;
  $("txn-form").addEventListener("submit", onSubmit);
  $("txn-form").addEventListener("input", updateHints);
  $("clear-btn").onclick = () => { $("txn-form").reset(); showFormError(""); updateHints(); };
  $("csv-btn").onclick = parseCsvRow;
  $("csv-row").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); parseCsvRow(); } });
  document.querySelectorAll("[data-random]").forEach((b) => (b.onclick = () => loadRandom(b.dataset.random)));
  document.querySelectorAll(".tabs button").forEach((b) => (b.onclick = () => show(b.dataset.view)));
  document.querySelectorAll(".subtabs button").forEach((b) => (b.onclick = () => show(b.closest(".subtabs").dataset.group, b.dataset.sub)));
  Pages.init();
  $("replay-form").addEventListener("submit", runReplay);
  $("reset-btn").onclick = () => resetAll().catch((e) => alert(e.message));
  ["tx-search", "tx-decision", "tx-verdict", "tx-outcome"].forEach((id) => $(id).addEventListener("input", () => { state.page = 0; renderTable(); }));
  document.querySelectorAll("th[data-sort]").forEach((th) => (th.onclick = () => {
    const key = th.dataset.sort;
    state.sort = { key, asc: state.sort.key === key ? !state.sort.asc : false };
    renderTable();
  }));
  $("tx-prev").onclick = () => { state.page--; renderTable(); };
  $("tx-next").onclick = () => { state.page++; renderTable(); };
  $("tx-export").onclick = exportCsv;
  let resizeTimer;
  addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(() => refreshView(true).catch(() => {}), 200); });
  updateHints();

  if (await checkHealth()) {
    await Promise.all([loadSamples(), loadModelInfo(), AI.init()]);
  }
  const [initial, initialSub] = location.hash.slice(1).split("/");
  show(initial, initialSub);
  if (params.get("txn")) openTransaction(params.get("txn")).catch((e) => showFormError(e.message));   // deep link

  setInterval(async () => {
    if (!(await checkHealth())) return;
    if (!state.info) await loadModelInfo();
    if (state.view === "monitoring" && state.sub.monitoring === "live") refreshDashboard().catch(() => {});
  }, 5000);
}

init();
