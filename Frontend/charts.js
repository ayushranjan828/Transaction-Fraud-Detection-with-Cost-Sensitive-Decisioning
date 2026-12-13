// Tiny SVG chart helpers (no dependencies). Every chart has a hover tooltip.
const Charts = (() => {
  const NS = "http://www.w3.org/2000/svg";
  const COLORS = { APPROVE: "#12833a", REVIEW: "#e09a00", BLOCK: "#d03535" };
  const SOFT = { APPROVE: "#cfe9d8", REVIEW: "#fde7b0", BLOCK: "#f6c9c9" };
  const tip = () => document.getElementById("tooltip");
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  function showTip(html, evt) {
    const t = tip();
    t.innerHTML = html;
    t.hidden = false;
    const pad = 14, r = t.getBoundingClientRect();
    let x = evt.clientX + pad, y = evt.clientY + pad;
    if (x + r.width > innerWidth - 8) x = evt.clientX - r.width - pad;
    if (y + r.height > innerHeight - 8) y = evt.clientY - r.height - pad;
    t.style.left = `${x}px`;
    t.style.top = `${y}px`;
  }
  const hideTip = () => { tip().hidden = true; };
  const swatch = (c) => `<i style="width:10px;height:10px;border-radius:2px;display:inline-block;background:${c}"></i>`;
  const ttRow = (label, value, color) =>
    `<div class="tt-row"><span>${color ? swatch(color) : ""}${esc(label)}</span><strong>${esc(value)}</strong></div>`;

  function el(tag, attrs = {}, parent) {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (parent) parent.appendChild(n);
    return n;
  }
  function svg(container, height) {
    container.innerHTML = "";
    const width = Math.max(container.clientWidth, 280);
    const s = el("svg", { width, height, viewBox: `0 0 ${width} ${height}`, role: "img" }, container);
    return { s, width, height };
  }
  function niceMax(v) {
    if (v <= 0) return 1;
    const p = 10 ** Math.floor(Math.log10(v));
    for (const m of [1, 1.2, 1.6, 2, 2.4, 3.2, 4, 6, 8, 10]) if (m * p >= v) return m * p;
    return 10 * p;
  }
  const compact = (n) => (Math.abs(n) >= 1e6 ? `${+(n / 1e6).toFixed(1)}M` : Math.abs(n) >= 1e4 ? `${+(n / 1e3).toFixed(1)}K` : n.toLocaleString());
  // Bar with 4px rounded data end, square at the baseline
  function topRounded(x, y, w, h, r = 4) {
    r = Math.min(r, h, w / 2);
    return `M${x},${y + h}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h}Z`;
  }
  function rightRounded(x, y, w, h, r = 4) {
    r = Math.min(r, w, h / 2);
    return `M${x},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h - r}Q${x + w},${y + h} ${x + w - r},${y + h}H${x}Z`;
  }
  function legend(container, items) {
    const d = document.createElement("div");
    d.className = "chart-legend";
    d.innerHTML = items.map(([name, color]) => `<span><i style="background:${color}"></i>${esc(name)}</span>`).join("");
    container.prepend(d);
  }

  /** Stacked vertical columns. series: [{name, color, values[]}] */
  function stacked(container, { categories, series, height = 240, yTitle = "Transactions", tickEvery = 1 }) {
    const { s, width } = svg(container, height);
    const m = { t: 10, r: 8, b: 34, l: 44 };
    const W = width - m.l - m.r, H = height - m.t - m.b;
    const totals = categories.map((_, i) => series.reduce((a, se) => a + se.values[i], 0));
    const max = niceMax(Math.max(...totals, 1));
    const y = (v) => m.t + H - (v / max) * H;
    const ax = el("g", { class: "ax" }, s);
    for (let k = 0; k <= 4; k++) {
      const v = (max / 4) * k;
      el("line", { x1: m.l, x2: m.l + W, y1: y(v), y2: y(v), class: k === 0 ? "base" : "" }, ax);
      el("text", { x: m.l - 6, y: y(v) + 4, "text-anchor": "end" }, ax).textContent = compact(Math.round(v));
    }
    const t = el("text", { x: 12, y: m.t + H / 2, transform: `rotate(-90 12 ${m.t + H / 2})`, "text-anchor": "middle" }, ax);
    t.textContent = yTitle;
    const band = W / categories.length, bw = Math.min(24, band * 0.72);
    categories.forEach((cat, i) => {
      const x = m.l + band * i + (band - bw) / 2;
      let acc = 0;
      const visible = series.filter((se) => se.values[i] > 0);
      visible.forEach((se, j) => {
        const v = se.values[i];
        const y0 = y(acc), y1 = y(acc + v);
        const gap = j > 0 ? 2 : 0;                 // 2px surface gap between stacked segments
        const h = Math.max(y0 - y1 - gap, 1);
        if (j === visible.length - 1) el("path", { d: topRounded(x, y1, bw, h), fill: se.color }, s);
        else el("rect", { x, y: y1, width: bw, height: h, fill: se.color }, s);
        acc += v;
      });
      if (i % tickEvery === 0)
        el("text", { x: x + bw / 2, y: m.t + H + 16, "text-anchor": "middle", class: "" }, ax).textContent = cat;
      const hit = el("rect", { x: m.l + band * i, y: m.t, width: band, height: H, class: "hit" }, s);
      const html = () => `<b>${esc(cat)}</b>` + series.map((se) => ttRow(se.name, se.values[i].toLocaleString(), se.color)).join("")
        + ttRow("Total", totals[i].toLocaleString());
      hit.addEventListener("mousemove", (e) => showTip(html(), e));
      hit.addEventListener("mouseleave", hideTip);
    });
    legend(container, series.map((se) => [se.name, se.color]));
  }

  /** Horizontal bars. rows: [{label, value, color, display, tip}] */
  function hbars(container, rows, { labelWidth = 170, format = (v) => v.toLocaleString(), rowH = 30 } = {}) {
    const height = rows.length * rowH + 8;
    const { s, width } = svg(container, height);
    const valueW = 90;
    const W = width - labelWidth - valueW - 8;
    const max = Math.max(...rows.map((r) => Math.abs(r.value)), 1e-9);
    el("line", { x1: labelWidth, x2: labelWidth, y1: 0, y2: height - 4, stroke: "#c2c2c2" }, s);
    rows.forEach((r, i) => {
      const yy = i * rowH + 4, bh = Math.min(18, rowH - 10);
      const lab = el("text", { x: labelWidth - 10, y: yy + rowH / 2, "text-anchor": "end", class: "bar-label", "dominant-baseline": "middle" }, s);
      const maxCh = Math.floor((labelWidth - 14) / 6.6);
      lab.textContent = r.label.length > maxCh ? r.label.slice(0, maxCh - 1) + "…" : r.label;
      const w = Math.max((Math.abs(r.value) / max) * W, r.value ? 2 : 0);
      el("path", { d: rightRounded(labelWidth, yy + (rowH - bh) / 2, w, bh), fill: r.color || "#257de0" }, s);
      const val = el("text", { x: labelWidth + w + 8, y: yy + rowH / 2, class: "bar-label", "dominant-baseline": "middle" }, s);
      val.textContent = r.display ?? format(r.value);
      const hit = el("rect", { x: 0, y: yy, width, height: rowH, class: "hit" }, s);
      hit.addEventListener("mousemove", (e) => showTip(r.tip || `<b>${esc(r.label)}</b>${esc(r.display ?? format(r.value))}`, e));
      hit.addEventListener("mouseleave", hideTip);
    });
  }

  // ---------- policy (decision boundary) maths, mirrors the backend engine ----------
  function zonesFor(amount, { fp, rv, useReview, minFn }) {
    const a = Math.max(amount, minFn);
    const lo = rv / a, hi = 1 - rv / fp;
    if (useReview && lo < hi) return { lo: Math.max(0, lo), hi: Math.min(1, hi) };
    const t = fp / (a + fp);
    return { lo: t, hi: t };
  }
  function decide(p, amount, { fp, rv, useReview, minFn }) {
    const costs = { APPROVE: p * Math.max(amount, minFn), BLOCK: (1 - p) * fp };
    if (useReview) costs.REVIEW = rv;
    const action = Object.keys(costs).reduce((a, b) => (costs[b] < costs[a] ? b : a));
    return { action, costs };
  }
  // logit probability scale: spreads out both the tiny and the near-certain probabilities
  const P_MIN = 1e-4, P_MAX = 1 - 1e-4;
  const logit = (p) => Math.log(p / (1 - p));
  const pPos = (p) => {
    const c = Math.min(Math.max(p, P_MIN), P_MAX);
    return (logit(c) - logit(P_MIN)) / (logit(P_MAX) - logit(P_MIN));
  };
  const P_TICKS = [0.0001, 0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999];
  const pctLabel = (p) => `${+(p * 100).toPrecision(3)}%`;

  /** Amount (log x) vs probability (logit y) map of the cheapest action. */
  function policyMap(container, policy, point, { height = 320 } = {}) {
    const { s, width } = svg(container, height);
    const m = { t: 10, r: 16, b: 40, l: 58 };
    const W = width - m.l - m.r, H = height - m.t - m.b;
    const A0 = 0, A1 = 4;                                     // amount 1 .. 10,000 (log10)
    const xOf = (amt) => m.l + ((Math.log10(Math.max(amt, 1)) - A0) / (A1 - A0)) * W;
    const amtOf = (x) => 10 ** (A0 + ((x - m.l) / W) * (A1 - A0));
    const yOf = (p) => m.t + H - pPos(p) * H;
    const pOf = (yy) => {
      const f = (m.t + H - yy) / H, l = logit(P_MIN) + f * (logit(P_MAX) - logit(P_MIN));
      return 1 / (1 + Math.exp(-l));
    };
    const N = 160, lo = [], hi = [];
    for (let i = 0; i <= N; i++) {
      const x = m.l + (W * i) / N, z = zonesFor(amtOf(x), policy);
      lo.push([x, yOf(z.lo)]); hi.push([x, yOf(z.hi)]);
    }
    const line = (pts) => pts.map(([x, yy]) => `${x.toFixed(1)},${yy.toFixed(1)}`).join(" L");
    const bottom = m.t + H, top = m.t;
    el("path", { d: `M${m.l},${bottom} L${line(lo)} L${m.l + W},${bottom}Z`, fill: SOFT.APPROVE }, s);
    el("path", { d: `M${line(lo)} L${line([...hi].reverse())}Z`, fill: SOFT.REVIEW }, s);
    el("path", { d: `M${m.l},${top} L${line(hi)} L${m.l + W},${top}Z`, fill: SOFT.BLOCK }, s);
    el("path", { d: `M${line(lo)}`, fill: "none", stroke: "#fff", "stroke-width": 2 }, s);
    el("path", { d: `M${line(hi)}`, fill: "none", stroke: "#fff", "stroke-width": 2 }, s);

    const ax = el("g", { class: "ax" }, s);
    for (const p of P_TICKS) {
      el("line", { x1: m.l - 4, x2: m.l, y1: yOf(p), y2: yOf(p), class: "base" }, ax);
      el("text", { x: m.l - 8, y: yOf(p) + 4, "text-anchor": "end" }, ax).textContent = pctLabel(p);
    }
    for (const a of [1, 10, 100, 1000, 10000]) {
      el("line", { x1: xOf(a), x2: xOf(a), y1: bottom, y2: bottom + 4, class: "base" }, ax);
      el("text", { x: xOf(a), y: bottom + 16, "text-anchor": "middle" }, ax).textContent = a.toLocaleString();
    }
    el("text", { x: m.l + W / 2, y: height - 4, "text-anchor": "middle" }, ax).textContent = "Transaction amount (log scale)";
    const yt = el("text", { x: 12, y: m.t + H / 2, transform: `rotate(-90 12 ${m.t + H / 2})`, "text-anchor": "middle" }, ax);
    yt.textContent = "Fraud probability";

    // Region labels, placed where each region is widest
    const lbl = (txt, amt, p) => {
      const tt = el("text", { x: xOf(amt), y: yOf(p), "text-anchor": "middle", "font-size": 13, "font-weight": 800, fill: "#16202e", opacity: 0.55 }, s);
      tt.textContent = txt;
    };
    lbl("APPROVE", 3, 0.002);
    if (policy.useReview && zonesFor(2000, policy).lo < zonesFor(2000, policy).hi) lbl("REVIEW", 1500, 0.08);
    lbl("BLOCK", 30, 0.985);

    if (point) {
      const cx = xOf(point.amount), cy = yOf(point.p);
      el("circle", { cx, cy, r: 9, fill: "none", stroke: "#16202e", "stroke-width": 1.5, opacity: 0.35 }, s);
      el("circle", { cx, cy, r: 5.5, fill: COLORS[point.decision] || "#16202e", stroke: "#fff", "stroke-width": 2 }, s);
      const tx = el("text", { x: cx + (cx > m.l + W - 140 ? -14 : 14), y: cy - 10, "text-anchor": cx > m.l + W - 140 ? "end" : "start",
        "font-size": 12, "font-weight": 700, fill: "#16202e" }, s);
      tx.textContent = "This transaction";
    }

    const cross = el("g", { opacity: 0 }, s);
    const vx = el("line", { y1: top, y2: bottom, stroke: "#16202e", "stroke-width": 1, opacity: 0.25 }, cross);
    const hy = el("line", { x1: m.l, x2: m.l + W, stroke: "#16202e", "stroke-width": 1, opacity: 0.25 }, cross);
    const hit = el("rect", { x: m.l, y: top, width: W, height: H, class: "hit" }, s);
    hit.addEventListener("mousemove", (e) => {
      const r = s.getBoundingClientRect();
      const x = e.clientX - r.left, yy = e.clientY - r.top;
      vx.setAttribute("x1", x); vx.setAttribute("x2", x); hy.setAttribute("y1", yy); hy.setAttribute("y2", yy);
      cross.setAttribute("opacity", 1);
      const amt = amtOf(x), p = pOf(yy), d = decide(p, amt, policy);
      showTip(`<b>${d.action} is cheapest</b>` + ttRow("Amount", amt.toFixed(2)) + ttRow("Fraud probability", pctLabel(p))
        + Object.entries(d.costs).map(([k, v]) => ttRow(`${k} cost`, v.toFixed(3), COLORS[k])).join(""), e);
    });
    hit.addEventListener("mouseleave", () => { cross.setAttribute("opacity", 0); hideTip(); });
    legend(container, [["Approve region", SOFT.APPROVE], ["Review region", SOFT.REVIEW], ["Block region", SOFT.BLOCK]]);
  }

  return { stacked, hbars, policyMap, zonesFor, decide, pPos, P_TICKS, pctLabel, showTip, hideTip, ttRow, COLORS };
})();
