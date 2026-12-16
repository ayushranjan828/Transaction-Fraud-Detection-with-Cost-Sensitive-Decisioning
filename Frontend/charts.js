// Tiny SVG chart helpers (no dependencies). Every chart has a hover tooltip.
const Charts = (() => {
  const NS = "http://www.w3.org/2000/svg";
  // Colours come from CSS custom properties so charts follow the light/dark theme
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const COLORS = { get APPROVE() { return css("--approve"); }, get REVIEW() { return css("--review"); }, get BLOCK() { return css("--block"); } };
  const SOFT = { get APPROVE() { return css("--approve-tint"); }, get REVIEW() { return css("--review-tint"); }, get BLOCK() { return css("--block-tint"); } };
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
    const band = W / categories.length, bw = Math.min(28, band * 0.62);
    // thin out x labels so they never collide (~6.4px per character at 11px)
    const longest = Math.max(...categories.map((c) => String(c).length));
    tickEvery = Math.max(tickEvery, Math.ceil((longest * 6.4 + 8) / band));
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
    el("line", { x1: labelWidth, x2: labelWidth, y1: 0, y2: height - 4, stroke: css("--axis") }, s);
    rows.forEach((r, i) => {
      const yy = i * rowH + 4, bh = Math.min(18, rowH - 10);
      const lab = el("text", { x: labelWidth - 10, y: yy + rowH / 2, "text-anchor": "end", class: "bar-label", "dominant-baseline": "middle" }, s);
      const maxCh = Math.floor((labelWidth - 14) / 6.6);
      lab.textContent = r.label.length > maxCh ? r.label.slice(0, maxCh - 1) + "…" : r.label;
      const w = Math.max((Math.abs(r.value) / max) * W, r.value ? 2 : 0);
      el("path", { d: rightRounded(labelWidth, yy + (rowH - bh) / 2, w, bh), fill: r.color || css("--lower") }, s);
      const val = el("text", { x: labelWidth + w + 8, y: yy + rowH / 2, class: "bar-value", "dominant-baseline": "middle" }, s);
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
    const m = { t: 22, r: 16, b: 40, l: 58 };
    const ink = css("--ink"), surface = css("--surface");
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
    el("path", { d: `M${line(lo)}`, fill: "none", stroke: surface, "stroke-width": 2 }, s);
    el("path", { d: `M${line(hi)}`, fill: "none", stroke: surface, "stroke-width": 2 }, s);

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
      const tt = el("text", { x: xOf(amt), y: yOf(p), "text-anchor": "middle", "font-size": 12, "font-weight": 700, "letter-spacing": "0.08em", fill: ink, opacity: 0.5 }, s);
      tt.textContent = txt;
    };
    lbl("APPROVE", 3, 0.002);
    if (policy.useReview && zonesFor(2000, policy).lo < zonesFor(2000, policy).hi) lbl("REVIEW", 1500, 0.08);
    lbl("BLOCK", 30, 0.985);

    if (point) {
      const cx = xOf(point.amount), cy = yOf(point.p);
      el("circle", { cx, cy, r: 11, fill: "none", stroke: ink, "stroke-width": 1.5, opacity: 0.3 }, s);
      el("circle", { cx, cy, r: 6, fill: COLORS[point.decision] || ink, stroke: surface, "stroke-width": 2 }, s);
      const right = cx > m.l + W - 140, nearTop = cy < m.t + 24;
      const tx = el("text", { x: cx + (right ? -16 : 16), y: nearTop ? cy + 18 : cy - 10, "text-anchor": right ? "end" : "start",
        "font-size": 12, "font-weight": 700, fill: ink, "paint-order": "stroke", stroke: surface, "stroke-width": 3 }, s);
      tx.textContent = "This transaction";
    }

    const cross = el("g", { opacity: 0 }, s);
    const vx = el("line", { y1: top, y2: bottom, stroke: ink, "stroke-width": 1, opacity: 0.3, "stroke-dasharray": "3 3" }, cross);
    const hy = el("line", { x1: m.l, x2: m.l + W, stroke: ink, "stroke-width": 1, opacity: 0.3, "stroke-dasharray": "3 3" }, cross);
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

  // =====================================================================
  // Generic charts for the evaluation pages
  // =====================================================================
  const SERIES = { get s1() { return css("--s1"); }, get s2() { return css("--s2"); }, get s3() { return css("--s3"); } };

  function hexRgb(h) {
    h = h.replace("#", "");
    if (h.length === 3) h = h.split("").map((c) => c + c).join("");
    return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16));
  }
  /** Sequential one-hue ramp (light -> dark blue in light mode; recedes to the surface in dark mode). */
  function seq(t) {
    t = Math.min(Math.max(Number.isFinite(t) ? t : 0, 0), 1);
    const stops = ["--seq-0", "--seq-1", "--seq-2"].map((v) => hexRgb(css(v)));
    const [a, b, f] = t < 0.5 ? [stops[0], stops[1], t * 2] : [stops[1], stops[2], (t - 0.5) * 2];
    return `rgb(${a.map((c, i) => Math.round(c + (b[i] - c) * f)).join(",")})`;
  }
  // label ink on a ramp cell: the dark end is dark in light mode and light in dark mode
  const seqInk = (t) => (t > 0.55 ? (document.documentElement.dataset.theme === "dark" ? "#0b0b0b" : "#ffffff") : css("--ink"));

  function scale(domain, range, log) {
    const tr = (v) => (log ? Math.log10(v) : v);
    const d0 = tr(domain[0]), d1 = tr(domain[1]);
    const f = (v) => range[0] + ((tr(v) - d0) / (d1 - d0 || 1)) * (range[1] - range[0]);
    f.inv = (px) => {
      const v = d0 + ((px - range[0]) / (range[1] - range[0])) * (d1 - d0);
      return log ? 10 ** v : v;
    };
    return f;
  }
  function ticks(domain, log, n = 5) {
    if (log) {
      const a = Math.ceil(Math.log10(domain[0]) - 1e-9), b = Math.floor(Math.log10(domain[1]) + 1e-9);
      const step = Math.max(1, Math.ceil((b - a + 1) / 7)), out = [];
      for (let e = a; e <= b; e += step) out.push(10 ** e);
      return out;
    }
    const span = domain[1] - domain[0] || 1, p = 10 ** Math.floor(Math.log10(span / n));
    const step = [1, 2, 2.5, 5, 10].map((k) => k * p).find((st) => span / st <= n + 0.5) || 10 * p;
    const out = [];
    for (let v = Math.ceil(domain[0] / step - 1e-9) * step; v <= domain[1] + step * 1e-6; v += step) out.push(+v.toPrecision(12));
    return out;
  }
  const finite = (v) => v !== null && v !== undefined && Number.isFinite(v);

  function frame(container, height, m) {
    const { s, width } = svg(container, height);
    return { s, width, W: width - m.l - m.r, H: height - m.t - m.b };
  }
  function axes(s, { m, W, H, X, Y, xd, yd, xLog, yLog, xFormat, yFormat, xTitle, yTitle, xTicks, yTicks, width, height }) {
    const ax = el("g", { class: "ax" }, s);
    for (const v of yTicks || ticks(yd, yLog)) {
      if (v < Math.min(...yd) - 1e-12 || v > Math.max(...yd) + 1e-12) continue;
      el("line", { x1: m.l, x2: m.l + W, y1: Y(v), y2: Y(v) }, ax);
      el("text", { x: m.l - 6, y: Y(v) + 4, "text-anchor": "end" }, ax).textContent = yFormat(v);
    }
    el("line", { x1: m.l, x2: m.l + W, y1: m.t + H, y2: m.t + H, class: "base" }, ax);
    if (X) {
      const xt = xTicks || ticks(xd, xLog, Math.max(3, Math.floor(W / 80)));
      for (const v of xt) {
        if (v < xd[0] - 1e-12 || v > xd[1] + 1e-12) continue;
        el("line", { x1: X(v), x2: X(v), y1: m.t + H, y2: m.t + H + 4, class: "base" }, ax);
        el("text", { x: X(v), y: m.t + H + 16, "text-anchor": "middle" }, ax).textContent = xFormat(v);
      }
    }
    if (xTitle) el("text", { x: m.l + W / 2, y: height - 4, "text-anchor": "middle" }, ax).textContent = xTitle;
    if (yTitle) {
      const t = el("text", { x: 12, y: m.t + H / 2, transform: `rotate(-90 12 ${m.t + H / 2})`, "text-anchor": "middle" }, ax);
      t.textContent = yTitle;
    }
  }
  function refLines(s, { m, W, H, X, Y, hlines = [], vlines = [] }) {
    const ink = css("--ink-2"), surface = css("--surface");
    for (const h of hlines) {
      if (!finite(h.y)) continue;
      el("line", { x1: m.l, x2: m.l + W, y1: Y(h.y), y2: Y(h.y), stroke: ink, "stroke-width": 1.2, "stroke-dasharray": "5 4", opacity: 0.7 }, s);
      if (h.label) {
        const t = el("text", { x: h.right ? m.l + W - 4 : m.l + 6, y: Y(h.y) - 6, "text-anchor": h.right ? "end" : "start", "font-size": 11.5,
          "font-weight": 600, fill: ink, "paint-order": "stroke", stroke: surface, "stroke-width": 3 }, s);
        t.textContent = h.label;
      }
    }
    for (const v of vlines) {
      if (!finite(v.x)) continue;
      el("line", { x1: X(v.x), x2: X(v.x), y1: m.t, y2: m.t + H, stroke: v.color || ink, "stroke-width": v.width || 1.2,
        "stroke-dasharray": v.solid ? "" : "3 4", opacity: v.solid ? 1 : 0.75 }, s);
      if (v.label) {
        const right = X(v.x) > m.l + W * 0.7;
        const t = el("text", { x: X(v.x) + (right ? -6 : 6), y: m.t + 12, "text-anchor": right ? "end" : "start", "font-size": 11.5,
          "font-weight": 600, fill: ink, "paint-order": "stroke", stroke: surface, "stroke-width": 3 }, s);
        t.textContent = v.label;
      }
    }
  }

  /**
   * Line / area chart with crosshair tooltip.
   * series: [{name, color, x[], y[], width, dash, step, area, markers, tip(i) -> html rows}]
   */
  function xy(container, o) {
    const height = o.height || 300;
    const m = { t: 16, r: 18, b: o.xTitle ? 42 : 26, l: o.left || 58 };
    const { s, width, W, H } = frame(container, height, m);
    const okX = (v) => finite(v) && (!o.xLog || v > 0), okY = (v) => finite(v) && (!o.yLog || v > 0);
    const xs = o.series.flatMap((se) => se.x.filter(okX)), ys = o.series.flatMap((se) => se.y.filter(okY));
    const xd = o.xDomain || [Math.min(...xs), Math.max(...xs)];
    const yd = o.yDomain || (o.yLog ? [10 ** Math.floor(Math.log10(Math.min(...ys))), 10 ** Math.ceil(Math.log10(Math.max(...ys)))]
      : [Math.min(0, ...ys), niceMax(Math.max(...ys, ...(o.hlines || []).map((h) => h.y).filter(finite)))]);
    const X = scale(xd, [m.l, m.l + W], o.xLog), Y = scale(yd, [m.t + H, m.t], o.yLog);
    const xFormat = o.xFormat || ((v) => compact(v)), yFormat = o.yFormat || ((v) => compact(v));
    axes(s, { m, W, H, X, Y, xd, yd, xLog: o.xLog, yLog: o.yLog, xFormat, yFormat, xTitle: o.xTitle, yTitle: o.yTitle,
      xTicks: o.xTicks, yTicks: o.yTicks, width, height });

    const clipId = `clip${Math.random().toString(36).slice(2, 8)}`;
    const defs = el("defs", {}, s);
    const cp = el("clipPath", { id: clipId }, defs);
    el("rect", { x: m.l, y: m.t - 6, width: W, height: H + 12 }, cp);
    const g = el("g", { "clip-path": `url(#${clipId})` }, s);
    const surface = css("--surface");
    for (const se of o.series) {
      let d = "", prev = null, first = null, last = null;
      se.x.forEach((xv, i) => {
        const yv = se.y[i];
        if (!okX(xv) || !okY(yv)) { prev = null; return; }
        const px = X(xv), py = Y(yv);
        if (prev && se.step) d += `L${px.toFixed(1)},${prev[1].toFixed(1)}`;
        d += `${prev ? "L" : "M"}${px.toFixed(1)},${py.toFixed(1)}`;
        prev = [px, py];
        if (!first) first = px;
        last = px;
      });
      if (!d) continue;
      if (se.area) {
        const base = Y(o.yLog ? yd[0] : Math.max(yd[0], 0));
        el("path", { d: `${d}L${last},${base}L${first},${base}Z`, fill: se.color, opacity: 0.14 }, g);
      }
      el("path", { d, fill: "none", stroke: se.color, "stroke-width": se.width || 2, "stroke-dasharray": se.dash || "",
        "stroke-linejoin": "round", "stroke-linecap": "round" }, g);
      if (se.markers)
        se.x.forEach((xv, i) => okX(xv) && okY(se.y[i]) &&
          el("circle", { cx: X(xv), cy: Y(se.y[i]), r: se.markerR?.(i) || 4.5, fill: se.color, stroke: surface, "stroke-width": 2 }, g));
    }
    refLines(s, { m, W, H, X, Y, hlines: o.hlines, vlines: o.vlines });
    for (const p of o.points || []) {
      if (!okX(p.x) || !okY(p.y)) continue;
      const cx = X(p.x), cy = Y(p.y);
      if (p.symbol === "diamond") el("path", { d: `M${cx},${cy - 8}L${cx + 8},${cy}L${cx},${cy + 8}L${cx - 8},${cy}Z`, fill: p.color, stroke: surface, "stroke-width": 2 }, s);
      else el("circle", { cx, cy, r: 6.5, fill: p.color, stroke: surface, "stroke-width": 2 }, s);
      if (p.label) {
        const right = cx > m.l + W * 0.7;
        const t = el("text", { x: cx + (right ? -12 : 12), y: cy - 10, "text-anchor": right ? "end" : "start", "font-size": 12, "font-weight": 650,
          fill: css("--ink"), "paint-order": "stroke", stroke: surface, "stroke-width": 3 }, s);
        t.textContent = p.label;
      }
    }

    // hover: crosshair + nearest point on each series
    const cross = el("g", { opacity: 0, "pointer-events": "none" }, s);
    const vline = el("line", { y1: m.t, y2: m.t + H, stroke: css("--ink"), "stroke-width": 1, opacity: 0.25 }, cross);
    const dots = o.series.map((se) => el("circle", { r: 5, fill: se.color, stroke: surface, "stroke-width": 2 }, cross));
    const hit = el("rect", { x: m.l, y: m.t, width: W, height: H, class: "hit" }, s);
    hit.addEventListener("mousemove", (e) => {
      const r = s.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
      let rows = "", head = null;
      o.series.forEach((se, k) => {
        let best = -1, bd = Infinity;
        se.x.forEach((xv, i) => {
          if (!okX(xv) || !okY(se.y[i])) return;
          const dd = o.nearest === "xy" ? (X(xv) - mx) ** 2 + (Y(se.y[i]) - my) ** 2 : Math.abs(X(xv) - mx);
          if (dd < bd) { bd = dd; best = i; }
        });
        if (best < 0 || se.noTip) { dots[k].setAttribute("opacity", 0); return; }
        dots[k].setAttribute("opacity", 1);
        dots[k].setAttribute("cx", X(se.x[best])); dots[k].setAttribute("cy", Y(se.y[best]));
        if (head === null) head = o.tipHead ? o.tipHead(se.x[best], se, best) : xFormat(se.x[best]);
        rows += se.tip ? se.tip(best) : ttRow(se.name, (o.yTip || yFormat)(se.y[best]), se.color);
      });
      vline.setAttribute("x1", mx); vline.setAttribute("x2", mx);
      cross.setAttribute("opacity", 1);
      showTip(`<b>${esc(head ?? "")}</b>${rows}`, e);
    });
    hit.addEventListener("mouseleave", () => { cross.setAttribute("opacity", 0); hideTip(); });
    const named = o.series.filter((se) => se.name && !se.noLegend);
    const extra = (o.points || []).filter((p) => p.legend).map((p) => [p.legend, p.color]);
    if (named.length > 1 || extra.length) legend(container, [...named.map((se) => [se.name, se.color]), ...extra]);
  }

  /** Grouped vertical columns. series: [{name, color, values[]}] */
  function columns(container, { categories, series, height = 270, yLog = false, yFormat = compact, yTitle, xTitle, hlines, tip }) {
    const m = { t: 22, r: 12, b: xTitle ? 46 : 30, l: 56 };
    const { s, width, W, H } = frame(container, height, m);
    const vals = series.flatMap((se) => se.values).filter((v) => finite(v) && (!yLog || v > 0));
    const yd = yLog ? [10 ** Math.floor(Math.log10(Math.min(...vals))), 10 ** Math.ceil(Math.log10(Math.max(...vals)))]
      : [0, niceMax(Math.max(...vals, ...(hlines || []).map((h) => h.y), 1e-9))];
    const Y = scale(yd, [m.t + H, m.t], yLog);
    axes(s, { m, W, H, X: null, Y, xd: null, yd, yLog, xFormat: String, yFormat, xTitle, yTitle, width, height });
    const band = W / categories.length, gap = 2;
    const bw = Math.min(34, (band * 0.72 - gap * (series.length - 1)) / series.length);
    const groupW = bw * series.length + gap * (series.length - 1);
    const longest = Math.max(...categories.map((c) => String(c).length));
    const every = Math.max(1, Math.ceil((longest * 6.4 + 8) / band));
    const base = Y(yd[0]);
    categories.forEach((cat, i) => {
      const x0 = m.l + band * i + (band - groupW) / 2;
      series.forEach((se, k) => {
        const v = se.values[i];
        if (!finite(v) || (yLog && v <= 0)) return;
        const y1 = Y(v), h = Math.max(base - y1, 1);
        el("path", { d: topRounded(x0 + k * (bw + gap), base - h, bw, h), fill: se.color }, s);
      });
      if (i % every === 0) el("text", { x: m.l + band * i + band / 2, y: m.t + H + 16, "text-anchor": "middle", class: "ax-x" }, s).textContent = cat;
      const hit = el("rect", { x: m.l + band * i, y: m.t, width: band, height: H, class: "hit" }, s);
      hit.addEventListener("mousemove", (e) => showTip(tip ? tip(i) : `<b>${esc(cat)}</b>` +
        series.map((se) => ttRow(se.name, finite(se.values[i]) ? yFormat(se.values[i]) : "–", se.color)).join(""), e));
      hit.addEventListener("mouseleave", hideTip);
    });
    if (hlines) refLines(s, { m, W, H, X: null, Y, hlines });
    if (series.length > 1) legend(container, series.map((se) => [se.name, se.color]));
  }

  /** Horizontal stacked bars. rows: [{label, parts:[{name, value, color}], display, tip}] */
  function hstacked(container, rows, { labelWidth = 220, rowH = 34, format = compact } = {}) {
    const height = rows.length * rowH + 30;
    const m = { t: 4, r: 96, b: 26, l: labelWidth };
    const { s, width, W, H } = frame(container, height, m);
    const max = niceMax(Math.max(...rows.map((r) => r.parts.reduce((a, p) => a + p.value, 0)), 1e-9));
    const X = scale([0, max], [m.l, m.l + W]);
    const ax = el("g", { class: "ax" }, s);
    for (const v of ticks([0, max], false, Math.max(2, Math.floor(W / 90)))) {
      el("line", { x1: X(v), x2: X(v), y1: m.t, y2: m.t + H }, ax);
      el("text", { x: X(v), y: m.t + H + 16, "text-anchor": "middle" }, ax).textContent = format(v);
    }
    rows.forEach((r, i) => {
      const yy = m.t + i * rowH, bh = Math.min(20, rowH - 12), by = yy + (rowH - bh) / 2;
      const lab = el("text", { x: m.l - 10, y: yy + rowH / 2, "text-anchor": "end", class: "bar-label", "dominant-baseline": "middle",
        "font-weight": r.bold ? 700 : 400 }, s);
      const maxCh = Math.floor((labelWidth - 14) / 6.6);
      lab.textContent = r.label.length > maxCh ? r.label.slice(0, maxCh - 1) + "…" : r.label;
      let acc = 0;
      const visible = r.parts.filter((p) => p.value > 0);
      visible.forEach((p, j) => {
        const x0 = X(acc) + (j > 0 ? 2 : 0), w = Math.max(X(acc + p.value) - X(acc) - (j > 0 ? 2 : 0), 1);
        if (j === visible.length - 1) el("path", { d: rightRounded(x0, by, w, bh), fill: p.color }, s);
        else el("rect", { x: x0, y: by, width: w, height: bh, fill: p.color }, s);
        acc += p.value;
      });
      el("text", { x: X(acc) + 8, y: yy + rowH / 2, class: "bar-value", "dominant-baseline": "middle" }, s).textContent = r.display ?? format(acc);
      const hit = el("rect", { x: 0, y: yy, width, height: rowH, class: "hit" }, s);
      hit.addEventListener("mousemove", (e) => showTip(r.tip || `<b>${esc(r.label)}</b>` +
        r.parts.map((p) => ttRow(p.name, format(p.value), p.color)).join(""), e));
      hit.addEventListener("mouseleave", hideTip);
    });
    const names = [];
    rows.forEach((r) => r.parts.forEach((p) => !names.some((n) => n[0] === p.name) && names.push([p.name, p.color])));
    legend(container, names);
  }

  /** Horizontal grouped bars around zero (signed values). series: [{name, color, values[]}] */
  function hdiverge(container, { labels, series, labelWidth = 150, rowH = 34, format = (v) => v.toFixed(2), xTitle }) {
    const height = labels.length * rowH + 44;
    const m = { t: 4, r: 24, b: 40, l: labelWidth };
    const { s, width, W, H } = frame(container, height, m);
    const all = series.flatMap((se) => se.values).filter(finite);
    const lim = Math.max(...all.map(Math.abs), 1e-9) * 1.08;
    const xd = [Math.min(0, ...all) < 0 ? -lim : 0, Math.max(0, ...all) > 0 ? lim : 0];
    const X = scale(xd, [m.l, m.l + W]);
    axes(s, { m, W, H, X, Y: scale([0, 1], [m.t + H, m.t]), xd, yd: [0, 1], xFormat: format, yFormat: () => "", xTitle, yTicks: [], width, height });
    el("line", { x1: X(0), x2: X(0), y1: m.t, y2: m.t + H, stroke: css("--axis") }, s);
    const gap = 2, bh = Math.min(11, (rowH - 10 - gap * (series.length - 1)) / series.length);
    labels.forEach((lbl, i) => {
      const yy = m.t + i * rowH;
      el("text", { x: m.l - 10, y: yy + rowH / 2, "text-anchor": "end", class: "bar-label", "dominant-baseline": "middle" }, s).textContent = lbl;
      const top = yy + (rowH - (bh * series.length + gap * (series.length - 1))) / 2;
      series.forEach((se, k) => {
        const v = se.values[i];
        if (!finite(v)) return;
        const x0 = Math.min(X(0), X(v)), w = Math.max(Math.abs(X(v) - X(0)), 1), y0 = top + k * (bh + gap);
        el("path", { d: v >= 0 ? rightRounded(x0, y0, w, bh, 3) : `M${x0 + w},${y0}H${x0 + 3}Q${x0},${y0} ${x0},${y0 + 3}V${y0 + bh - 3}Q${x0},${y0 + bh} ${x0 + 3},${y0 + bh}H${x0 + w}Z`, fill: se.color }, s);
      });
      const hit = el("rect", { x: 0, y: yy, width, height: rowH, class: "hit" }, s);
      hit.addEventListener("mousemove", (e) => showTip(`<b>${esc(lbl)}</b>` + series.map((se) => ttRow(se.name, finite(se.values[i]) ? (se.values[i] >= 0 ? "+" : "") + format(se.values[i]) : "–", se.color)).join(""), e));
      hit.addEventListener("mouseleave", hideTip);
    });
    legend(container, series.map((se) => [se.name, se.color]));
  }

  /** Heatmap. values[r][c] in [0, max]; colour = sequential ramp. */
  function heatmap(container, { rows, cols, values, max, text, tip, cellH = 26, labelWidth = 150, height }) {
    const m = { t: 24, r: 8, b: 8, l: labelWidth };
    const h = height || rows.length * cellH + m.t + m.b;
    const { s, W } = frame(container, h, m);
    const cw = W / cols.length, ch = (h - m.t - m.b) / rows.length;
    const mx = max ?? Math.max(...values.flat().filter(finite), 1e-9);
    cols.forEach((c, j) => {
      el("text", { x: m.l + cw * j + cw / 2, y: 14, "text-anchor": "middle", class: "bar-label", "font-weight": 600 }, s).textContent = c;
    });
    rows.forEach((r, i) => {
      el("text", { x: m.l - 10, y: m.t + ch * i + ch / 2, "text-anchor": "end", class: "bar-label", "dominant-baseline": "middle" }, s).textContent = r;
      cols.forEach((c, j) => {
        const v = values[i][j], t = finite(v) ? v / mx : 0;
        const x = m.l + cw * j, y = m.t + ch * i;
        el("rect", { x: x + 1, y: y + 1, width: cw - 2, height: ch - 2, rx: 4, fill: seq(t) }, s);
        const label = text ? text(i, j) : finite(v) ? v.toFixed(2) : "";
        if (label && cw > 34) el("text", { x: x + cw / 2, y: y + ch / 2, "text-anchor": "middle", "dominant-baseline": "middle",
          "font-size": 11.5, "font-weight": 600, fill: seqInk(t), "font-variant-numeric": "tabular-nums" }, s).textContent = label;
        const hit = el("rect", { x, y, width: cw, height: ch, class: "hit" }, s);
        hit.addEventListener("mousemove", (e) => showTip(tip ? tip(i, j) : `<b>${esc(r)} · ${esc(c)}</b>${ttRow("Value", label)}`, e));
        hit.addEventListener("mouseleave", hideTip);
      });
    });
  }

  /** Scatter / beeswarm. points: [{x, y, color, r, opacity}]; yCats labels integer y rows. */
  function scatter(container, o) {
    const height = o.height || 320;
    const m = { t: 14, r: 18, b: o.xTitle ? 42 : 26, l: o.left || (o.yCats ? 120 : 58) };
    const { s, width, W, H } = frame(container, height, m);
    const xs = o.points.map((p) => p.x).filter(finite), ys = o.points.map((p) => p.y).filter(finite);
    const pad = (a, b) => { const d = (b - a) * 0.04 || 1; return [a - d, b + d]; };
    const xd = o.xDomain || pad(Math.min(...xs), Math.max(...xs));
    const yd = o.yCats ? [o.yCats.length - 0.5, -0.5] : o.yDomain || pad(Math.min(...ys), Math.max(...ys));
    const X = scale(xd, [m.l, m.l + W]), Y = scale(yd, [m.t + H, m.t]);
    const xFormat = o.xFormat || ((v) => compact(+v.toPrecision(3))), yFormat = o.yFormat || ((v) => compact(+v.toPrecision(3)));
    axes(s, { m, W, H, X, Y, xd, yd, xFormat, yFormat, xTitle: o.xTitle, yTitle: o.yTitle, yTicks: o.yCats ? [] : undefined, width, height });
    if (o.yCats) {
      o.yCats.forEach((c, i) => {
        el("line", { x1: m.l, x2: m.l + W, y1: Y(i), y2: Y(i), stroke: css("--grid") }, s);
        el("text", { x: m.l - 10, y: Y(i), "text-anchor": "end", class: "bar-label", "dominant-baseline": "middle" }, s).textContent = c;
      });
    }
    if (o.zeroX && xd[0] < 0 && xd[1] > 0) el("line", { x1: X(0), x2: X(0), y1: m.t, y2: m.t + H, stroke: css("--axis") }, s);
    if (o.zeroY && Math.min(...yd) < 0 && Math.max(...yd) > 0) el("line", { x1: m.l, x2: m.l + W, y1: Y(0), y2: Y(0), stroke: css("--axis") }, s);
    const g = el("g", {}, s), px = [];
    for (const p of o.points) {
      if (!finite(p.x) || !finite(p.y)) continue;
      const cx = X(p.x), cy = Y(p.y);
      px.push([cx, cy, p]);
      el("circle", { cx: cx.toFixed(1), cy: cy.toFixed(1), r: p.r || 3.5, fill: p.color, "fill-opacity": p.opacity ?? 0.85,
        stroke: p.ring ? css("--surface") : "none", "stroke-width": p.ring ? 1 : 0 }, g);
    }
    const ring = el("circle", { r: 7, fill: "none", stroke: css("--ink"), "stroke-width": 1.5, opacity: 0, "pointer-events": "none" }, s);
    const hit = el("rect", { x: m.l, y: m.t, width: W, height: H, class: "hit" }, s);
    let raf = 0;
    hit.addEventListener("mousemove", (e) => {
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(() => {
        const r = s.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
        let best = null, bd = 400;              // within 20px
        for (const q of px) { const d = (q[0] - mx) ** 2 + (q[1] - my) ** 2; if (d < bd) { bd = d; best = q; } }
        if (!best) { ring.setAttribute("opacity", 0); hideTip(); return; }
        ring.setAttribute("cx", best[0]); ring.setAttribute("cy", best[1]); ring.setAttribute("opacity", 0.6);
        showTip(o.tip(best[2]), e);
      });
    });
    hit.addEventListener("mouseleave", () => { ring.setAttribute("opacity", 0); hideTip(); });
    if (o.legend) legend(container, o.legend);
  }

  /** Small HTML gradient legend for the sequential ramp. */
  function rampLegend(lo, hi) {
    const stops = [0, 0.25, 0.5, 0.75, 1].map((t) => seq(t)).join(",");
    return `<div class="ramp-legend"><span>${esc(lo)}</span><i style="background:linear-gradient(90deg,${stops})"></i><span>${esc(hi)}</span></div>`;
  }

  return { stacked, hbars, policyMap, zonesFor, decide, pPos, P_TICKS, pctLabel, showTip, hideTip, ttRow, COLORS, css,
    SERIES, seq, xy, columns, hstacked, hdiverge, heatmap, scatter, rampLegend, compact, esc };
})();
