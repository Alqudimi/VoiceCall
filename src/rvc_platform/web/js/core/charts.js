/* ============================================================
   charts.js — مكتبة رسوم بيانية SVG خالصة (بدون تبعيات)
   ------------------------------------------------------------
   - lineChart: خطوط/مناطق متعددة السلاسل + تلميحات تفاعلية
   - barChart: أعمدة مجمّعة أو تراكمية
   - doughnutChart: حلقة مع وسيلة إيضاح
   - drawSparkline: خط مصغّر على canvas (للبث اللحظي)
   - chartShell: غلاف بطاقة مع حالة فارغة
   كل الرسوم تُعاد تلقائيًا عند تغيير حجم النافذة، وتُدمَّر
   بشكل نظيف عبر handle.destroy().
   ============================================================ */

import { S } from "./i18n.js";
import { el, clear } from "./dom.js";

export const PALETTE = {
  blue: "var(--chart-1)",
  amber: "var(--chart-3)",
  emerald: "var(--chart-2)",
  rose: "var(--chart-8)",
  cyan: "var(--chart-5)",
  violet: "var(--chart-4)",
  slate: "var(--chart-6)",
  teal: "var(--chart-2)",
};

/* لوحة Atelier التحريرية — أزرق فوقبنفسجي، أخضر بحري، مرجان */
export const SERIES_COLORS = ["#3155f5", "#005a52", "#fd7458", "#0038dc", "#5fdaca", "#747687", "#17233b", "#ffb4a5"];

const NS = "http://www.w3.org/2000/svg";
const PADDING = { top: 16, right: 16, bottom: 30, left: 48 };

function svgEl(tag, attrs = {}) {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  return node;
}

function fmtTick(v) {
  if (Math.abs(v) >= 1000) return (v / 1000).toFixed(Math.abs(v) >= 10000 ? 0 : 1) + "k";
  if (Number.isInteger(v)) return String(v);
  return v.toFixed(Math.abs(v) < 1 ? 2 : 1);
}

function niceTicks(min, max, count = 5) {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return [0, 1];
  if (min === max) { min -= 0.5; max += 0.5; }
  const span = max - min;
  const step0 = Math.pow(10, Math.floor(Math.log10(span / count)));
  const err = (span / count) / step0;
  const mult = err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1;
  const step = step0 * mult;
  const start = Math.ceil(min / step) * step;
  const ticks = [];
  for (let v = start; v <= max + step * 1e-6; v += step) ticks.push(Math.abs(v) < 1e-12 ? 0 : v);
  if (ticks.length < 2) return [min, max];
  return ticks;
}

function hexAlpha(color, alpha) {
  if (color.startsWith("var(")) return color; /* CSS vars لا تدعم الإلحاق */
  if (/^#[0-9a-f]{6}$/i.test(color)) return color + alpha;
  return color;
}

/* ------------------------------ غلاف البطاقة ------------------------------ */

export function chartShell(height = 260) {
  const wrap = el("div", { class: "chart-box", style: `height:${height}px` });
  const empty = el("div", { class: "chart-empty" }, [S("لا توجد بيانات كافية للرسم بعد", "Not enough data to plot yet")]);
  wrap.append(empty);

  return {
    wrap,
    setEmpty(text) {
      clear(wrap);
      wrap.append(el("div", { class: "chart-empty" }, [text || S("لا توجد بيانات كافية للرسم بعد", "Not enough data to plot yet")]));
    },
    setHost() {
      clear(wrap);
      const host = el("div", { class: "chart-host", style: "position:relative;width:100%;height:100%" });
      wrap.append(host);
      return host;
    },
  };
}

/* ------------------------------ مشترك ------------------------------ */

function createHandle(render, host) {
  let lastRender = null;
  let destroyed = false;

  const onResize = () => {
    if (destroyed || !lastRender) return;
    render(host, ...lastRender, true);
  };

  let resizeTimer = null;
  const onResizeDebounced = () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(onResize, 160);
  };
  window.addEventListener("resize", onResizeDebounced);

  return {
    el: host,
    update(...args) {
      if (destroyed) return;
      lastRender = args;
      render(host, ...args);
    },
    destroy() {
      destroyed = true;
      clearTimeout(resizeTimer);
      window.removeEventListener("resize", onResizeDebounced);
      if (host && host.isConnected) clear(host);
    },
    _commit(args) { lastRender = args; },
  };
}

function hostSize(host, minHeight = 120) {
  const rect = host.getBoundingClientRect();
  const w = Math.max(200, Math.round(rect.width) || 640);
  const h = Math.max(minHeight, Math.round(rect.height) || 240);
  return { w, h };
}

function buildTip(host) {
  let tip = host.querySelector(":scope > .chart-tip");
  if (!tip) {
    tip = el("div", { class: "chart-tip" });
    host.append(tip);
  }
  return tip;
}

function renderLegend(host, datasets) {
  let legend = host.querySelector(":scope > .chart-legend");
  if (legend) legend.remove();
  if (!datasets || datasets.length < 1 || datasets.length === 1 && !datasets[0].label) return null;
  legend = el("div", { class: "chart-legend" });
  for (const ds of datasets) {
    legend.append(el("span", { class: "lg-item" }, [
      el("span", { class: "lg-dot", style: `background:${ds.color}` }),
      String(ds.label || ""),
    ]));
  }
  host.append(legend);
  return legend;
}

/* ------------------------------ رسم خطي ------------------------------ */

function renderLine(host, labels, datasets, options = {}, isRerender = false) {
  if (!isRerender) clear(host);
  else clear(host);
  options = options || {};

  const legendHeight = () => {
    const lg = host.querySelector(":scope > .chart-legend");
    return lg ? lg.offsetHeight : 0;
  };
  renderLegend(host, datasets);

  const series = (datasets || []).map((ds, i) => ({
    label: ds.label || `S${i + 1}`,
    color: ds.color || SERIES_COLORS[i % SERIES_COLORS.length],
    data: (ds.data || []).map((v) => (v === undefined || v === null || v === "" ? null : Number(v))),
    fill: ds.fill !== false,
    dashed: Boolean(ds.dashed),
  }));

  const n = labels ? labels.length : 0;
  if (!n || !series.length || !series.some((s) => s.data.some((v) => v != null && Number.isFinite(v)))) {
    host.append(el("div", { class: "chart-empty", style: "position:absolute;inset:0" },
      [S("لا توجد بيانات كافية للرسم بعد", "Not enough data to plot yet")]));
    return;
  }

  const { w } = hostSize(host);
  const legendH = legendHeight();
  const h = Math.max(120, (host.getBoundingClientRect().height || 240) - legendH);
  const pad = { ...PADDING, top: PADDING.top + legendH };

  let yMin = options.yMin;
  let yMax = options.yMax;
  if (yMin === undefined || yMax === undefined) {
    let lo = Infinity, hi = -Infinity;
    for (const s of series) for (const v of s.data) { if (v != null && Number.isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); } }
    if (!Number.isFinite(lo)) { lo = 0; hi = 1; }
    if (lo === hi) { lo -= 0.5; hi += 0.5; }
    const margin = (hi - lo) * 0.08;
    if (yMin === undefined) yMin = Math.max(0, lo < 0 ? lo - margin : lo - margin);
    if (yMax === undefined) yMax = hi + margin;
  }

  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;
  const xAt = (i) => pad.left + (n <= 1 ? plotW / 2 : (i / (n - 1)) * plotW);
  const yAt = (v) => pad.top + plotH - ((v - yMin) / (yMax - yMin || 1)) * plotH;

  const svg = svgEl("svg", { class: "chart-svg", width: w, height: h, viewBox: `0 0 ${w} ${h}` });

  /* الشبكة والمحور */
  const ticks = niceTicks(yMin, yMax, 5);
  for (const t of ticks) {
    const y = yAt(t);
    svg.append(svgEl("line", { class: "grid-line", x1: pad.left, x2: w - pad.right, y1: y, y2: y }));
    const txt = svgEl("text", { x: pad.left - 8, y: y + 3.5, "text-anchor": "end" });
    txt.textContent = fmtTick(t);
    svg.append(txt);
  }
  svg.append(svgEl("line", { class: "axis-line", x1: pad.left, x2: w - pad.right, y1: pad.top, y2: pad.top }));
  svg.append(svgEl("line", { class: "axis-line", x1: pad.left, x2: pad.right ? w - pad.right : w - pad.right, y1: h - pad.bottom, y2: h - pad.bottom }));

  /* تسميات المحور السيني — تخفيف واعي بطول النص لمنع التزاحم */
  const labelW = Math.max(34, ...labels.slice(0, n).map((l) => String(l).length * 6.2));
  const maxLabels = Math.max(2, Math.floor(plotW / labelW));
  const skip = Math.ceil(n / maxLabels);
  for (let i = 0; i < n; i += skip) {
    const txt = svgEl("text", { x: xAt(i), y: h - pad.bottom + 17, "text-anchor": "middle" });
    txt.textContent = String(labels[i]).slice(0, 12);
    svg.append(txt);
  }

  /* المسارات */
  function smoothPath(points) {
    if (points.length === 0) return "";
    if (points.length === 1) return `M ${points[0][0]} ${points[0][1]}`;
    let d = `M ${points[0][0]} ${points[0][1]}`;
    for (let i = 0; i < points.length - 1; i++) {
      const p0 = points[i - 1] || points[i];
      const p1 = points[i];
      const p2 = points[i + 1];
      const p3 = points[i + 2] || p2;
      const c1x = p1[0] + (p2[0] - p0[0]) / 6.2;
      const c1y = p1[1] + (p2[1] - p0[1]) / 6.2;
      const c2x = p2[0] - (p3[0] - p1[0]) / 6.2;
      const c2y = p2[1] - (p3[1] - p1[1]) / 6.2;
      d += ` C ${c1x.toFixed(1)} ${c1y.toFixed(1)}, ${c2x.toFixed(1)} ${c2y.toFixed(1)}, ${p2[0].toFixed(1)} ${p2[1].toFixed(1)}`;
    }
    return d;
  }

  const baseline = h - pad.bottom;
  for (const s of series) {
    const pts = [];
    let open = false;
    let seg = [];
    const segments = [];
    s.data.forEach((v, i) => {
      if (v == null || !Number.isFinite(v)) {
        if (seg.length) { segments.push(seg); seg = []; }
        open = false;
        return;
      }
      seg.push([xAt(i), yAt(v)]);
      open = true;
    });
    if (seg.length) segments.push(seg);
    void open;

    for (const seg2 of segments) {
      const d = smoothPath(seg2);
      if (s.fill && seg2.length > 1) {
        const area = `${d} L ${seg2[seg2.length - 1][0].toFixed(1)} ${baseline} L ${seg2[0][0].toFixed(1)} ${baseline} Z`;
        svg.append(svgEl("path", { d: area, fill: hexAlpha(s.color, "22"), stroke: "none" }));
      }
      svg.append(svgEl("path", {
        d, fill: "none", stroke: s.color, "stroke-width": 2,
        "stroke-linecap": "round", "stroke-linejoin": "round",
        "stroke-dasharray": s.dashed ? "5 4" : "none",
      }));
      void pts;
    }
  }

  /* خط الدليل + التلميح */
  const guide = svgEl("line", { x1: 0, x2: 0, y1: pad.top, y2: h - pad.bottom, stroke: "var(--border-2)", "stroke-width": 1, "stroke-dasharray": "3 3", opacity: 0 });
  svg.append(guide);
  const hoverDots = series.map((s) => {
    const c = svgEl("circle", { r: 3.6, fill: s.color, stroke: "var(--bg-2)", "stroke-width": 2, opacity: 0 });
    svg.append(c);
    return c;
  });

  host.append(svg);
  const tip = buildTip(host);

  host.onmousemove = (ev) => {
    const rect = svg.getBoundingClientRect();
    const x = ev.clientX - rect.left;
    if (x < pad.left - 6 || x > w - pad.right + 6) { hideTip(); return; }
    const idx = n <= 1 ? 0 : Math.round(((x - pad.left) / plotW) * (n - 1));
    if (idx < 0 || idx >= n) { hideTip(); return; }
    const cx = xAt(idx);
    guide.setAttribute("x1", cx); guide.setAttribute("x2", cx); guide.setAttribute("opacity", 0.7);
    let tipHtml = `<div class="tip-title">${escapeHtml(String(labels[idx]))}</div>`;
    series.forEach((s, si) => {
      const v = s.data[idx];
      if (v != null && Number.isFinite(v)) {
        tipHtml += `<div class="tip-row"><span class="tip-dot" style="background:${s.color}"></span>${escapeHtml(s.label)}<span class="tip-val">${fmtTick(v)}</span></div>`;
        hoverDots[si].setAttribute("cx", cx);
        hoverDots[si].setAttribute("cy", yAt(v));
        hoverDots[si].setAttribute("opacity", 1);
      } else {
        hoverDots[si].setAttribute("opacity", 0);
      }
    });
    tip.innerHTML = tipHtml;
    tip.style.display = "block";
    const tw = tip.offsetWidth;
    let left = cx + 12;
    if (left + tw > w - 4) left = cx - tw - 12;
    tip.style.left = `${Math.max(2, left)}px`;
    tip.style.top = `${Math.max(2, pad.top)}px`;
  };
  host.onmouseleave = hideTip;

  function hideTip() {
    tip.style.display = "none";
    guide.setAttribute("opacity", 0);
    for (const d of hoverDots) d.setAttribute("opacity", 0);
  }
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

export function lineChart(host, labels, datasets, options) {
  const handle = createHandle(renderLine, host);
  handle.update(labels, datasets, options);
  return handle;
}

/* ------------------------------ رسم أعمدة ------------------------------ */

function renderBar(host, labels, datasets, options = {}, isRerender = false) {
  void isRerender;
  clear(host);
  options = options || {};
  const stacked = Boolean(options.stacked);

  const series = (datasets || []).map((ds, i) => ({
    label: ds.label || `S${i + 1}`,
    color: ds.color || SERIES_COLORS[i % SERIES_COLORS.length],
    data: (ds.data || []).map((v) => (v == null || v === "" ? null : Number(v))),
  }));

  const n = labels ? labels.length : 0;
  if (!n || !series.length || !series.some((s) => s.data.some((v) => v != null && Number.isFinite(v)))) {
    host.append(el("div", { class: "chart-empty", style: "position:absolute;inset:0" },
      [S("لا توجد بيانات كافية للرسم بعد", "Not enough data to plot yet")]));
    return;
  }

  const legend = renderLegend(host, datasets);
  const { w } = hostSize(host);
  const legendH = legend ? legend.offsetHeight : 0;
  const h = Math.max(120, (host.getBoundingClientRect().height || 240) - legendH);
  const pad = { ...PADDING, top: PADDING.top + legendH };

  let lo = 0, hi = 0;
  if (stacked) {
    for (let i = 0; i < n; i++) {
      let sum = 0;
      for (const s of series) { const v = s.data[i]; if (v != null && Number.isFinite(v)) sum += v; }
      hi = Math.max(hi, sum);
    }
  } else {
    for (const s of series) for (const v of s.data) if (v != null && Number.isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  }
  if (hi === lo) hi = lo + 1;
  const margin = (hi - lo) * 0.08;
  const yMin = lo < 0 ? lo - margin : 0;
  const yMax = hi + margin;

  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;
  const yAt = (v) => pad.top + plotH - ((v - yMin) / (yMax - yMin || 1)) * plotH;
  const bandW = plotW / n;
  const groupW = Math.min(bandW * 0.72, stacked ? 46 : 34 * series.length + 8);

  const svg = svgEl("svg", { class: "chart-svg", width: w, height: h, viewBox: `0 0 ${w} ${h}` });

  for (const t of niceTicks(yMin, yMax, 5)) {
    const y = yAt(t);
    svg.append(svgEl("line", { class: "grid-line", x1: pad.left, x2: w - pad.right, y1: y, y2: y }));
    const txt = svgEl("text", { x: pad.left - 8, y: y + 3.5, "text-anchor": "end" });
    txt.textContent = fmtTick(t);
    svg.append(txt);
  }
  svg.append(svgEl("line", { class: "axis-line", x1: pad.left, x2: w - pad.right, y1: h - pad.bottom, y2: h - pad.bottom }));

  const labelW = Math.max(34, ...labels.slice(0, n).map((l) => String(l).length * 6.2));
  const maxLabels = Math.max(2, Math.floor(plotW / labelW));
  const skip = Math.ceil(n / maxLabels);
  for (let i = 0; i < n; i += skip) {
    const txt = svgEl("text", { x: pad.left + bandW * i + bandW / 2, y: h - pad.bottom + 17, "text-anchor": "middle" });
    txt.textContent = String(labels[i]).slice(0, 12);
    svg.append(txt);
  }

  const tip = buildTip(host);
  const bars = [];

  for (let i = 0; i < n; i++) {
    let offset = 0;
    const groupX = pad.left + bandW * i + (bandW - groupW) / 2;
    series.forEach((s, si) => {
      const v = s.data[i];
      if (v == null || !Number.isFinite(v)) { if (!stacked) offset += groupW / series.length; return; }
      let bx, by, bw, bh;
      if (stacked) {
        const y0 = yAt(offset);
        const y1 = yAt(offset + v);
        bx = groupX; bw = groupW;
        by = Math.min(y0, y1); bh = Math.abs(y0 - y1);
        offset += v;
      } else {
        const innerW = groupW / series.length;
        bx = groupX + offset;
        bw = Math.max(3, innerW - 2.5);
        by = v >= 0 ? yAt(v) : yAt(0);
        bh = Math.abs(yAt(v) - yAt(0));
        offset += innerW;
      }
      const rect = svgEl("rect", {
        x: bx.toFixed(1), y: by.toFixed(1), width: bw.toFixed(1), height: Math.max(0.5, bh).toFixed(1),
        rx: Math.min(4, bw / 2), fill: hexAlpha(s.color, "dd"),
      });
      rect.addEventListener("mousemove", (ev) => {
        tip.innerHTML = `<div class="tip-title">${escapeHtml(String(labels[i]))}</div>` +
          `<div class="tip-row"><span class="tip-dot" style="background:${s.color}"></span>${escapeHtml(s.label)}<span class="tip-val">${fmtTick(v)}</span></div>`;
        tip.style.display = "block";
        const rect2 = host.getBoundingClientRect();
        tip.style.left = `${Math.min(ev.clientX - rect2.left + 12, rect2.width - tip.offsetWidth - 4)}px`;
        tip.style.top = `${Math.max(2, ev.clientY - rect2.top - 44)}px`;
      });
      rect.addEventListener("mouseleave", () => { tip.style.display = "none"; });
      svg.append(rect);
      bars.push(rect);
      void si;
    });
  }

  host.append(svg);
}

export function barChart(host, labels, datasets, options) {
  const handle = createHandle(renderBar, host);
  handle.update(labels, datasets, options);
  return handle;
}

/* ------------------------------ رسم حلقي ------------------------------ */

function renderDoughnut(host, labels, values, colors, options = {}, isRerender = false) {
  void isRerender;
  clear(host);
  options = options || {};
  colors = colors && colors.length ? colors : SERIES_COLORS;

  const items = (labels || []).map((l, i) => ({
    label: String(l),
    value: Number(values?.[i]) || 0,
    color: colors[i % colors.length],
  })).filter((it) => Number.isFinite(it.value) && it.value > 0);

  if (!items.length) {
    host.append(el("div", { class: "chart-empty", style: "position:absolute;inset:0" },
      [S("لا توجد بيانات كافية للرسم بعد", "Not enough data to plot yet")]));
    return;
  }

  const { w } = hostSize(host);
  const h = Math.max(120, host.getBoundingClientRect().height || 240);
  const size = Math.min(w, h) - 16;
  const cx = w / 2, cy = h / 2 - 8;
  const r = Math.max(36, size / 2 - 10);
  const strokeW = Math.max(14, r * 0.32);
  const total = items.reduce((a, b) => a + b.value, 0);

  const svg = svgEl("svg", { class: "chart-svg", width: w, height: h, viewBox: `0 0 ${w} ${h}` });
  const tip = buildTip(host);

  svg.append(svgEl("circle", { cx, cy, r, fill: "none", stroke: "var(--bg-4)", "stroke-width": strokeW }));

  const circ = 2 * Math.PI * r;
  let acc = -0.25; /* من الأعلى */
  for (const it of items) {
    const frac = it.value / total;
    const dash = frac * circ;
    const arc = svgEl("circle", {
      cx, cy, r, fill: "none",
      stroke: it.color, "stroke-width": strokeW,
      "stroke-dasharray": `${Math.max(0, dash - 1.5).toFixed(2)} ${(circ - dash + 1.5).toFixed(2)}`,
      "stroke-dashoffset": (-acc * circ).toFixed(2),
      "stroke-linecap": "butt",
    });
    arc.addEventListener("mousemove", (ev) => {
      const pct = ((it.value / total) * 100).toFixed(1);
      tip.innerHTML = `<div class="tip-title">${escapeHtml(it.label)}</div><div class="tip-row"><span class="tip-dot" style="background:${it.color}"></span>${fmtTick(it.value)}<span class="tip-val">${pct}%</span></div>`;
      tip.style.display = "block";
      const rect2 = host.getBoundingClientRect();
      tip.style.left = `${Math.min(ev.clientX - rect2.left + 12, rect2.width - tip.offsetWidth - 4)}px`;
      tip.style.top = `${Math.max(2, ev.clientY - rect2.top - 40)}px`;
    });
    arc.addEventListener("mouseleave", () => { tip.style.display = "none"; });
    svg.append(arc);
    acc += frac;
  }

  const center = svgEl("text", {
    x: cx, y: cy + 5, "text-anchor": "middle",
    style: "font-size:15px;font-weight:700;fill:var(--text-1)",
  });
  center.textContent = fmtTick(total);
  svg.append(center);

  host.append(svg);

  /* وسيلة إيضاح أسفل */
  const legend = el("div", { class: "chart-legend", style: "justify-content:center" });
  for (const it of items) {
    legend.append(el("span", { class: "lg-item" }, [
      el("span", { class: "lg-dot", style: `background:${it.color}` }),
      `${escapeHtml(it.label)} (${((it.value / total) * 100).toFixed(0)}%)`,
    ]));
  }
  host.append(legend);
}

export function doughnutChart(host, labels, values, colors, options) {
  const handle = createHandle(renderDoughnut, host);
  handle.update(labels, values, colors, options);
  return handle;
}

/* ------------------------------ خط مصغّر (canvas) ------------------------------ */

export function drawSparkline(canvas, values, { color = "#5aa2e8", budget = 0, warnColor = "#e8b34c" } = {}) {
  if (!canvas) return;
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || canvas.width || 240;
  const h = canvas.clientHeight || canvas.height || 46;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const pts = (values || []).filter((v) => Number.isFinite(v));
  ctx.font = "10px monospace";
  if (pts.length < 2) {
    ctx.fillStyle = "rgba(140,150,170,0.8)";
    ctx.textAlign = "center";
    ctx.fillText(S("لا قياسات بعد", "no samples yet"), w / 2, h / 2 + 3);
    return;
  }

  const lo = Math.min(...pts, budget > 0 ? budget : Infinity);
  const hi = Math.max(...pts, budget > 0 ? budget : -Infinity);
  const span = hi - lo || 1;
  const xAt = (i) => (i / (pts.length - 1)) * (w - 8) + 4;
  const yAt = (v) => h - 4 - ((v - lo) / span) * (h - 12);

  /* خط الميزانية */
  if (budget > 0) {
    const by = yAt(budget);
    ctx.strokeStyle = "#e8b34c";
    ctx.setLineDash([4, 3]);
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, by); ctx.lineTo(w, by); ctx.stroke();
    ctx.setLineDash([]);
  }

  const last = pts[pts.length - 1];
  const overBudget = budget > 0 && last > budget;
  const lineColor = overBudget ? warnColor : color;

  /* التدرج أسفل الخط */
  const grad = ctx.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0, lineColor + "44");
  grad.addColorStop(1, lineColor + "00");

  ctx.beginPath();
  ctx.moveTo(xAt(0), yAt(pts[0]));
  for (let i = 1; i < pts.length; i++) ctx.lineTo(xAt(i), yAt(pts[i]));
  ctx.lineTo(xAt(pts.length - 1), h);
  ctx.lineTo(xAt(0), h);
  ctx.closePath();
  ctx.fillStyle = grad;
  ctx.fill();

  ctx.beginPath();
  ctx.moveTo(xAt(0), yAt(pts[0]));
  for (let i = 1; i < pts.length; i++) ctx.lineTo(xAt(i), yAt(pts[i]));
  ctx.strokeStyle = lineColor;
  ctx.lineWidth = 1.6;
  ctx.stroke();

  /* نقطة أخيرة */
  ctx.beginPath();
  ctx.arc(xAt(pts.length - 1), yAt(last), 2.6, 0, Math.PI * 2);
  ctx.fillStyle = lineColor;
  ctx.fill();
}
