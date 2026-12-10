/* ============================================================
   dom.js — أدوات DOM والتنسيق المشتركة
   el/qs/qsa/clear + أيقونات SVG + منسّقات أرقام وتواريخ
   ============================================================ */

import { S as defaultS } from "./i18n.js";

/* ------------------------------ DOM ------------------------------ */

export function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  if (attrs) {
    for (const [key, value] of Object.entries(attrs)) {
      if (value === null || value === undefined || value === false) continue;
      if (key === "class") node.className = value;
      else if (key === "dataset") Object.assign(node.dataset, value);
      else if (key.startsWith("on") && typeof value === "function") {
        node.addEventListener(key.slice(2).toLowerCase(), value);
      } else if (value === true) node.setAttribute(key, "");
      else node.setAttribute(key, String(value));
    }
  }
  append(node, children);
  return node;
}

function append(node, children) {
  if (children === null || children === undefined) return;
  if (Array.isArray(children)) {
    for (const child of children) append(node, child);
  } else if (children instanceof Node) {
    node.append(children);
  } else {
    node.append(document.createTextNode(String(children)));
  }
}

export function qs(selector, root = document) {
  return root.querySelector(selector);
}

export function qsa(selector, root = document) {
  return Array.from(root.querySelectorAll(selector));
}

export function clear(node) {
  while (node && node.firstChild) node.removeChild(node.firstChild);
  return node;
}

/* ------------------------------ الأيقونات ------------------------------ */

const ICON_PATHS = {
  upload: '<path d="M12 3v12"/><path d="m7 8 5-5 5 5"/><path d="M5 15v4a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2v-4"/>',
  download: '<path d="M12 15V3"/><path d="m7 10 5 5 5-5"/><path d="M5 15v4a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2v-4"/>',
  wave: '<path d="M2 12h2.5l2-6 3 12 3-16 3 14 2-6 2 2H22"/>',
  alert: '<path d="M12 3 2 20h20L12 3z"/><path d="M12 10v4"/><path d="M12 17.5v.5"/>',
  check: '<path d="m4 12.5 5 5L20 6.5"/>',
  mic: '<rect x="9" y="2.5" width="6" height="11" rx="3"/><path d="M5 11a7 7 0 0 0 14 0"/><path d="M12 18.5V22"/>',
  micOff: '<path d="M9 6v4a3 3 0 0 0 4.7 2.5"/><path d="M15 9V5a3 3 0 0 0-5.6-1.5"/><path d="M5 11a7 7 0 0 0 10.7 6"/><path d="M12 18.5V22"/><path d="m3 3 18 18"/>',
  stop: '<rect x="6" y="6" width="12" height="12" rx="2"/>',
  play: '<path d="m7 4.5 12 7.5-12 7.5v-15z"/>',
  copy: '<rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>',
  trash: '<path d="M3 6h18"/><path d="M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6"/><path d="M10 11v6"/><path d="M14 11v6"/>',
  info: '<circle cx="12" cy="12" r="9.5"/><path d="M12 11v5"/><path d="M12 8v.5"/>',
  refresh: '<path d="M21 12a9 9 0 1 1-2.6-6.3"/><path d="M21 3v6h-6"/>',
  cpu: '<rect x="6" y="6" width="12" height="12" rx="2"/><rect x="10" y="10" width="4" height="4"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3M5 5l2 2M17 17l2 2M19 5l-2 2M7 17l-2 2"/>',
  speaker: '<path d="M4 9v6h4l5 4V5L8 9H4z"/><path d="M16 9a4 4 0 0 1 0 6"/><path d="M18.5 6.5a8 8 0 0 1 0 11"/>',
  ear: '<path d="M8 20a4 4 0 0 1-1-3c0-2 1-3 1-6a5 5 0 0 1 10 0c0 1.5-.5 2.5-1 3.5"/><path d="M11 20a1.5 1.5 0 0 1-1-1.5c0-1 .5-1.5.5-2.5a2.5 2.5 0 0 1 5 0"/>',
  chart: '<path d="M3 3v18h18"/><path d="m7 14 4-4 3 3 5-6"/>',
  gauge: '<path d="M12 21a9 9 0 1 1 9-9"/><path d="M12 12l4.5-4.5"/><circle cx="12" cy="12" r="1.6"/>',
  clock: '<circle cx="12" cy="12" r="9.5"/><path d="M12 7v5l3.5 2"/>',
  db: '<ellipse cx="12" cy="5.5" rx="8" ry="3"/><path d="M4 5.5V18c0 1.7 3.6 3 8 3s8-1.3 8-3V5.5"/><path d="M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/>',
  layers: '<path d="m12 2 9 5-9 5-9-5 9-5z"/><path d="m3 12 9 5 9-5"/><path d="m3 17 9 5 9-5"/>',
  shield: '<path d="M12 2 4 5.5V11c0 5 3.4 9.4 8 11 4.6-1.6 8-6 8-11V5.5L12 2z"/>',
  x: '<path d="m5 5 14 14"/><path d="m19 5-14 14"/>',
  filter: '<path d="M3 5h18l-7 8v6l-4 2v-8L3 5z"/>',
  pause: '<rect x="6" y="4" width="4" height="16" rx="1"/><rect x="14" y="4" width="4" height="16" rx="1"/>',
  bolt: '<path d="M13 2 4 14h6l-1 8 9-12h-6l1-8z"/>',
  brain: '<path d="M9.5 2.5A3.5 3.5 0 0 0 6 6c-2 .5-3.5 2.3-3.5 4.5 0 1.2.5 2.3 1.2 3.1A4.5 4.5 0 0 0 6 21.5c1 0 2-.3 2.7-1"/><path d="M14.5 2.5A3.5 3.5 0 0 1 18 6c2 .5 3.5 2.3 3.5 4.5 0 1.2-.5 2.3-1.2 3.1A4.5 4.5 0 0 1 18 21.5c-1 0-2-.3-2.7-1"/><path d="M12 2.5v19"/>',
  target: '<circle cx="12" cy="12" r="9.5"/><circle cx="12" cy="12" r="5.5"/><circle cx="12" cy="12" r="1.5"/>',
  list: '<path d="M8 6h13"/><path d="M8 12h13"/><path d="M8 18h13"/><path d="M3.5 6h.5"/><path d="M3.5 12h.5"/><path d="M3.5 18h.5"/>',
  flame: '<path d="M12 2s5 4.5 5 9.5a5 5 0 0 1-10 0c0-2 1-3.5 1-3.5s0 2 1.5 2S12 2 12 2z"/><path d="M12 22a6.5 6.5 0 0 0 6.5-6.5c0-1.5-.5-2.8-1.2-4"/>',
  key: '<circle cx="7.5" cy="15.5" r="4"/><path d="m10.5 12.5 8-8"/><path d="m15 6 3 3"/><path d="m18 3 3 3"/>',
  book: '<path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20V2H6.5A2.5 2.5 0 0 0 4 4.5v15z"/><path d="M4 19.5A2.5 2.5 0 0 0 6.5 22H20v-5"/>',
  puzzle: '<path d="M10 3.5a1.8 1.8 0 1 1 3.5 0V5h4a1.5 1.5 0 0 1 1.5 1.5v3.5h1.5a1.8 1.8 0 1 1 0 3.5H19v4a1.5 1.5 0 0 1-1.5 1.5h-4v-1.5a1.8 1.8 0 1 0-3.5 0V19h-4A1.5 1.5 0 0 1 4.5 17.5v-4H6a1.8 1.8 0 1 0 0-3.5H4.5v-3.5A1.5 1.5 0 0 1 6 5h4V3.5z"/>',
  search: '<circle cx="11" cy="11" r="7.5"/><path d="m21 21-4.5-4.5"/>',
  logout: '<path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4"/><path d="m16 17 5-5-5-5"/><path d="M21 12H9"/>',
  heart: '<path d="M12 20.5s-8.5-5-8.5-11A4.5 4.5 0 0 1 12 6.5a4.5 4.5 0 0 1 8.5 3c0 6-8.5 11-8.5 11z"/>',
  menu: '<path d="M3 6h18"/><path d="M3 12h18"/><path d="M3 18h18"/>',
  sun: '<circle cx="12" cy="12" r="4.5"/><path d="M12 2v2.5M12 19.5V22M2 12h2.5M19.5 12H22M4.6 4.6l1.8 1.8M17.6 17.6l1.8 1.8M19.4 4.6l-1.8 1.8M6.4 17.6l-1.8 1.8"/>',
  moon: '<path d="M20 14.5A8.5 8.5 0 0 1 9.5 4 8.5 8.5 0 1 0 20 14.5z"/>',
  globe: '<circle cx="12" cy="12" r="9.5"/><path d="M2.5 12h19"/><path d="M12 2.5a14 14 0 0 1 0 19 14 14 0 0 1 0-19z"/>',
  send: '<path d="m22 2-11 11"/><path d="M22 2 15 22l-4-9-9-4 20-7z"/>',
  cloud: '<path d="M17.5 19a4.5 4.5 0 1 0-1-8.9A6 6 0 0 0 4.7 12 4 4 0 0 0 6 19.9h11.5z"/>',
  settings: '<circle cx="12" cy="12" r="3.2"/><path d="M19.4 15a1.7 1.7 0 0 0 .3 1.9l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.9-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.9.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.9 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.9l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.9.3h.1a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5h.1a1.7 1.7 0 0 0 1.9-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.9v.1a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z"/>',
  monitor: '<rect x="2.5" y="4" width="19" height="13" rx="2"/><path d="M8 21h8"/><path d="M12 17v4"/>',
  history: '<path d="M3 12a9 9 0 1 0 3-6.7"/><path d="M3 3v6h6"/><path d="M12 7v5l3.5 2"/>',
  box: '<path d="m12 2 9 5v10l-9 5-9-5V7l9-5z"/><path d="m3 7 9 5 9-5"/><path d="M12 12v10"/>',
  grad: '<path d="M22 10 12 5 2 10l10 5 10-5z"/><path d="M6 12v5c0 1.5 2.7 3 6 3s6-1.5 6-3v-5"/>',
  card: '<rect x="2.5" y="5" width="19" height="14" rx="2"/><path d="M2.5 10h19"/>',
  plus: '<path d="M12 5v14"/><path d="M5 12h14"/>',
  edit: '<path d="M17 3a2.8 2.8 0 1 1 4 4L7.5 20.5 2 22l1.5-5.5L17 3z"/>',
  eye: '<path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7-10-7-10-7z"/><circle cx="12" cy="12" r="3"/>',
  code: '<path d="m8 6-6 6 6 6"/><path d="m16 6 6 6-6 6"/><path d="m13 4-2 16"/>',
  server: '<rect x="3" y="3.5" width="18" height="7" rx="1.5"/><rect x="3" y="13.5" width="18" height="7" rx="1.5"/><path d="M7 7h.5M7 17h.5"/>',
  save: '<path d="M19 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11l5 5v11a2 2 0 0 1-2 2z"/><polyline points="17 21 17 13 7 13 7 21"/><polyline points="7 3 7 8 15 8"/>',
};

export function icon(name, size = 18) {
  const path = ICON_PATHS[name] || ICON_PATHS.info;
  const span = document.createElement("span");
  span.className = "ico";
  span.style.display = "inline-flex";
  span.innerHTML =
    `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" ` +
    `stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${path}</svg>`;
  return span;
}

/* ------------------------------ المنسّقات ------------------------------ */

export function fmtNum(value, digits = 2) {
  const n = Number(value);
  if (!Number.isFinite(n)) return "—";
  return n.toLocaleString("en-US", { maximumFractionDigits: digits, minimumFractionDigits: 0 });
}

export function fmtMB(mb) {
  const n = Number(mb);
  if (!Number.isFinite(n) || n <= 0) return "0 MB";
  if (n >= 1024) return `${(n / 1024).toFixed(2)} GB`;
  return `${n.toFixed(1)} MB`;
}

export function fmtGB(gb) {
  const n = Number(gb);
  if (!Number.isFinite(n) || n <= 0) return "—";
  return `${n.toFixed(1)} GB`;
}

export function fmtPct(fraction) {
  const n = Number(fraction);
  if (!Number.isFinite(n)) return "—";
  return `${Math.round(Math.min(1, Math.max(0, n)) * 100)}%`;
}

export function fmtMs(ms) {
  const n = Number(ms);
  if (!Number.isFinite(n) || n === 0) return "—";
  return `${n.toFixed(1)} ms`;
}

function two(n) { return String(n).padStart(2, "0"); }

export function fmtTime(ts) {
  if (!ts) return "—";
  const d = new Date(Number(ts) < 1e12 ? Number(ts) * 1000 : Number(ts));
  if (Number.isNaN(d.getTime())) return "—";
  return `${d.getFullYear()}-${two(d.getMonth() + 1)}-${two(d.getDate())} ${two(d.getHours())}:${two(d.getMinutes())}:${two(d.getSeconds())}`;
}

/** نص نسبي — يُبنى حسب اللغة الحالية عبر النص المزدوج. */
export function fmtRelative(ts, S) {
  if (!ts) return "—";
  const tr = typeof S === "function" ? S : defaultS;
  const diff = (Date.now() - (Number(ts) < 1e12 ? Number(ts) * 1000 : Number(ts))) / 1000;
  if (diff < 5) return tr("الآن", "now");
  const units = [
    [60, "ثانية", "s"],
    [60, "دقيقة", "m"],
    [24, "ساعة", "h"],
    [7, "يوم", "d"],
  ];
  let value = Math.floor(diff);
  let label = tr("ثانية", "sec");
  for (const [div, ar, en] of units) {
    label = tr(ar, en);
    if (value < div) break;
    value = Math.floor(value / div);
  }
  if (value >= 7 && label === tr("يوم", "d")) return fmtTime(ts).slice(0, 10);
  return tr(`قبل ${value} ${label}`, `${value} ${label} ago`);
}

export function fmtClock(ts) {
  const d = new Date(Number(ts) * 1000);
  if (Number.isNaN(d.getTime())) return "—";
  return `${two(d.getHours())}:${two(d.getMinutes())}:${two(d.getSeconds())}`;
}

export function fmtDuration(seconds, S) {
  const n = Number(seconds);
  if (!Number.isFinite(n)) return "—";
  const tr = typeof S === "function" ? S : defaultS;
  const total = Math.round(n);
  const m = Math.floor(total / 60);
  const s = total % 60;
  if (m > 0) return tr(`${m} د ${s} ث`, `${m}m ${s}s`);
  return tr(`${s} ث`, `${s}s`);
}

export function clamp(v, min, max) {
  return Math.min(max, Math.max(min, v));
}

export function encodeURIComponentSafe(v) {
  try { return encodeURIComponent(String(v)); } catch { return String(v); }
}

/* ------------------------------ التخزين المحلي ------------------------------ */

export function saveLocal(key, value) {
  try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* ignore */ }
}

export function loadLocal(key, fallback = null) {
  try {
    const raw = localStorage.getItem(key);
    return raw === null ? fallback : JSON.parse(raw);
  } catch { return fallback; }
}

export function removeLocal(key) {
  try { localStorage.removeItem(key); } catch { /* ignore */ }
}

/* ------------------------------ أدوات مساعدة ------------------------------ */

export function copyText(text) {
  const done = () => true;
  if (navigator.clipboard && window.isSecureContext) {
    return navigator.clipboard.writeText(text).then(done, () => fallbackCopy(text));
  }
  return Promise.resolve(fallbackCopy(text));
}

function fallbackCopy(text) {
  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.append(ta);
    ta.select();
    const ok = document.execCommand("copy");
    ta.remove();
    return ok;
  } catch { return false; }
}

/** زر مشغول: يعطّله ويعرض دوارًا + نصًا أثناء التنفيذ. */
export function setBusy(button, busy, busyText) {
  if (!button) return;
  if (busy) {
    if (!button.dataset.origHtml) button.dataset.origHtml = button.innerHTML;
    button.disabled = true;
    button.innerHTML = "";
    const spin = document.createElement("span");
    spin.className = "spin sm";
    button.append(spin, document.createTextNode(busyText || "…"));
  } else {
    button.disabled = false;
    if (button.dataset.origHtml) {
      button.innerHTML = button.dataset.origHtml;
      delete button.dataset.origHtml;
    }
  }
}
