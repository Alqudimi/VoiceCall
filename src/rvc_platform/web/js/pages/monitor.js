/* ============================================================
   monitor.js — مراقب النظام الحي (صفحة مستقلة MPA)
   ------------------------------------------------------------
   - مقاييس CPU / RAM / VRAM / القرص الحر (آخر عينة)
   - مخططات زمنية بنوافذ ١٥ د → ٢٤ س من /api/system/metrics
   - بطاقة حالة المنصة (محرك/أحمال/جامع القياسات)
   - تحديث حي عبر SSE (حدث metrics) مع استقصاء احتياطي
   ============================================================ */

import { S } from "../core/i18n.js";
import { initShell } from "../core/shell.js";
import { bus, get, liveData, ENGINE_LABELS, TRAIN_STATES } from "../core/api.js";
import { toast } from "../core/ui.js";
import {
  el, icon, fmtMB, fmtGB, fmtNum, fmtPct, fmtClock, fmtRelative, clamp, setBusy,
} from "../core/dom.js";
import { chartShell, lineChart } from "../core/charts.js";

const WINDOWS = [
  { label: S("١٥ دقيقة", "15 min"), value: 15 * 60 },
  { label: S("ساعة", "1 hour"), value: 3600 },
  { label: S("٦ ساعات", "6 hours"), value: 6 * 3600 },
  { label: S("٢٤ ساعة", "24 hours"), value: 24 * 3600 },
];

let windowS = 3600;

const root = initShell();

/* ------------------------------ بناء الهيكل ------------------------------ */

const livePill = el("span", { class: "badge ok dot", id: "mon-live" }, [S("تحديث مباشر", "Live updates")]);
const updatedPill = el("span", { class: "badge idle", id: "mon-updated" }, ["—"]);
const refreshBtn = el("button", { class: "btn primary", id: "mon-refresh", type: "button" }, [
  icon("refresh", 16), S("تحديث", "Refresh"),
]);

root.append(
  el("div", { class: "page-head" }, [
    el("div", { class: "page-head-text" }, [
      el("div", { class: "page-title" }, [
        el("span", { class: "title-ico" }, [icon("monitor", 22)]),
        S("مراقب النظام", "System Monitor"),
      ]),
      el("div", { class: "page-sub" }, [
        S(
          "قياسات المعالج والذاكرة وكرت الرسوم تُجمع كل ٥ ثوانٍ وتبقى ٢٤ ساعة — تصل مباشرة عبر البث الحي (SSE).",
          "CPU, memory and GPU readings collected every 5 seconds and kept for 24 hours — streamed live over SSE.",
        ),
      ]),
    ]),
    el("div", { class: "page-actions" }, [livePill, updatedPill, refreshBtn]),
  ]),
);

/* ------------------------------ بطاقة المقاييس ------------------------------ */

const gaugeGrid = el("div", { class: "grid cols-4", id: "mon-gauges" });

root.append(el("div", { class: "card", id: "mon-gauges-card" }, [
  el("div", { class: "card-head" }, [
    el("div", { class: "card-title" }, [
      el("span", { class: "card-ico" }, [icon("cpu", 17)]),
      S("الموارد الآن", "Resources now"),
    ]),
    el("div", { class: "card-sub" }, [
      S("آخر عينة من جامع القياسات على الخادم.", "Latest sample from the server-side metrics collector."),
    ]),
  ]),
  gaugeGrid,
]));

function makeGauge(id, title, iconName) {
  const value = el("span", { class: "gauge-value" }, ["—"]);
  const box = el("div", { class: "gauge", id: `g-${id}` }, [
    el("div", { class: "gauge-top" }, [
      el("span", { class: "gauge-title row tight", style: "gap:6px" }, [icon(iconName, 15), title]),
      value,
    ]),
    el("div", { class: "progress thin" }, [el("span", { class: "bar", style: "width:0%" })]),
    el("div", { class: "gauge-foot" }, ["—"]),
  ]);
  gaugeGrid.append(box);
  return box;
}

const gCpu = makeGauge("cpu", S("المعالج (CPU)", "CPU"), "cpu");
const gRam = makeGauge("ram", S("الذاكرة (RAM)", "RAM"), "layers");
const gVram = makeGauge("vram", S("كرت الرسوم (VRAM)", "VRAM"), "gauge");
const gDisk = makeGauge("disk", S("القرص الحر", "Free disk"), "db");

function setGauge(box, pct, valueText, footText, invert = false) {
  const p = clamp(Number(pct) || 0, 0, 100);
  const prog = box.querySelector(".progress");
  const bar = box.querySelector(".bar");
  const value = box.querySelector(".gauge-value");
  const foot = box.querySelector(".gauge-foot");
  bar.style.width = `${invert ? 100 - p : p}%`;
  prog.classList.toggle("warn", p > 65 && p <= 85);
  prog.classList.toggle("danger", p > 85);
  value.textContent = valueText;
  foot.textContent = footText || "—";
}

/* ------------------------------ بطاقة السلاسل الزمنية ------------------------------ */

const winRow = el("div", { class: "row tight", role: "group", "aria-label": S("نافذة العرض الزمني", "Time window") });
const winButtons = new Map();

function selectWindow(value) {
  windowS = value;
  for (const [v, btn] of winButtons) {
    btn.className = `btn sm ${v === value ? "primary" : "ghost"}`;
  }
  refreshSeries();
}

for (const w of WINDOWS) {
  const btn = el("button", {
    class: `btn sm ${w.value === windowS ? "primary" : "ghost"}`,
    type: "button",
    onclick: () => selectWindow(w.value),
  }, [w.label]);
  winButtons.set(w.value, btn);
  winRow.append(btn);
}

const seriesGrid = el("div", { class: "grid cols-2" });

function seriesCard(title) {
  const shell = chartShell(230);
  seriesGrid.append(el("div", { class: "card", style: "gap:var(--sp-2)" }, [
    el("div", { style: "font-weight:800" }, [title]),
    shell.wrap,
  ]));
  return shell;
}

const cpuShell = seriesCard(S("استخدام المعالج %", "CPU usage %"));
const memShell = seriesCard(S("الذاكرة (GB)", "Memory (GB)"));

root.append(el("div", { class: "card", id: "mon-charts" }, [
  el("div", { class: "card-head" }, [
    el("div", { class: "card-title" }, [
      el("span", { class: "card-ico" }, [icon("chart", 17)]),
      S("الاتجاه الزمني", "Time series"),
    ]),
    el("div", { class: "card-tools" }, [winRow]),
  ]),
  seriesGrid,
]));

let cpuChart = null;
let memChart = null;

function destroyCharts() {
  if (cpuChart) { try { cpuChart.destroy(); } catch { /* ignore */ } cpuChart = null; }
  if (memChart) { try { memChart.destroy(); } catch { /* ignore */ } memChart = null; }
}

async function refreshSeries() {
  let samples = null;
  try {
    const data = await get(`/system/metrics?window_s=${windowS}`);
    samples = Array.isArray(data?.samples) ? data.samples : [];
  } catch {
    samples = null;
  }

  if (samples === null || samples.length < 2) {
    destroyCharts();
    const message = samples === null
      ? S("تعذّر جلب السلاسل الزمنية", "Could not fetch the time series")
      : S("لا توجد عينات كافية في هذه النافذة بعد", "Not enough samples in this window yet");
    cpuShell.setEmpty(message);
    memShell.setEmpty(message);
    return;
  }

  const labels = samples.map((s) => fmtClock(s.ts));
  destroyCharts();
  cpuChart = lineChart(cpuShell.setHost(), labels, [
    { label: "CPU %", data: samples.map((s) => (s.cpu ?? null)), color: "#5aa2e8", fill: true },
  ], { yMin: 0, yMax: 100 });

  memChart = lineChart(memShell.setHost(), labels, [
    {
      label: S("RAM مستخدمة", "RAM used"),
      data: samples.map((s) => (s.ram_used_mb != null ? Number((s.ram_used_mb / 1024).toFixed(2)) : null)),
      color: "#e8b34c",
      fill: true,
    },
    {
      label: S("VRAM مستخدمة", "VRAM used"),
      data: samples.map((s) => (s.vram_used_mb != null ? Number((s.vram_used_mb / 1024).toFixed(2)) : null)),
      color: "#e8637d",
      dashed: true,
    },
  ], {});
}

/* ------------------------------ بطاقة حالة المنصة ------------------------------ */

const infoGrid = el("div", { class: "grid cols-3" });

root.append(el("div", { class: "card", id: "mon-info" }, [
  el("div", { class: "card-head" }, [
    el("div", { class: "card-title" }, [
      el("span", { class: "card-ico" }, [icon("server", 17)]),
      S("حالة المنصة", "Platform status"),
    ]),
    el("div", { class: "card-sub" }, [
      S("تفاصيل المحرك والأحمال الجارية وجامع القياسات.", "Engine details, running workloads and the metrics collector."),
    ]),
  ]),
  infoGrid,
]));

function infoBlock(ico, title) {
  const list = el("div", { class: "kv" });
  infoGrid.append(el("div", { class: "stack tight" }, [
    el("div", { class: "row tight", style: "gap:7px;font-weight:800" }, [icon(ico, 15), title]),
    list,
  ]));
  return list;
}

const lEngine = infoBlock("bolt", S("المحرك والنموذج", "Engine & model"));
const lWork = infoBlock("flame", S("أحمال العمل", "Workloads"));
const lColl = infoBlock("db", S("جامع القياسات", "Metrics collector"));

function kv(list, key, value) {
  list.append(el("div", { class: "kv-row" }, [
    el("span", { class: "k" }, [key]),
    el("span", { class: "v" }, [value]),
  ]));
}

/* ------------------------------ التصيير ------------------------------ */

function renderDisk(s) {
  if (s.disk_free_gb == null) return;
  const free = Number(s.disk_free_gb);
  const total = Number(s.disk_total_gb) || 0;
  /* مقياس معكوس: الشريط يعبَّر عن المساحة الحرة وليس المستخدمة */
  const usedPct = total > 0 ? clamp(100 - (free / total) * 100, 0, 100) : 0;
  setGauge(gDisk, usedPct, fmtGB(free), S("المساحة الحرة المتبقية", "Remaining free space"), true);
  if (total <= 0 && free < 20) {
    const prog = gDisk.querySelector(".progress");
    prog?.classList.add(free < 5 ? "danger" : "warn");
  }
}

function renderSample(s) {
  if (!s) return;

  if (s.cpu != null) {
    setGauge(gCpu, s.cpu, `${fmtNum(s.cpu, 1)}%`, S("متوسط كل الأنوية", "Average across all cores"));
  } else {
    setGauge(gCpu, 0, "—", S("psutil غير متاحة", "psutil unavailable"));
  }

  if (s.ram_total_mb) {
    const pct = (s.ram_used_mb / s.ram_total_mb) * 100;
    setGauge(gRam, pct,
      `${fmtMB(s.ram_used_mb)} / ${fmtMB(s.ram_total_mb)}`,
      `${fmtPct(pct / 100)} ${S("من الإجمالي", "of total")}`);
  }

  if (s.vram_total_mb) {
    const pct = (s.vram_used_mb / s.vram_total_mb) * 100;
    setGauge(gVram, pct,
      `${fmtMB(s.vram_used_mb)} / ${fmtMB(s.vram_total_mb)}`,
      `${fmtPct(pct / 100)} ${S("من الإجمالي", "of total")}`);
  } else {
    setGauge(gVram, 0, "—", S("لا يوجد كرت رسوم CUDA", "No CUDA GPU"));
  }

  renderDisk(s);

  const upd = document.getElementById("mon-updated");
  if (upd && s.ts) {
    upd.dataset.ts = String(s.ts);
    upd.textContent = fmtRelative(s.ts, S);
  }
}

function renderSystem(system) {
  if (!system) return;
  lEngine.replaceChildren();
  kv(lEngine, S("حالة المحرك", "Engine status"),
    system.engine_message || ENGINE_LABELS[system.engine] || system.engine || "—");
  kv(lEngine, S("النموذج المحمّل", "Loaded model"),
    el("span", { class: "latin" }, [system.loaded_model?.name || S("لا يوجد", "None")]));
  kv(lEngine, S("الجهاز", "Device"),
    el("span", { class: "latin" }, [`${system.device || "—"}${system.gpu?.name ? ` — ${system.gpu.name}` : ""}`]));
  kv(lEngine, S("الدقة", "Precision"), system.is_half ? "FP16" : "FP32");

  lWork.replaceChildren();
  kv(lWork, S("جلسات البث النشطة", "Realtime sessions"), String(system.realtime_sessions ?? 0));
  kv(lWork, S("حالة التدريب", "Training state"),
    TRAIN_STATES[system.training?.state] || system.training?.state || S("خامل", "Idle"));
  kv(lWork, S("النفق العام", "Public tunnel"),
    system.tunnel?.running ? S("يعمل", "Running") : S("متوقف", "Stopped"));
}

async function renderCollectorStats() {
  try {
    const data = await get("/system/metrics?stats=1");
    const st = data?.stats || {};
    lColl.replaceChildren();
    kv(lColl, S("عدد العينات المحفوظة", "Stored samples"), String(st.samples ?? 0));
    kv(lColl, S("فاصل أخذ العينات", "Sample interval"), `${fmtNum(st.sample_s, 1)} ${S("ثانية", "s")}`);
    kv(lColl, S("مدة الاحتفاظ", "Retention"), S("٢٤ ساعة", "24 hours"));
    kv(lColl, S("قياسات المعالج", "CPU readings"),
      st.psutil ? S("متاحة (psutil)", "Available (psutil)") : S("غير متاحة", "Unavailable"));
  } catch {
    lColl.replaceChildren();
    kv(lColl, S("الحالة", "Status"), S("غير متاح", "Unavailable"));
  }
}

/* ------------------------------ التوصيل الحي ------------------------------ */

const offSse = bus.on("sse", (state) => {
  livePill.className = `badge ${state?.connected ? "ok" : "warn"} dot`;
  livePill.textContent = state?.connected
    ? S("بث مباشر", "Live stream")
    : S("استقصاء احتياطي", "Polling");
});

const offMetrics = liveData(
  "metrics",
  renderSample,
  async () => (await get("/system/metrics?stats=1")).latest,
  5000,
);

const offSystem = bus.on("system", renderSystem);

const seriesTimer = setInterval(() => {
  refreshSeries();
  renderCollectorStats();
}, 30000);

const tickTimer = setInterval(() => {
  const node = document.getElementById("mon-updated");
  if (node && node.dataset.ts) node.textContent = fmtRelative(Number(node.dataset.ts), S);
}, 1000);

async function refreshSystemOnce() {
  try { renderSystem(await get("/system")); } catch { /* chips show it */ }
}

async function refreshLatestOnce() {
  try {
    const data = await get("/system/metrics?stats=1");
    renderSample(data?.latest);
  } catch { /* keep last state */ }
}

refreshBtn.addEventListener("click", async () => {
  setBusy(refreshBtn, true);
  try {
    await Promise.allSettled([refreshSeries(), renderCollectorStats(), refreshSystemOnce(), refreshLatestOnce()]);
    toast(S("تم تحديث المراقب", "Monitor refreshed"), "ok");
  } finally {
    setBusy(refreshBtn, false);
  }
});

window.addEventListener("pagehide", () => {
  offSse();
  offMetrics();
  offSystem();
  clearInterval(seriesTimer);
  clearInterval(tickTimer);
  destroyCharts();
}, { once: true });

/* التحميل الأولي */
await Promise.allSettled([refreshSeries(), renderCollectorStats(), refreshSystemOnce(), refreshLatestOnce()]);
