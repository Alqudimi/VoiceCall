/* ============================================================
   analytics.js — مركز التحليلات (صفحة مستقلة MPA)
   ------------------------------------------------------------
   - بلاطات ملخص + 6 رسوم بيانية SVG مبنية على بيانات حقيقية:
     /api/convert/history?limit=200 + /api/training/runs
     + /api/optimizer/sessions
   - جدول تجارب التدريب مع أفضل نقطة لكل تجربة ورابط HF
   - تصدير CSV (مع BOM) / JSON لسجل التحويلات
   ============================================================ */

import { S } from "../core/i18n.js";
import { initShell } from "../core/shell.js";
import { get } from "../core/api.js";
import { toast } from "../core/ui.js";
import { el, icon, fmtNum, fmtTime, fmtDuration, setBusy } from "../core/dom.js";
import { chartShell, lineChart, barChart, doughnutChart } from "../core/charts.js";

const HISTORY_LIMIT = 200;

const root = initShell();

/* ------------------------------ بناء الهيكل ------------------------------ */

const csvBtn = el("button", { class: "btn ghost", id: "an-export-csv", type: "button" }, [
  icon("download", 16), S("تصدير CSV", "Export CSV"),
]);
const jsonBtn = el("button", { class: "btn ghost", id: "an-export-json", type: "button" }, [
  icon("download", 16), S("تصدير JSON", "Export JSON"),
]);
const refreshBtn = el("button", { class: "btn primary", id: "an-refresh", type: "button" }, [
  icon("refresh", 16), S("تحديث", "Refresh"),
]);

root.append(
  el("div", { class: "page-head" }, [
    el("div", { class: "page-head-text" }, [
      el("div", { class: "page-title" }, [
        el("span", { class: "title-ico" }, [icon("chart", 22)]),
        S("مركز التحليلات", "Analytics"),
      ]),
      el("div", { class: "page-sub" }, [
        S(
          "تحليلات موحّدة لكل نشاط التحويل والتدريب والتحسين الذكي — مبنية على بياناتك الفعلية المخزنة محليًا.",
          "Unified analytics over all conversion, training and optimizer activity — built from your actual locally stored data.",
        ),
      ]),
    ]),
    el("div", { class: "page-actions" }, [csvBtn, jsonBtn, refreshBtn]),
  ]),

  /* بلاطات الملخص */
  el("div", { class: "tiles", id: "an-tiles" }),

  /* شبكة الرسوم البيانية 2×3 */
  el("div", { class: "grid cols-3", id: "an-charts" }),
);

/* ------------------------------ بطاقات الرسوم ------------------------------ */

const chartsGrid = document.getElementById("an-charts");

function chartCard(ico, title, sub) {
  const shell = chartShell(240);
  chartsGrid.append(el("div", { class: "card", style: "gap:var(--sp-3)" }, [
    el("div", { class: "row tight", style: "align-items:flex-start" }, [
      el("span", { class: "card-ico" }, [icon(ico, 15)]),
      el("div", { class: "stack tight", style: "gap:1px;min-width:0" }, [
        el("div", { style: "font-weight:800" }, [title]),
        sub ? el("div", { class: "card-sub" }, [sub]) : null,
      ]),
    ]),
    shell.wrap,
  ]));
  return shell;
}

const activityShell = chartCard(
  "chart",
  S("نشاط التحويل — آخر ١٤ يومًا", "Conversion activity — last 14 days"),
  S("عدد التحويلات اليومي", "Daily conversion count"),
);
const rtfShell = chartCard(
  "bolt",
  S("توزيع سرعة التحويل (RTF)", "Conversion speed distribution (RTF)"),
  S("أقل = أسرع من الزمن الحقيقي", "Lower = faster than realtime"),
);
const f0Shell = chartCard(
  "wave",
  S("طرق استخراج النغمة المستخدمة", "Pitch extraction methods used"),
  S("حصص f0 عبر السجل", "f0 shares across history"),
);
const optShell = chartCard(
  "brain",
  S("تقدّم المحسّن — أفضل مركّب لكل جلسة", "Optimizer progress — best composite per session"),
  S("آخر ١٠ جلسات تحسين", "Last 10 optimizer sessions"),
);
const durationsShell = chartCard(
  "clock",
  S("أطول التحويلات", "Longest conversions"),
  S("مدة الصوت الأصلية بالثواني", "Source audio duration in seconds"),
);
const settingsShell = chartCard(
  "settings",
  S("متوسط قيم المعاملات المستخدمة", "Mean parameter values used"),
  "index_rate · rms_mix_rate · protect",
);

const charts = {};

function plot(shell, key, make) {
  if (charts[key]) { try { charts[key].destroy(); } catch { /* ignore */ } }
  charts[key] = make(shell.setHost());
}

function plotEmpty(shell, key, message) {
  if (charts[key]) { try { charts[key].destroy(); } catch { /* ignore */ } }
  charts[key] = null;
  shell.setEmpty(message);
}

/* ------------------------------ بطاقة تجارب التدريب ------------------------------ */

const runsBody = el("div", { class: "card-body" });

root.append(el("div", { class: "card", id: "an-runs" }, [
  el("div", { class: "card-head" }, [
    el("div", { class: "card-title" }, [
      el("span", { class: "card-ico" }, [icon("grad", 17)]),
      S("تجارب التدريب", "Training Runs"),
    ]),
    el("div", { class: "card-tools" }, [
      el("a", { class: "btn ghost sm", href: "/training" }, [icon("flame", 14), S("إدارة التدريب", "Manage")]),
    ]),
  ]),
  el("div", { class: "card-sub" }, [
    S("كل تجربة مع دورتها الحالية وأفضل نقطة حفظ حسب المقياس المركّب.", "Each run with its current epoch and best checkpoint by composite score."),
  ]),
  runsBody,
]));

/* ------------------------------ البيانات ------------------------------ */

let historyRows = [];
let runsRows = [];
let optSessions = [];

function dayKeyOf(ts) {
  if (!ts) return "";
  const d = new Date(Number(ts) < 1e12 ? Number(ts) * 1000 : Number(ts));
  if (Number.isNaN(d.getTime())) return "";
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
}

function rtfs() {
  return historyRows
    .map((r) => r.realtime_factor)
    .filter((x) => x != null && Number.isFinite(x));
}

/* ------------------------------ البلاطات ------------------------------ */

function renderTiles() {
  const box = document.getElementById("an-tiles");
  if (!box) return;
  box.replaceChildren();

  const totalDur = historyRows.reduce((a, r) => a + (Number(r.duration_s) || 0), 0);
  const rtfList = rtfs();
  const avgRtf = rtfList.length ? rtfList.reduce((a, b) => a + b, 0) / rtfList.length : null;
  const totalSize = historyRows.reduce((a, r) => a + (Number(r.size_mb) || 0), 0);

  const tiles = [
    [String(historyRows.length), S("تحويلات مسجّلة", "Recorded conversions")],
    [fmtDuration(totalDur, S), S("إجمالي مدة الصوت", "Total audio duration")],
    [avgRtf != null ? `×${fmtNum(avgRtf, 2)}` : "—", S("متوسط عامل الزمن الحقيقي", "Avg realtime factor")],
    [historyRows.length ? `${fmtNum(totalSize, 1)} MB` : "—", S("حجم النتائج", "Output size")],
    [String(runsRows.length), S("تجارب تدريب", "Training runs")],
    [String(optSessions.length), S("جلسات تحسين ذكي", "Optimizer sessions")],
  ];

  for (const [value, label] of tiles) {
    box.append(el("div", { class: "tile" }, [
      el("span", { class: "t-value" }, [value]),
      el("span", { class: "t-label" }, [label]),
    ]));
  }
}

/* ------------------------------ الرسوم البيانية ------------------------------ */

function renderCharts() {
  /* 1) نشاط آخر ١٤ يومًا */
  if (historyRows.length) {
    const now = new Date();
    const days = [];
    const counts = [];
    for (let i = 13; i >= 0; i--) {
      const d = new Date(now);
      d.setDate(d.getDate() - i);
      const key = dayKeyOf(d.getTime());
      days.push(key.slice(5));
      counts.push(historyRows.filter((r) => dayKeyOf(r.created_at) === key).length);
    }
    plot(activityShell, "activity", (host) => barChart(host, days, [
      { label: S("تحويلات", "conversions"), data: counts, color: "#5aa2e8" },
    ]));
  } else {
    plotEmpty(activityShell, "activity",
      S("لا توجد تحويلات بعد — ابدأ من صفحة تحويل الملفات", "No conversions yet — start from the Convert page"));
  }

  /* 2) مدرّج توزيع RTF */
  const rtfList = rtfs();
  if (rtfList.length) {
    const buckets = [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, Infinity];
    const labels = ["<0.25", "0.25-0.5", "0.5-0.75", "0.75-1", "1-1.5", "1.5-2", "2-3", "3+"];
    const hist = new Array(buckets.length - 1).fill(0);
    for (const rtf of rtfList) {
      for (let i = 0; i < buckets.length - 1; i++) {
        if (rtf >= buckets[i] && rtf < buckets[i + 1]) { hist[i] += 1; break; }
      }
    }
    plot(rtfShell, "rtf", (host) => barChart(host, labels, [
      { label: S("عدد التحويلات", "count"), data: hist, color: "#3ecf8e" },
    ]));
  } else {
    plotEmpty(rtfShell, "rtf", S("لا توجد قياسات سرعة بعد", "No speed measurements yet"));
  }

  /* 3) حصص طرق f0 */
  const f0counts = {};
  for (const r of historyRows) {
    const m = r.settings?.f0_method || "—";
    f0counts[m] = (f0counts[m] || 0) + 1;
  }
  const f0keys = Object.keys(f0counts);
  if (f0keys.length) {
    plot(f0Shell, "f0", (host) => doughnutChart(host, f0keys,
      f0keys.map((k) => f0counts[k]),
      ["#5aa2e8", "#e8b34c", "#39c5cf", "#8496bd"]));
  } else {
    plotEmpty(f0Shell, "f0", S("لا توجد إعدادات مسجّلة", "No recorded settings yet"));
  }

  /* 4) تقدّم المحسّن عبر آخر ١٠ جلسات مكتملة */
  const withBest = optSessions.filter((s) => s.best_composite != null).slice(-10);
  if (withBest.length) {
    plot(optShell, "opt", (host) => lineChart(host,
      withBest.map((s) => (s.updated_at ? fmtTime(s.updated_at).slice(5, 10) : "#")),
      [{
        label: S("أفضل مركّب", "best composite"),
        data: withBest.map((s) => Number(Number(s.best_composite).toFixed(4))),
        color: "#a882e8",
        fill: true,
      }],
      {}));
  } else {
    plotEmpty(optShell, "opt", S("لا توجد جلسات محسّن مكتملة بعد", "No completed optimizer sessions yet"));
  }

  /* 5) أطول ١٠ تحويلات */
  const longest = [...historyRows]
    .filter((r) => r.duration_s)
    .sort((a, b) => b.duration_s - a.duration_s)
    .slice(0, 10)
    .reverse();
  if (longest.length) {
    plot(durationsShell, "dur", (host) => barChart(host,
      longest.map((r) => String(r.file || "").replace(/\.wav$/, "").slice(-18)),
      [{ label: S("ثوانٍ", "seconds"), data: longest.map((r) => Number(Number(r.duration_s).toFixed(1))), color: "#e8637d" }]));
  } else {
    plotEmpty(durationsShell, "dur", S("لا توجد مدد مسجّلة", "No recorded durations yet"));
  }

  /* 6) متوسط قيم المعاملات */
  const avg = (key) => {
    const vals = historyRows
      .map((r) => r.settings?.[key])
      .filter((v) => typeof v === "number" && Number.isFinite(v));
    return vals.length ? Number((vals.reduce((a, b) => a + b, 0) / vals.length).toFixed(2)) : null;
  };
  const meanVals = [avg("index_rate"), avg("rms_mix_rate"), avg("protect")];
  if (meanVals.some((v) => v != null)) {
    plot(settingsShell, "set", (host) => barChart(host,
      ["index_rate", "rms_mix_rate", "protect"],
      [{ label: S("المتوسط", "mean"), data: meanVals, color: "#39c5cf" }]));
  } else {
    plotEmpty(settingsShell, "set", S("لا توجد إعدادات مسجّلة", "No recorded settings yet"));
  }
}

/* ------------------------------ جدول تجارب التدريب ------------------------------ */

function renderRuns() {
  runsBody.replaceChildren();

  if (!runsRows.length) {
    runsBody.append(el("div", { class: "empty-state" }, [
      icon("grad", 26),
      el("div", { class: "es-title" }, [S("لا توجد تجارب تدريب بعد", "No training runs yet")]),
      el("div", { class: "es-hint" }, [
        S("ابدأ تجربة من صفحة التدريب وستظهر هنا مع أفضل نقاط حفظها.",
          "Start a run from the Training page and it will appear here with its best checkpoints."),
      ]),
      el("a", { class: "btn primary sm", href: "/training" }, [S("الذهاب إلى التدريب", "Go to Training")]),
    ]));
    return;
  }

  const tbody = el("tbody");
  for (const run of runsRows) {
    const best = run.best
      ? S(`دورة ${run.best.epoch} — ${fmtNum(run.best.score, 4)}`, `E${run.best.epoch} — ${fmtNum(run.best.score, 4)}`)
      : "—";
    tbody.append(el("tr", {}, [
      el("td", { class: "latin" }, [run.experiment || "—"]),
      el("td", { class: "num" }, [String(run.epoch ?? "—")]),
      el("td", { class: "num" }, [String(run.global_step ?? "—")]),
      el("td", { class: "num" }, [best]),
      el("td", {}, [
        run.hf_url
          ? el("a", { href: run.hf_url, target: "_blank", rel: "noopener" }, [S("الرابط", "Link")])
          : "—",
      ]),
      el("td", { class: "num" }, [run.updated_at ? fmtTime(run.updated_at) : "—"]),
    ]));
  }

  runsBody.append(el("div", { class: "table-wrap" }, [
    el("table", { class: "tbl" }, [
      el("thead", {}, [el("tr", {}, [
        el("th", {}, [S("التجربة", "Experiment")]),
        el("th", {}, [S("الدورة", "Epoch")]),
        el("th", {}, [S("الخطوات", "Steps")]),
        el("th", {}, [S("أفضل نموذج", "Best")]),
        el("th", {}, ["HuggingFace"]),
        el("th", {}, [S("آخر تحديث", "Updated")]),
      ])]),
      tbody,
    ]),
  ]));
}

/* ------------------------------ التصدير ------------------------------ */

function downloadBlob(name, blob) {
  const url = URL.createObjectURL(blob);
  const a = el("a", { href: url, download: name });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

function toCsv(rows) {
  if (!rows.length) return "";
  const cols = ["id", "file", "created_at", "duration_s", "processing_s", "realtime_factor", "size_mb", "settings"];
  const esc = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
  const lines = [cols.join(",")];
  for (const r of rows) {
    lines.push([
      r.id, r.file, r.created_at, r.duration_s, r.processing_s,
      r.realtime_factor, r.size_mb, JSON.stringify(r.settings || {}),
    ].map(esc).join(","));
  }
  return lines.join("\n");
}

function exportData(kind) {
  if (!historyRows.length) {
    toast(S("لا توجد بيانات للتصدير بعد", "No data to export yet"), "warn");
    return;
  }
  if (kind === "csv") {
    downloadBlob(`conversions-${Date.now()}.csv`,
      new Blob(["\uFEFF" + toCsv(historyRows)], { type: "text/csv;charset=utf-8" }));
  } else {
    downloadBlob(`conversions-${Date.now()}.json`,
      new Blob([JSON.stringify(historyRows, null, 2)], { type: "application/json" }));
  }
  toast(S("تم تصدير البيانات", "Data exported"), "ok");
}

csvBtn.addEventListener("click", () => exportData("csv"));
jsonBtn.addEventListener("click", () => exportData("json"));

/* ------------------------------ التحميل ------------------------------ */

async function loadAll(notify = false) {
  const [historyRes, runsRes, sessionsRes] = await Promise.allSettled([
    get(`/convert/history?limit=${HISTORY_LIMIT}`),
    get("/training/runs"),
    get("/optimizer/sessions"),
  ]);

  historyRows = historyRes.status === "fulfilled" && Array.isArray(historyRes.value)
    ? historyRes.value : [];
  runsRows = runsRes.status === "fulfilled" && Array.isArray(runsRes.value)
    ? runsRes.value : [];
  optSessions = sessionsRes.status === "fulfilled" && Array.isArray(sessionsRes.value?.sessions)
    ? sessionsRes.value.sessions : [];

  renderTiles();
  renderRuns();
  renderCharts();

  if (notify) toast(S("تم تحديث التحليلات", "Analytics refreshed"), "ok");
}

refreshBtn.addEventListener("click", async () => {
  setBusy(refreshBtn, true);
  try {
    await loadAll(true);
  } finally {
    setBusy(refreshBtn, false);
  }
});

window.addEventListener("pagehide", () => {
  for (const key of Object.keys(charts)) {
    try { charts[key]?.destroy(); } catch { /* ignore */ }
    charts[key] = null;
  }
}, { once: true });

/* التحميل الأولي */
await loadAll();
