/* ============================================================
   history.js — صفحة سجل التحويلات
   ------------------------------------------------------------
   - ترقيم وبحث وفرز على الخادم عبر /api/convert/history/paged
   - نظرة عامة (عدد/مدة/حجم/RTF) من stats الاستجابة
   - تشغيل مباشر آمن (?token=) + تفاصيل قابلة للطي لكل صف
   - تنزيل / حذف لكل نتيجة + تصدير CSV لكل المطابقات
   ============================================================ */

import { S } from "../core/i18n.js";
import { initShell } from "../core/shell.js";
import { get, del, getBlob, audioUrl } from "../core/api.js";
import {
  el, clear, icon, fmtNum, fmtMB, fmtTime, fmtDuration, setBusy,
} from "../core/dom.js";
import { toast, confirmDialog } from "../core/ui.js";

const root = initShell();

/* ------------------------------ ثوابت ------------------------------ */

const PAGE_SIZE = 20;

const SORTS = [
  { value: "recent", ar: "الأحدث أولاً", en: "Newest first" },
  { value: "oldest", ar: "الأقدم أولاً", en: "Oldest first" },
  { value: "slowest", ar: "الأبطأ (RTF)", en: "Slowest (RTF)" },
  { value: "fastest", ar: "الأسرع (RTF)", en: "Fastest (RTF)" },
  { value: "longest", ar: "الأطول مدة", en: "Longest duration" },
  { value: "shortest", ar: "الأقصر مدة", en: "Shortest duration" },
];

const SETTINGS_LABELS = {
  pitch_shift: S("النغمة", "Pitch"),
  f0_method: S("طريقة f0", "f0 method"),
  index_rate: S("نسبة الفهرس", "Index rate"),
  rms_mix_rate: S("مزج RMS", "RMS mix"),
  protect: S("حماية", "Protect"),
  denoise: S("إزالة ضجيج", "Denoise"),
  normalize: S("توحيد مستوى", "Normalize"),
  formant_shift: S("الفورمانت", "Formant"),
  auto_pitch: S("نغمة تلقائية", "Auto pitch"),
};

function cssEscape(value) {
  if (window.CSS && CSS.escape) return CSS.escape(value);
  return String(value).replace(/["\\]/g, "\\$&");
}

/* ------------------------------ الحالة ------------------------------ */

let page = 0;            /* صفحة حالية (0-based) */
let sort = "recent";
let search = "";
let total = 0;           /* إجمالي الصفوف المطابقة للبحث الحالي */
let stats = null;        /* ملخص آخر استجابة */
let searchTimer = null;

/* ------------------------------ رأس الصفحة ------------------------------ */

root.append(
  el("div", { class: "page-head" }, [
    el("div", { class: "page-head-text" }, [
      el("div", { class: "page-title" }, [
        el("span", { class: "title-ico" }, [icon("history", 22)]),
        S("سجل التحويلات", "Conversion History"),
      ]),
      el("div", { class: "page-sub" }, [
        S(
          "سجل كامل لكل عمليات تحويل الملفات مع الإعدادات والسرعة — البحث والترقيم يعملان على الخادم.",
          "A complete log of every file conversion with its settings and speed — search and pagination run server-side.",
        ),
      ]),
    ]),
    el("div", { class: "page-actions" }, [
      el("a", { class: "btn ghost sm", href: "/convert" }, [icon("wave", 14), S("تحويل جديد", "New conversion")]),
    ]),
  ]),

  el("div", { class: "notice info" }, [
    icon("db", 18),
    el("div", {}, [
      el("div", { class: "bold" }, [S("تخزين على الخادم", "Server-side persistence")]),
      el("div", { class: "small" }, [
        S(
          "كل عملية تحويل ملف تُسجَّل هنا مع إعداداتها الكاملة وسرعتها — السجل محفوظ على الخادم ويبقى بعد إعادة التشغيل.",
          "Every file conversion is logged here with its full settings and speed — the log is stored on the server and survives restarts.",
        ),
      ]),
    ]),
  ]),
);

const bento = el("div", { class: "bento" });
root.append(bento);

function card(ico, title, { span = "b-span-12", id = "", tools = [] } = {}) {
  const body = el("div", { class: "card-body" });
  bento.append(el("div", { class: `card ${span}${id ? ` ${id}` : ""}` }, [
    el("div", { class: "card-head" }, [
      el("div", { class: "card-title" }, [el("span", { class: "card-ico" }, [icon(ico, 17)]), title]),
      tools.length ? el("div", { class: "card-tools" }, tools) : null,
    ]),
    body,
  ]));
  return body;
}

/* ------------------------------ بطاقة النظرة العامة ------------------------------ */

const summaryBox = el("div", { class: "tiles", id: "hs-summary" });
card("chart", S("نظرة عامة", "Overview"), { id: "hs-overview" }).append(summaryBox);

function statTile(label, value) {
  return el("div", { class: "tile" }, [
    el("span", { class: "t-label" }, [label]),
    el("span", { class: "t-value", style: "font-size:16px" }, [value]),
  ]);
}

function renderSummary() {
  const s = stats || { count: total, total_duration_s: 0, avg_rtf: null, total_size_mb: 0 };
  summaryBox.replaceChildren(
    statTile(S("عدد التحويلات (المطابقة)", "Conversions (matching)"), fmtNum(s.count ?? total, 0)),
    statTile(S("إجمالي المدة المحوّلة", "Total duration converted"), fmtDuration(s.total_duration_s || 0, S)),
    statTile(S("إجمالي حجم النواتج", "Total output size"), fmtMB(s.total_size_mb || 0)),
    statTile(S("متوسط معامل الزمن (RTF)", "Average RTF"), s.avg_rtf != null ? fmtNum(s.avg_rtf, 3) : "—"),
  );
}

/* ------------------------------ بطاقة القائمة ------------------------------ */

const searchInput = el("input", {
  type: "search", id: "hs-search", class: "input",
  placeholder: S("ابحث باسم الملف…", "Search by file name…"),
  "aria-label": S("بحث في السجل", "Search history"),
  style: "max-width:260px",
});

const sortSelect = el("select", { id: "hs-sort", class: "select", "aria-label": S("ترتيب النتائج", "Sort results"), style: "max-width:190px" });
for (const s of SORTS) {
  sortSelect.append(el("option", { value: s.value, selected: s.value === "recent" }, [S(s.ar, s.en)]));
}

const csvBtn = el("button", { class: "btn ghost sm", type: "button", id: "hs-csv", title: S("تصدير النتائج المطابقة إلى CSV", "Export matching results to CSV") }, [
  icon("download", 14), "CSV",
]);
const refreshBtn = el("button", { class: "btn primary sm", type: "button", id: "hs-refresh" }, [
  icon("refresh", 14), S("تحديث", "Refresh"),
]);

const listBox = el("div", { id: "hs-list" }, [
  el("div", { class: "loading-line" }, [el("span", { class: "spin" }), S("جارٍ تحميل السجل…", "Loading history…")]),
]);
const moreBtn = el("button", { class: "btn ghost", type: "button", id: "hs-more" }, [
  icon("list", 14), S("عرض المزيد", "Load more"),
]);
const countLabel = el("span", { class: "small muted", id: "hs-count" }, [""]);

const listBody = card("list", S("التحويلات السابقة", "Past Conversions"), {
  id: "hs-list-card",
  tools: [csvBtn, refreshBtn],
});
listBody.append(
  el("div", { class: "search-row" }, [searchInput, sortSelect]),
  listBox,
  el("div", { class: "row between" }, [moreBtn, countLabel]),
);

/* ------------------------------ الأحداث ------------------------------ */

searchInput.addEventListener("input", () => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => {
    search = searchInput.value.trim();
    page = 0;
    load();
  }, 300);
});

sortSelect.addEventListener("change", () => {
  sort = sortSelect.value;
  page = 0;
  load();
});

refreshBtn.addEventListener("click", async () => {
  setBusy(refreshBtn, true, S("جارٍ التحديث…", "Refreshing…"));
  try {
    page = 0;
    await load();
  } finally {
    setBusy(refreshBtn, false);
  }
});

moreBtn.addEventListener("click", () => {
  page += 1;
  load(true);
});

csvBtn.addEventListener("click", exportCsv);

/* ------------------------------ التحميل ------------------------------ */

async function load(append = false) {
  try {
    const params = new URLSearchParams({
      limit: String(PAGE_SIZE),
      offset: String(page * PAGE_SIZE),
      sort,
    });
    if (search) params.set("search", search);
    const data = await get(`/convert/history/paged?${params}`);
    total = data.total || 0;
    stats = data.stats || null;
    renderSummary();
    renderList(data.items || [], append);
  } catch (err) {
    clear(listBox);
    listBox.append(el("div", { class: "notice danger" }, [
      icon("alert", 16),
      el("span", {}, [err.message]),
    ]));
    moreBtn.classList.add("hidden");
  }
}

function updateCounter() {
  const shown = listBox.querySelectorAll("tbody tr:not(.detail-row)").length;
  countLabel.textContent = total
    ? S(`يُعرض ${shown} من ${total} تحويل.`, `Showing ${shown} of ${total} conversions.`)
    : "";
  moreBtn.classList.toggle("hidden", shown >= total);
}

function renderList(items, append) {
  if (!append) clear(listBox);

  if (!items.length && !append) {
    moreBtn.classList.add("hidden");
    countLabel.textContent = "";
    const isSearchMiss = Boolean(search);
    listBox.append(el("div", { class: "empty-state" }, [
      icon("history", 30),
      el("div", { class: "es-title" }, [
        isSearchMiss
          ? S("لا نتائج مطابقة للبحث", "No results match your search")
          : S("لا توجد تحويلات مسجّلة بعد", "No conversions recorded yet"),
      ]),
      el("div", { class: "es-hint" }, [
        isSearchMiss
          ? S("جرّب كلمة بحث مختلفة أو امسح حقل البحث.", "Try a different keyword or clear the search box.")
          : S("نفّذ أول تحويل من صفحة تحويل الملفات وسيظهر هنا.", "Run your first conversion from the Convert page and it will appear here."),
      ]),
      isSearchMiss
        ? null
        : el("a", { class: "btn primary sm", href: "/convert" }, [icon("wave", 14), S("الذهاب إلى التحويل", "Go to Convert")]),
    ]));
    return;
  }

  let tbody = listBox.querySelector("tbody");
  if (!tbody) {
    tbody = el("tbody");
    listBox.append(el("div", { class: "table-wrap" }, [
      el("table", { class: "tbl" }, [
        el("thead", {}, [el("tr", {}, [
          el("th", {}, [S("الملف", "File")]),
          el("th", {}, [S("التاريخ", "Date")]),
          el("th", {}, [S("المدة", "Duration")]),
          el("th", {}, [S("زمن المعالجة", "Processing")]),
          el("th", {}, ["RTF"]),
          el("th", {}, [S("الحجم", "Size")]),
          el("th", {}, [S("إجراءات", "Actions")]),
        ])]),
        tbody,
      ]),
    ]));
  }

  for (const row of items) tbody.append(historyRow(row));
  updateCounter();
}

/* ------------------------------ صف السجل ------------------------------ */

function historyRow(row) {
  const playBtn = el("button", { class: "btn sm primary", type: "button", title: S("تشغيل/إيقاف النتيجة", "Play/stop the result") }, [
    icon("play", 14), S("تشغيل", "Play"),
  ]);
  const dlBtn = el("button", { class: "btn sm ghost", type: "button", title: S("تنزيل النتيجة", "Download the result") }, [
    icon("download", 14),
  ]);
  const delBtn = el("button", { class: "btn sm danger", type: "button", title: S("حذف النتيجة من الخادم", "Delete the result from the server") }, [
    icon("trash", 14),
  ]);

  const tr = el("tr", {}, [
    el("td", { class: "latin small" }, [row.file]),
    el("td", { class: "latin small", title: fmtTime(row.created_at) }, [fmtTime(row.created_at)]),
    el("td", { class: "num" }, [row.duration_s != null ? fmtDuration(row.duration_s, S) : "—"]),
    el("td", { class: "num" }, [row.processing_s != null ? `${fmtNum(row.processing_s, 2)} s` : "—"]),
    el("td", { class: "num" }, [row.realtime_factor != null ? fmtNum(row.realtime_factor, 3) : "—"]),
    el("td", { class: "num" }, [fmtMB(row.size_mb)]),
    el("td", {}, [el("div", { class: "row tight", style: "gap:6px" }, [playBtn, dlBtn, delBtn])]),
  ]);

  playBtn.addEventListener("click", () => togglePlay(row, playBtn, tr));

  dlBtn.addEventListener("click", async () => {
    setBusy(dlBtn, true, S("جارٍ التنزيل…", "Downloading…"));
    try {
      const blob = await getBlob(`/convert/results/${encodeURIComponent(row.id)}/download`);
      const url = URL.createObjectURL(blob);
      const a = el("a", { href: url, download: row.file });
      document.body.append(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
      toast(S(`تم تنزيل "${row.file}".`, `Downloaded "${row.file}".`), "ok");
    } catch (err) {
      toast(err.message, "error");
    } finally {
      setBusy(dlBtn, false);
    }
  });

  delBtn.addEventListener("click", async () => {
    const ok = await confirmDialog({
      title: S("حذف نتيجة التحويل", "Delete conversion result"),
      message: S(
        `سيُحذف "${row.file}" نهائيًا من الخادم مع بياناته — لا يمكن التراجع.`,
        `"${row.file}" will be permanently deleted from the server — this cannot be undone.`,
      ),
      confirmText: S("حذف", "Delete"),
      cancelText: S("إلغاء", "Cancel"),
      danger: true,
    });
    if (!ok) return;
    setBusy(delBtn, true, S("جارٍ الحذف…", "Deleting…"));
    try {
      await del(`/convert/results/${encodeURIComponent(row.id)}`);
      const detail = listBox.querySelector(`tr[data-hs-detail="${cssEscape(row.id)}"]`);
      if (detail) detail.remove();
      tr.remove();
      total = Math.max(0, total - 1);
      updateCounter();
      toast(S("تم حذف النتيجة", "Result deleted"), "ok");
    } catch (err) {
      toast(err.message, "error");
    } finally {
      setBusy(delBtn, false);
    }
  });

  return tr;
}

/* ------------------------------ مشغّل التفاصيل القابل للطي ------------------------------ */

function togglePlay(row, btn, tr) {
  const existing = listBox.querySelector(`tr[data-hs-detail="${cssEscape(row.id)}"]`);
  if (existing) {
    existing.remove();
    btn.replaceChildren(icon("play", 14), document.createTextNode(` ${S("تشغيل", "Play")}`));
    return;
  }

  /* رابط آمن للمصادقة: ?token= يُبقي التشغيل يعمل خلف النفق */
  const player = el("audio", {
    controls: true, preload: "metadata",
    src: audioUrl(`/convert/results/${encodeURIComponent(row.id)}/download`),
    style: "width:100%",
  });

  const s = row.settings || {};
  const chips = el("div", { class: "chip-row" }, Object.entries(SETTINGS_LABELS)
    .filter(([k]) => s[k] !== undefined)
    .map(([k, label]) => {
      const raw = s[k];
      const value = typeof raw === "boolean"
        ? (raw ? S("نعم", "Yes") : S("لا", "No"))
        : String(raw);
      return el("span", { class: "pchip" }, [`${label}: `, el("span", { class: "latin" }, [value])]);
    }));

  const detailTr = el("tr", { class: "detail-row", dataset: { hsDetail: row.id } }, [
    el("td", { colspan: "7" }, [el("div", { class: "stack tight" }, [player, chips])]),
  ]);
  tr.after(detailTr);
  player.play().catch(() => { /* حارس التشغيل التلقائي — المستخدم يضغط يدويًا */ });
  btn.replaceChildren(icon("stop", 14), document.createTextNode(` ${S("إيقاف", "Stop")}`));
  player.addEventListener("ended", () => {
    detailTr.remove();
    btn.replaceChildren(icon("play", 14), document.createTextNode(` ${S("تشغيل", "Play")}`));
  });
}

/* ------------------------------ تصدير CSV ------------------------------ */

async function exportCsv() {
  setBusy(csvBtn, true, S("جارٍ التصدير…", "Exporting…"));
  try {
    /* جلب كل الصفحات المطابقة للبحث الحالي (حتى سقف الخادم) */
    const params = new URLSearchParams({ limit: "100", offset: "0", sort });
    if (search) params.set("search", search);
    const rows = [];
    let offset = 0;
    for (let guard = 0; guard < 200; guard += 1) {
      params.set("offset", String(offset));
      const data = await get(`/convert/history/paged?${params}`);
      rows.push(...(data.items || []));
      offset += 100;
      if (offset >= (data.total || 0)) break;
    }
    if (!rows.length) {
      toast(S("لا توجد بيانات للتصدير", "No data to export"), "warn");
      return;
    }

    const cols = ["id", "file", "created_at", "duration_s", "processing_s", "realtime_factor", "size_mb", "settings"];
    const esc = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
    const csv = [
      cols.join(","),
      ...rows.map((r) => [
        r.id, r.file, r.created_at, r.duration_s, r.processing_s,
        r.realtime_factor, r.size_mb, JSON.stringify(r.settings || {}),
      ].map(esc).join(",")),
    ].join("\n");

    const blob = new Blob(["\uFEFF" + csv], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = el("a", { href: url, download: `conversions-${Date.now()}.csv` });
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
    toast(S(`تم تصدير ${rows.length} تحويلاً إلى CSV`, `Exported ${rows.length} conversions to CSV`), "ok");
  } catch (err) {
    toast(err.message, "error");
  } finally {
    setBusy(csvBtn, false);
  }
}

/* ------------------------------ التحميل والتنظيف ------------------------------ */

await load();

window.addEventListener("pagehide", () => {
  clearTimeout(searchTimer);
}, { once: true });
