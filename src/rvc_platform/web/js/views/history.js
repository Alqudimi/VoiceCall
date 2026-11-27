/* ============================================================
   history.js — سجل التحويلات (v2).
   Server-side pagination + search + sorting via
   /api/convert/history/paged, auth-safe inline playback
   (?token=), per-result deletion, and CSV export.
   ============================================================ */

import {
  get, del, getBlob, toast, el, clear, icon, setBusy, audioUrl,
  fmtNum, fmtMB, fmtTime, fmtDuration, confirmDialog,
} from "../api.js";

const PAGE_SIZE = 20;

/* view state shared with the module-level render helpers */
let stats = null;   // summary aggregates of the latest paged fetch
let total = 0;      // total rows matching the current search

const SORTS = [
  { value: "recent", label: "الأحدث أولاً" },
  { value: "oldest", label: "الأقدم أولاً" },
  { value: "slowest", label: "الأبطأ (RTF)" },
  { value: "fastest", label: "الأسرع (RTF)" },
  { value: "longest", label: "الأطول مدة" },
  { value: "shortest", label: "الأقصر مدة" },
];

export default { mount };

async function mount(root) {
  let page = 0;       // 0-based
  let sort = "recent";
  let search = "";
  let searchDebounce = null;

  root.replaceChildren(el("div", { class: "stack" }, [
    buildIntro(),
    buildSummaryCard(),
    buildListCard(),
  ]));

  const ui = {
    summary: root.querySelector("#hs-summary"),
    list: root.querySelector("#hs-list"),
    search: root.querySelector("#hs-search"),
    refresh: root.querySelector("#hs-refresh"),
    more: root.querySelector("#hs-more"),
    sort: root.querySelector("#hs-sort"),
    exportCsv: root.querySelector("#hs-csv"),
    count: root.querySelector("#hs-count"),
  };

  ui.search.addEventListener("input", () => {
    clearTimeout(searchDebounce);
    searchDebounce = setTimeout(() => {
      search = ui.search.value.trim();
      page = 0;
      load();
    }, 300);
  });
  ui.sort.addEventListener("change", () => {
    sort = ui.sort.value;
    page = 0;
    load();
  });
  ui.refresh.addEventListener("click", async () => {
    setBusy(ui.refresh, true, "جارٍ التحديث…");
    try { page = 0; await load(); } finally { setBusy(ui.refresh, false); }
  });
  ui.more.addEventListener("click", () => {
    page += 1;
    load(true);
  });
  ui.exportCsv.addEventListener("click", exportCsv);

  await load();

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
      clear(ui.list);
      ui.list.append(el("div", { class: "notice danger" }, [
        el("span", { class: "n-icon" }, [icon("alert", 16)]),
        el("p", { style: "margin:0" }, [err.message]),
      ]));
    }
  }

  async function exportCsv() {
    try {
      // fetch everything matching the current search (bounded by API cap)
      const params = new URLSearchParams({ limit: "100", offset: "0", sort });
      if (search) params.set("search", search);
      const rows = [];
      let offset = 0;
      for (;;) {
        params.set("offset", String(offset));
        const data = await get(`/convert/history/paged?${params}`);
        rows.push(...(data.items || []));
        offset += 100;
        if (offset >= (data.total || 0)) break;
      }
      if (!rows.length) { toast("لا توجد بيانات للتصدير", "warn"); return; }
      const cols = ["id", "file", "created_at", "duration_s", "processing_s",
        "realtime_factor", "size_mb", "settings"];
      const esc = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
      const csv = [
        cols.join(","),
        ...rows.map((r) => [r.id, r.file, r.created_at, r.duration_s, r.processing_s,
          r.realtime_factor, r.size_mb, JSON.stringify(r.settings || {})].map(esc).join(",")),
      ].join("\n");
      const blob = new Blob(["\uFEFF" + csv], { type: "text/csv;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = el("a", { href: url, download: `conversions-${Date.now()}.csv` });
      document.body.append(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 4000);
      toast(`تم تصدير ${rows.length} تحويلاً إلى CSV`, "ok");
    } catch (err) { toast(err.message, "error"); }
  }

  function cleanup() { clearTimeout(searchDebounce); }
  return cleanup;
}

/* ------------------------------ intro ------------------------------ */

function buildIntro() {
  return el("div", { class: "notice info" }, [
    el("span", { class: "n-icon" }, [icon("wave", 18)]),
    el("div", {}, [
      el("p", { style: "font-weight:700;margin:0 0 4px" }, ["سجل التحويلات"]),
      el("p", { class: "small", style: "margin:0" }, [
        "كل عملية تحويل ملف تُسجَّل هنا مع إعداداتها الكاملة وسرعتها — ",
        el("span", { class: "dim" }, [
          "السجل محفوظ على الخادم ويبقى بعد إعادة التشغيل، والبحث والترقيم يعملان على الخادم.",
        ]),
      ]),
    ]),
  ]);
}

/* ------------------------------ summary ------------------------------ */

function buildSummaryCard() {
  return el("div", { class: "card" }, [
    el("h2", { class: "card-title" }, [
      "نظرة عامة",
      el("span", { class: "sub latin" }, ["Overview"]),
    ]),
    el("div", { class: "latency-grid", id: "hs-summary" }, []),
  ]);
}

function renderSummaryBox(box) {
  const s = stats || { count: total, total_duration_s: 0, avg_rtf: null, total_size_mb: 0 };
  box.append(
    tile("عدد التحويلات (المطابقة)", fmtNum(s.count ?? total, 0)),
    tile("إجمالي المدة المحوّلة", fmtDuration(s.total_duration_s || 0)),
    tile("إجمالي حجم النواتج", fmtMB(s.total_size_mb || 0)),
    tile("متوسط معامل الزمن (RTF)", s.avg_rtf != null ? fmtNum(s.avg_rtf, 3) : "—"),
  );
}

function tile(label, value) {
  return el("div", { class: "stat-tile" }, [
    el("div", { class: "t-label" }, [label]),
    el("div", { class: "t-value" }, [value]),
  ]);
}

/* ------------------------------ list ------------------------------ */

function buildListCard() {
  const sortSelect = el("select", { id: "hs-sort", class: "input", "aria-label": "ترتيب النتائج",
    style: "max-width:170px;margin-inline-start:auto" });
  for (const s of SORTS) sortSelect.append(el("option", { value: s.value }, [s.label]));
  return el("div", { class: "card" }, [
    el("h2", { class: "card-title" }, [
      "التحويلات السابقة",
      el("input", {
        type: "search", id: "hs-search", placeholder: "ابحث باسم الملف أو الإعدادات…",
        style: "max-width:240px",
      }),
      sortSelect,
      el("button", { class: "btn sm ghost", type: "button", id: "hs-csv", title: "تصدير النتائج الحالية إلى CSV" }, [
        icon("download", 14), " CSV",
      ]),
      el("button", { class: "btn sm", type: "button", id: "hs-refresh" }, [
        icon("refresh", 14), " تحديث",
      ]),
    ]),
    el("div", { id: "hs-list" }, [
      el("div", { class: "loading-line" }, [el("span", { class: "spin" }), "…"]),
    ]),
    el("div", { class: "row mt" }, [
      el("button", { class: "btn ghost", type: "button", id: "hs-more" }, [
        "عرض المزيد",
      ]),
      el("span", { class: "small muted", id: "hs-count", style: "align-self:center" }, [""]),
    ]),
  ]);
}

function renderSummary() {
  const box = document.getElementById("hs-summary");
  if (!box) return;
  clear(box);
  renderSummaryBox(box);
}

function renderList(items, append) {
  const box = document.getElementById("hs-list");
  const more = document.getElementById("hs-more");
  const count = document.getElementById("hs-count");
  if (!box) return;

  const shownTotal = (append ? box.querySelectorAll("tbody tr:not(.detail-row)").length : 0) + items.length;
  if (more) {
    more.classList.toggle("hidden", shownTotal >= total);
  }
  if (count) {
    count.textContent = total ? `يُعرض ${shownTotal} من ${total} تحويل.` : "";
  }

  if (!append) clear(box);
  if (!items.length && !append) {
    box.append(el("p", { class: "muted" }, [
      total ? "لا نتائج مطابقة للبحث." : "لا توجد تحويلات مسجّلة بعد — نفّذ أول تحويل من تبويب تحويل الملفات.",
    ]));
    return;
  }

  const tbody = append ? box.querySelector("tbody") : el("tbody");
  if (!tbody) return;
  for (const row of items) tbody.append(historyRow(row));

  if (!append) {
    box.append(el("div", { class: "table-wrap" }, [
      el("table", { class: "tbl" }, [
        el("thead", {}, [el("tr", {}, [
          el("th", {}, ["الملف"]),
          el("th", {}, ["التاريخ"]),
          el("th", {}, ["المدة"]),
          el("th", {}, ["زمن المعالجة"]),
          el("th", {}, ["RTF"]),
          el("th", {}, ["الحجم"]),
          el("th", {}, ["إجراءات"]),
        ])]),
        tbody,
      ]),
    ]));
  }
}

function historyRow(row) {
  const playBtn = el("button", { class: "btn sm primary", type: "button" }, [
    icon("play", 14), " تشغيل",
  ]);
  playBtn.addEventListener("click", () => togglePlay(row, playBtn));

  const dlBtn = el("button", { class: "btn sm", type: "button", title: "تنزيل النتيجة" }, [
    icon("download", 14),
  ]);
  dlBtn.addEventListener("click", async () => {
    setBusy(dlBtn, true, "جارٍ التنزيل…");
    try {
      const blob = await getBlob(`/convert/results/${encodeURIComponent(row.id)}/download`);
      const url = URL.createObjectURL(blob);
      const a = el("a", { href: url, download: row.file });
      document.body.append(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
      toast(`تم تنزيل "${row.file}".`, "success");
    } catch (err) {
      toast(err.message, "error");
    } finally { setBusy(dlBtn, false); }
  });

  const delBtn = el("button", { class: "btn sm danger-ghost", type: "button", title: "حذف النتيجة من الخادم" }, [
    icon("trash", 14),
  ]);
  delBtn.addEventListener("click", async () => {
    const ok = await confirmDialog({
      title: "حذف نتيجة التحويل",
      message: `سيُحذف "${row.file}" نهائياً من الخادم مع بياناته — لا يمكن التراجع.`,
      confirmText: "حذف", danger: true,
    });
    if (!ok) return;
    setBusy(delBtn, true, "جارٍ الحذف…");
    try {
      await del(`/convert/results/${encodeURIComponent(row.id)}`);
      delBtn.closest("tr").remove();
      total = Math.max(0, total - 1);
      const count = document.getElementById("hs-count");
      if (count) count.textContent = total ? `يُعرض أقل من ${total} — حدّث للعرض الدقيق.` : "";
      toast("تم حذف النتيجة", "ok");
    } catch (err) {
      toast(err.message, "error");
    } finally { setBusy(delBtn, false); }
  });

  return el("tr", {}, [
    el("td", { class: "latin small" }, [row.file]),
    el("td", { class: "latin small", title: fmtTime(row.created_at) }, [fmtTime(row.created_at)]),
    el("td", { class: "num" }, [row.duration_s != null ? fmtDuration(row.duration_s) : "—"]),
    el("td", { class: "num" }, [row.processing_s != null ? `${fmtNum(row.processing_s, 2)} s` : "—"]),
    el("td", { class: "num" }, [row.realtime_factor != null ? fmtNum(row.realtime_factor, 3) : "—"]),
    el("td", { class: "num" }, [fmtMB(row.size_mb)]),
    el("td", {}, [el("div", { class: "actions" }, [playBtn, dlBtn, delBtn])]),
  ]);
}

/* expandable inline player + settings chips under the row */
function togglePlay(row, btn) {
  const existing = document.querySelector(`tr[data-hs-detail="${CSS.escape(row.id)}"]`);
  if (existing) {
    existing.remove();
    btn.replaceChildren(icon("play", 14), document.createTextNode(" تشغيل"));
    return;
  }
  // auth-safe: ?token= transport keeps playback working even when the
  // tunnel forces bearer authentication (plain /api URLs would 401)
  const player = el("audio", {
    controls: true, preload: "metadata",
    src: audioUrl(`/convert/results/${encodeURIComponent(row.id)}/download`),
    style: "width:100%",
  });
  const chips = el("div", { class: "row small" });
  const s = row.settings || {};
  const labels = {
    pitch_shift: "النغمة", f0_method: "طريقة f0", index_rate: "نسبة الفهرس",
    rms_mix_rate: "مزج RMS", protect: "حماية", denoise: "إزالة ضجيج", normalize: "توحيد مستوى",
    formant_shift: "الفورمانت", auto_pitch: "نغمة تلقائية",
  };
  for (const [k, label] of Object.entries(labels)) {
    if (s[k] === undefined) continue;
    const v = typeof s[k] === "boolean" ? (s[k] ? "نعم" : "لا") : s[k];
    chips.append(el("span", { class: "badge" }, [`${label}: ${v}`]));
  }
  const tr = el("tr", { class: "detail-row", dataset: { hsDetail: row.id } }, [
    el("td", { colspan: "7" }, [el("div", { class: "stack" }, [player, chips])]),
  ]);
  btn.closest("tr").after(tr);
  player.play().catch(() => { /* autoplay guard: user can press play manually */ });
  btn.replaceChildren(icon("stop", 14), document.createTextNode(" إيقاف"));
  player.addEventListener("ended", () => {
    tr.remove();
    btn.replaceChildren(icon("play", 14), document.createTextNode(" تشغيل"));
  });
}
