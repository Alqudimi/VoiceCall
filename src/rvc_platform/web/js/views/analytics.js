/* ============================================================
   analytics.js — مركز التحليلات.
   Professional charts (vendored Chart.js) over:
   - conversion history (activity / RTF / durations / settings)
   - training runs (progress + best scores)
   - optimizer sessions (composite progression)
   Plus CSV/JSON export of the conversion history.
   ============================================================ */

import {
  get, el, icon, toast, fmtNum, fmtTime, fmtDuration, audioUrl,
} from "../api.js";
import {
  lineChart, barChart, doughnutChart, chartShell, PALETTE,
} from "../charts.js";

const HISTORY_LIMIT = 200;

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
  const cols = ["id", "file", "created_at", "duration_s", "processing_s",
    "realtime_factor", "size_mb", "settings"];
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

export default {
  async mount(root) {
    root.replaceChildren(
      el("div", { class: "view-head" }, [
        el("h1", {}, ["مركز التحليلات"]),
        el("div", { class: "vh-actions" }, [
          el("button", {
            class: "btn ghost btn-sm", type: "button",
            onclick: () => exportData("csv"),
          }, [icon("download", 14), " تصدير CSV"]),
          el("button", {
            class: "btn ghost btn-sm", type: "button",
            onclick: () => exportData("json"),
          }, [icon("download", 14), " تصدير JSON"]),
          el("button", {
            class: "btn ghost btn-sm", type: "button",
            onclick: () => loadAll(true),
          }, [icon("refresh", 14), " تحديث"]),
        ]),
      ]),
      el("p", { class: "view-sub" }, [
        "تحليلات موحّدة لكل نشاط التحويل والتدريب والتحسين الذكي — مبنية على بياناتك الفعلية المخزنة محلياً.",
      ]),
    );

    let historyRows = [];
    let runsRows = [];
    let optSessions = [];

    /* ---------------- summary tiles ---------------- */
    const tiles = el("div", { class: "tile-row", id: "an-tiles" });
    root.append(tiles);

    function tile(label, value, accent = false) {
      return el("div", { class: `tile${accent ? " accent" : ""}` }, [
        el("span", { class: "t-val" }, [value]),
        el("span", { class: "t-label" }, [label]),
      ]);
    }

    function renderTiles() {
      const totalDur = historyRows.reduce((a, r) => a + (r.duration_s || 0), 0);
      const rtfs = historyRows.map((r) => r.realtime_factor).filter((x) => x != null);
      const avgRtf = rtfs.length ? rtfs.reduce((a, b) => a + b, 0) / rtfs.length : null;
      const totalSize = historyRows.reduce((a, r) => a + (r.size_mb || 0), 0);
      tiles.replaceChildren(
        tile("تحويلات مسجّلة", String(historyRows.length), true),
        tile("إجمالي مدة الصوت", fmtDuration(totalDur)),
        tile("متوسط عامل الزمن الحقيقي", avgRtf != null ? `×${fmtNum(avgRtf, 2)}` : "—"),
        tile("حجم النتائج", `${fmtNum(totalSize, 1)} MB`),
        tile("تجارب تدريب", String(runsRows.length)),
        tile("جلسات تحسين ذكي", String(optSessions.length)),
      );
    }

    /* ---------------- charts grid ---------------- */
    const grid = el("div", { class: "kv-grid cols-2" });
    root.append(grid);

    function chartCard(title, sub) {
      const shell = chartShell(240);
      const card = el("div", { class: "card" }, [
        el("h3", { class: "sub-title" }, [title]),
        sub ? el("p", { class: "hint" }, [sub]) : null,
        shell.wrap,
      ]);
      grid.append(card);
      return shell;
    }

    const activityShell = chartCard("نشاط التحويل — آخر ١٤ يوماً", "عدد التحويلات اليومي");
    const rtfShell = chartCard("توزيع سرعة التحويل (RTF)", "أقل = أسرع من الزمن الحقيقي");
    const f0Shell = chartCard("طرق استخراج النغمة المستخدمة", "حصص f0 عبر التاريخ");
    const optShell = chartCard("تقدّم المحسّن — أفضل مركّب لكل جلسة", "آخر ١٠ جلسات تحسين");
    const durationsShell = chartCard("أطول التحويلات", "مدة الصوت الأصلية بالثواني");
    const settingsShell = chartCard("متوسط قيم المعاملات المستخدمة", "index/rms/protect");

    const charts = {};

    async function renderCharts() {
      /* activity per day (last 14 days) */
      const days = [];
      const counts = [];
      const now = new Date();
      for (let i = 13; i >= 0; i--) {
        const d = new Date(now);
        d.setDate(d.getDate() - i);
        const key = `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
        days.push(key.slice(5));
        counts.push(historyRows.filter((r) => {
          const rd = new Date((r.created_at || 0) * 1000);
          return `${rd.getFullYear()}-${String(rd.getMonth() + 1).padStart(2, "0")}-${String(rd.getDate()).padStart(2, "0")}` === key;
        }).length);
      }
      if (historyRows.length) {
        charts.activity = await barChart(activityShell.setCanvas(), days,
          [{ label: "تحويلات", data: counts, color: PALETTE.blue }]);
      } else activityShell.setEmpty("لا توجد تحويلات بعد — ابدأ من تبويب تحويل الملفات");

      /* RTF histogram buckets */
      if (rtfs().length) {
        const buckets = [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, Infinity];
        const labels = ["<0.25", "0.25-0.5", "0.5-0.75", "0.75-1", "1-1.5", "1.5-2", "2-3", "3+"];
        const hist = new Array(buckets.length - 1).fill(0);
        for (const rtf of rtfs()) {
          for (let i = 0; i < buckets.length - 1; i++) {
            if (rtf >= buckets[i] && rtf < buckets[i + 1]) { hist[i]++; break; }
          }
        }
        charts.rtf = await barChart(rtfShell.setCanvas(), labels,
          [{ label: "عدد التحويلات", data: hist, color: PALETTE.emerald }]);
      } else rtfShell.setEmpty("لا توجد قياسات سرعة بعد");

      /* f0 method shares */
      const f0counts = {};
      for (const r of historyRows) {
        const m = r.settings?.f0_method || "—";
        f0counts[m] = (f0counts[m] || 0) + 1;
      }
      const f0keys = Object.keys(f0counts);
      if (f0keys.length) {
        charts.f0 = await doughnutChart(f0Shell.setCanvas(), f0keys,
          f0keys.map((k) => f0counts[k]), [PALETTE.blue, PALETTE.amber, PALETTE.cyan, PALETTE.slate]);
      } else f0Shell.setEmpty("لا توجد إعدادات مسجّلة");

      /* optimizer sessions progression (last 10) */
      const withBest = optSessions.filter((s) => s.best_composite != null).slice(-10);
      if (withBest.length) {
        charts.opt = await lineChart(optShell.setCanvas(),
          withBest.map((s) => (s.updated_at ? fmtTime(s.updated_at).slice(5, 10) : "#")),
          [{ label: "أفضل مركّب", data: withBest.map((s) => +s.best_composite.toFixed(4)), color: PALETTE.violet, fill: true }]);

      } else optShell.setEmpty("لا توجد جلسات محسّن مكتملة بعد");

      /* longest conversions */
      const longest = [...historyRows]
        .filter((r) => r.duration_s)
        .sort((a, b) => b.duration_s - a.duration_s).slice(0, 10).reverse();
      if (longest.length) {
        charts.dur = await barChart(durationsShell.setCanvas(),
          longest.map((r) => r.file.replace(/\.wav$/, "").slice(-18)),
          [{ label: "ثانية", data: longest.map((r) => +r.duration_s.toFixed(1)), color: PALETTE.rose }]);
      } else durationsShell.setEmpty("لا توجد مدد مسجّلة");

      /* average settings sliders */
      const avg = (key) => {
        const vals = historyRows.map((r) => r.settings?.[key]).filter((v) => typeof v === "number");
        return vals.length ? +(vals.reduce((a, b) => a + b, 0) / vals.length).toFixed(2) : 0;
      };
      if (historyRows.length) {
        charts.set = await barChart(settingsShell.setCanvas(),
          ["index_rate", "rms_mix_rate", "protect"],
          [{ label: "المتوسط", data: [avg("index_rate"), avg("rms_mix_rate"), avg("protect")], color: PALETTE.cyan }]);
      } else settingsShell.setEmpty("لا توجد إعدادات مسجّلة");
    }

    function rtfs() {
      return historyRows.map((r) => r.realtime_factor).filter((x) => x != null);
    }

    /* ---------------- tables ---------------- */
    const runsCard = el("section", { class: "card" }, [el("h2", { class: "card-title" }, ["تجارب التدريب"])]);
    const runsTable = el("table", { class: "table" });
    runsCard.append(runsTable);
    root.append(runsCard);

    function renderRuns() {
      runsTable.replaceChildren();
      if (!runsRows.length) {
        runsCard.append(el("p", { class: "hint" }, ["لا توجد تجارب تدريب بعد."]));
        return;
      }
      const head = el("tr", {}, [
        el("th", {}, ["التجربة"]), el("th", {}, ["العصر"]), el("th", {}, ["الخطوات"]),
        el("th", {}, ["أفضل نموذج"]), el("th", {}, ["HuggingFace"]), el("th", {}, ["آخر تحديث"]),
      ]);
      runsTable.append(el("thead", {}, [head]));
      const body = el("tbody");
      for (const run of runsRows) {
        body.append(el("tr", {}, [
          el("td", { class: "latin" }, [run.experiment || "—"]),
          el("td", {}, [String(run.epoch ?? "—")]),
          el("td", { class: "latin" }, [String(run.global_step ?? "—")]),
          el("td", {}, [run.best ? `عصر ${run.best.epoch} — ${fmtNum(run.best.score ?? 0, 4)}` : "—"]),
          el("td", {}, [run.hf_url
            ? el("a", { href: run.hf_url, target: "_blank", rel: "noopener", class: "latin" }, ["الرابط"])
            : "—"]),
          el("td", {}, [run.updated_at ? fmtTime(run.updated_at) : "—"]),
        ]));
      }
      runsTable.append(body);
    }

    /* ---------------- data loading ---------------- */
    async function loadAll(notify = false) {
      const jobs = [
        get(`/convert/history?limit=${HISTORY_LIMIT}`).catch(() => []),
        get("/training/runs").catch(() => []),
        get("/optimizer/sessions").catch(() => ({ sessions: [] })),
      ];
      const [history, runs, sessions] = await Promise.all(jobs);
      historyRows = Array.isArray(history) ? history : [];
      runsRows = Array.isArray(runs) ? runs : [];
      optSessions = sessions?.sessions || [];
      renderTiles();
      renderRuns();
      await renderCharts();
      if (notify) toast("تم تحديث التحليلات", "ok");
    }

    async function exportData(kind) {
      if (!historyRows.length) {
        toast("لا توجد بيانات للتصدير بعد", "warn");
        return;
      }
      if (kind === "csv") {
        downloadBlob(`conversions-${Date.now()}.csv`,
          new Blob(["\uFEFF" + toCsv(historyRows)], { type: "text/csv;charset=utf-8" }));
      } else {
        downloadBlob(`conversions-${Date.now()}.json`,
          new Blob([JSON.stringify(historyRows, null, 2)], { type: "application/json" }));
      }
      toast("تم تصدير البيانات", "ok");
    }

    await loadAll();
    return () => {
      Object.values(charts).forEach((c) => { try { c.destroy(); } catch { /* noop */ } });
    };
  },
};
