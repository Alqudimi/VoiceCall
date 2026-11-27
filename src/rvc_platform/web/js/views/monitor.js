/* ============================================================
   monitor.js — مراقب النظام الحي (live system monitor).
   CPU / RAM / VRAM gauges + time-series charts from
   /api/system/metrics, pushed live over the SSE stream.
   ============================================================ */

import {
  bus, get, el, icon, fmtMB, fmtGB, fmtNum, fmtClock, fmtPct, liveData,
} from "../api.js";
import { lineChart, chartShell, PALETTE } from "../charts.js";

const WINDOWS = [
  { label: "١٥ دقيقة", value: 15 * 60 },
  { label: "ساعة", value: 3600 },
  { label: "٦ ساعات", value: 6 * 3600 },
  { label: "٢٤ ساعة", value: 24 * 3600 },
];

export default {
  async mount(root) {
    root.replaceChildren(
      el("div", { class: "view-head" }, [
        el("h1", {}, ["مراقب النظام الحي"]),
        el("span", { class: "live-dot", id: "mon-live" }, [
          el("span", { class: "dot" }),
          el("span", {}, ["تحديث مباشر"]),
        ]),
      ]),
      el("p", { class: "view-sub" }, [
        "قياسات المعالج والذاكرة وكرت الرسوم تُجمع كل ٥ ثوانٍ وتُبقى ٢٤ ساعة — تصل مباشرة عبر البث الحي (SSE).",
      ]),
    );

    const gaugesCard = el("section", { class: "card", id: "mon-gauges" });
    const chartsCard = el("section", { class: "card", id: "mon-charts" });
    const infoCard = el("section", { class: "card", id: "mon-info" });
    root.append(gaugesCard, chartsCard, infoCard);

    /* ---------------- gauges ---------------- */
    gaugesCard.append(el("h2", { class: "card-title" }, ["الموارد الآن"]));
    const gaugeRow = el("div", { class: "gauge-row" });
    gaugesCard.append(gaugeRow);

    function makeGauge(id, title, iconName) {
      const bar = el("div", { class: "gauge-bar" }, [el("div", { class: "gauge-fill", style: "width:0%" })]);
      const box = el("div", { class: "gauge", id: `g-${id}` }, [
        el("div", { class: "gauge-head" }, [
          el("span", { class: "gauge-title" }, [icon(iconName, 16), title]),
          el("span", { class: "gauge-value" }, ["—"]),
        ]),
        bar,
        el("div", { class: "gauge-foot" }, ["—"]),
      ]);
      gaugeRow.append(box);
      return box;
    }

    const gCpu = makeGauge("cpu", "المعالج (CPU)", "cpu");
    const gRam = makeGauge("ram", "الذاكرة (RAM)", "layers");
    const gVram = makeGauge("vram", "كرت الرسوم (VRAM)", "gauge");
    const gDisk = makeGauge("disk", "القرص الحر", "db");

    function setGauge(box, pct, valueText, footText, invert = false) {
      const fill = box.querySelector(".gauge-fill");
      const value = box.querySelector(".gauge-value");
      const foot = box.querySelector(".gauge-foot");
      const p = Math.max(0, Math.min(100, pct));
      fill.style.width = `${invert ? 100 - p : p}%`;
      value.textContent = valueText;
      foot.textContent = footText || "—";
      box.classList.toggle("warn", p > 65 && p <= 85);
      box.classList.toggle("bad", p > 85);
    }

    /* ---------------- charts ---------------- */
    chartsCard.append(el("h2", { class: "card-title" }, ["الاتجاه الزمني"]));
    const winRow = el("div", { class: "kbd-row", style: "margin-bottom:10px" });
    let windowS = 3600;
    for (const w of WINDOWS) {
      const btn = el("button", {
        class: `btn ${w.value === windowS ? "primary" : "ghost"} btn-sm`,
        type: "button",
        onclick: () => {
          windowS = w.value;
          for (const b of winRow.children) b.classList.replace("primary", "ghost");
          btn.classList.replace("ghost", "primary");
          refreshSeries();
        },
      }, [w.label]);
      winRow.append(btn);
    }
    chartsCard.append(winRow);

    const cpuShell = chartShell(230);
    const memShell = chartShell(230);
    const grid = el("div", { class: "kv-grid cols-2" });
    const cpuCard = el("div", {}, [el("h3", { class: "sub-title" }, ["استخدام المعالج %"]), cpuShell.wrap]);
    const memCard = el("div", {}, [el("h3", { class: "sub-title" }, ["الذاكرة (GB)"]), memShell.wrap]);
    grid.append(cpuCard, memCard);
    chartsCard.append(grid);

    let cpuChart = null;
    let memChart = null;

    async function refreshSeries() {
      try {
        const data = await get(`/system/metrics?window_s=${windowS}`);
        const samples = data.samples || [];
        if (samples.length < 2) {
          cpuShell.setEmpty("لا توجد عينات كافية في هذه النافذة بعد");
          memShell.setEmpty("لا توجد عينات كافية في هذه النافذة بعد");
          return;
        }
        const labels = samples.map((s) => fmtClock(s.ts));
        if (!cpuChart) {
          cpuChart = await lineChart(cpuShell.setCanvas(), labels, [
            { label: "CPU %", data: samples.map((s) => s.cpu ?? null), color: PALETTE.blue, fill: true },
          ], { yMin: 0, yMax: 100 });
        } else {
          cpuChart.update(labels, [{ data: samples.map((s) => s.cpu ?? null) }]);
        }
        if (!memChart) {
          memChart = await lineChart(memShell.setCanvas(), labels, [
            { label: "RAM مستخدمة", data: samples.map((s) => +(s.ram_used_mb / 1024).toFixed(2)), color: PALETTE.amber, fill: true },
            { label: "VRAM مستخدمة", data: samples.map((s) => s.vram_used_mb != null ? +(s.vram_used_mb / 1024).toFixed(2) : null), color: PALETTE.rose, dashed: true },
          ]);
        } else {
          memChart.update(labels, [
            { data: samples.map((s) => +(s.ram_used_mb / 1024).toFixed(2)) },
            { data: samples.map((s) => s.vram_used_mb != null ? +(s.vram_used_mb / 1024).toFixed(2) : null) },
          ]);
        }
      } catch {
        cpuShell.setEmpty("تعذّر جلب السلاسل الزمنية");
        memShell.setEmpty("تعذّر جلب السلاسل الزمنية");
      }
    }

    /* ---------------- info + latest sample ---------------- */
    infoCard.append(el("h2", { class: "card-title" }, ["حالة المنصة"]));
    const infoGrid = el("div", { class: "kv-grid cols-2" });
    infoCard.append(infoGrid);
    const infoBoxes = {};

    function infoBox(id, title) {
      const list = el("dl", { class: "kv" });
      const box = el("div", { class: "card nested" }, [el("h3", { class: "sub-title" }, [title]), list]);
      infoBoxes[id] = list;
      infoGrid.append(box);
      return list;
    }

    const lEngine = infoBox("engine", "المحرك والنموذج");
    const lWork = infoBox("work", "أحمال العمل");
    const lColl = infoBox("collector", "جامع القياسات");

    function kv(list, key, value) {
      const row = el("div", { class: "kv-row" }, [
        el("dt", {}, [key]),
        el("dd", {}, [value]),
      ]);
      list.append(row);
      return row;
    }

    function renderSample(s) {
      if (!s) return;
      if (s.cpu != null) {
        setGauge(gCpu, s.cpu, `${fmtNum(s.cpu, 1)}%`, "متوسط كل الأنوية");
      } else {
        setGauge(gCpu, 0, "—", "psutil غير متاحة");
      }
      if (s.ram_total_mb) {
        const pct = (s.ram_used_mb / s.ram_total_mb) * 100;
        setGauge(gRam, pct,
          `${fmtMB(s.ram_used_mb)} / ${fmtMB(s.ram_total_mb)}`,
          `${fmtPct(pct / 100)} من الإجمالي`);
      }
      if (s.vram_total_mb) {
        const pct = (s.vram_used_mb / s.vram_total_mb) * 100;
        setGauge(gVram, pct,
          `${fmtMB(s.vram_used_mb)} / ${fmtMB(s.vram_total_mb)}`,
          `${fmtPct(pct / 100)} من الإجمالي`);
      } else {
        setGauge(gVram, 0, "—", "لا يوجد كرت رسوم CUDA");
      }
      if (s.disk_free_gb != null) {
        setGauge(gDisk, Math.max(0, 100 - s.disk_free_gb), fmtGB(s.disk_free_gb),
          "المساحة الحرة المتبقية", true);
      }
    }

    function renderSystem(system) {
      if (!system) return;
      lEngine.replaceChildren();
      kv(lEngine, "حالة المحرك", system.engine_message || system.engine || "—");
      kv(lEngine, "النموذج المحمّل", system.loaded_model?.name || "لا يوجد");
      kv(lEngine, "الجهاز", `${system.device}${system.gpu_name ? ` — ${system.gpu_name}` : ""}`);
      kv(lEngine, "الدقة", system.is_half ? "FP16" : "FP32");
      lWork.replaceChildren();
      kv(lWork, "جلسات البث النشطة", String(system.realtime_sessions ?? 0));
      kv(lWork, "حالة التدريب", system.training?.state || "خامل");
      kv(lWork, "النفق", system.tunnel?.running ? "يعمل" : "متوقف");
    }

    async function renderCollectorStats() {
      try {
        const data = await get("/system/metrics?stats=1");
        lColl.replaceChildren();
        kv(lColl, "عدد العينات المحفوظة", String(data.stats?.samples ?? 0));
        kv(lColl, "فاصل أخذ العينات", `${data.stats?.sample_s ?? "—"} ثانية`);
        kv(lColl, "مدة الاحتفاظ", "24 ساعة");
        kv(lColl, "دقة المعالج", data.stats?.psutil ? "متاحة (psutil)" : "غير متاحة");
      } catch {
        lColl.replaceChildren();
        kv(lColl, "الحالة", "غير متاح");
      }
    }

    /* ---------------- wiring ---------------- */
    const offs = [
      liveData("metrics", renderSample, async () => (await get("/system/metrics?stats=1")).latest, 5000),
      bus.on("system", renderSystem),
    ];
    let seriesTimer = setInterval(refreshSeries, 30_000);

    renderCollectorStats();
    refreshSystemOnce();
    refreshSeries();

    async function refreshSystemOnce() {
      try { renderSystem(await get("/system")); } catch { /* chips show it */ }
    }

    return () => {
      offs.forEach((off) => { try { off(); } catch { /* noop */ } });
      clearInterval(seriesTimer);
      if (cpuChart) cpuChart.destroy();
      if (memChart) memChart.destroy();
    };
  },
};
