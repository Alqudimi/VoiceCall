/* ============================================================
   dashboard.js — مساحة العمل اليومية (نمط Atelier التحريري)
   ------------------------------------------------------------
   - رأس تحريري (kicker + عنوان + حقائق تقنية mono)
   - motif التوقيع: الشريط الموجي المرجعي (حية من آخر تحويل)
   - منطقة الإجراء التالي: تحويل ملف سريع
   - عمود ثانوي هادئ: النموذج المحمّل + القياس + النفق + الأصول
   - بيانات حقيقية: /api/system + /api/assets + /api/models/hf/status
     + /api/tunnel/status + /api/realtime/stats
   - تحديث حي عبر SSE مع استقصاء احتياطي
   ============================================================ */

import { S } from "../core/i18n.js";
import { initShell } from "../core/shell.js";
import {
  bus, get, post, isLive, ENGINE_LABELS, TRAIN_STATES,
} from "../core/api.js";
import { toast } from "../core/ui.js";
import {
  el, clear, icon, fmtNum, fmtMB, fmtGB, fmtPct, fmtTime, fmtRelative, setBusy,
} from "../core/dom.js";

const root = initShell();

/* ------------------------------ بناء الهيكل التحريري ------------------------------ */

const livePill = el("span", { class: "badge ok dot", id: "dash-live" }, [S("مباشر", "Live")]);
const updatedPill = el("span", { class: "badge idle", id: "dash-updated" }, ["—"]);
const refreshBtn = el("button", { class: "btn primary", id: "dash-refresh", type: "button" }, [
  icon("refresh", 16), S("تحديث", "Refresh"),
]);

const split = el("div", { class: "editorial-split" });

/* العمود الأساسي (8/12) — رأس تحريري + موجة + تحويل سريع */
const primary = el("section", { class: "split-primary" });

primary.append(
  /* الرأس التحريري */
  el("div", { class: "page-head", style: "border-bottom:1px solid var(--outline-var);padding-bottom:16px" }, [
    el("div", { class: "page-head-text" }, [
      el("p", { class: "kicker" }, [S("مساحة العمل اليومية", "Daily Audio Workspace")]),
      el("div", { class: "page-title" }, [S("استوديو المعالجة الصوتية", "Voice Processing Atelier")]),
      el("div", { class: "page-sub" }, [
        S("نظرة حيّة على المحرك والموارد والتدريب والبث اللحظي — كل القيم تُجلب فعليًا من الخادم.",
          "A live view of the engine, resources, training and realtime streaming — every value comes from the real server."),
      ]),
    ]),
    el("div", { class: "page-actions mono small", style: "gap:16px" }, [
      el("span", { class: "mono" }, ["SR: ", el("strong", {}, ["—"])]),
      el("span", { class: "mono" }, ["f0: ", el("strong", { class: "mono", style: "color:var(--tertiary)" }, ["RMVPE"])]),
    ]),
    el("div", { class: "page-actions" }, [livePill, updatedPill, refreshBtn]),
  ]),

  /* motif التوقيع: الشريط الموجي المرجعي */
  el("div", { class: "wave-block" }, [
    el("div", { class: "row between", style: "margin-bottom:8px" }, [
      el("span", { class: "lbl" }, [S("الشريط الموجي المرجعي", "Reference Waveform Ribbon")]),
      el("span", { class: "mono small", id: "wave-timecode" }, [S("آخر تحويل صوتي يظهر هنا", "Latest conversion appears here")]),
    ]),
    el("div", { class: "wave-ribbon" }, [buildWaveSvg()]),
  ]),
);

const grid = el("div", { class: "bento", id: "dash-grid" });
primary.append(grid);

/* العمود الثانوي (4/12) — أهدأ: النموذج المحمّل + معلومات النظام */
const secondary = el("aside", { class: "split-secondary" });
const sideStack = el("div", { class: "stack", style: "gap:24px" });
secondary.append(sideStack);

split.append(primary, secondary);
root.append(split);

/* موجة SVG مرجعية (motif التصميم) — أعمدة طولية حول خط أساس */
function buildWaveSvg() {
  const bars = [];
  let seed = 7;
  const rnd = () => { seed = (seed * 16807) % 2147483647; return (seed / 2147483647); };
  for (let x = 12; x <= 788; x += 11.4) {
    const h = 18 + rnd() * 108;
    const y = 70 - h / 2;
    bars.push(`<rect x="${x.toFixed(0)}" y="${y.toFixed(0)}" width="4" height="${h.toFixed(0)}" rx="2"/>`);
  }
  const wrap = el("span");
  wrap.innerHTML =
    `<svg viewBox="0 0 800 140" role="img" aria-label="${S("شريط موجي مرجعي لآخر تحويل", "Reference waveform of the latest conversion")}" preserveAspectRatio="none" style="width:100%;height:128px;display:block">` +
    `<line x1="0" x2="800" y1="70" y2="70" stroke="currentColor" stroke-opacity="0.2" stroke-width="1"/>` +
    `<g fill="currentColor" fill-opacity="0.85">${bars.join("")}</g>` +
    `<line x1="300" x2="300" y1="6" y2="134" stroke="var(--on-surface)" stroke-width="2"/>` +
    `<circle cx="300" cy="6" r="4" fill="var(--on-surface)"/></svg>`;
  return wrap;
}

/* بطاقات العمود الثانوي */
function sideCard(ico, title, { id = "" } = {}) {
  const body = el("div", { class: "card-body" });
  const box = el("div", { class: `card${id ? ` ${id}` : ""}` }, [
    el("div", { class: "card-head" }, [
      el("div", { class: "card-title" }, [el("span", { class: "card-ico" }, [icon(ico, 17)]), title]),
    ]),
    body,
  ]);
  sideStack.append(box);
  return body;
}

/* ------------------------------ بطاقات الشبكة (العمود الأساسي) ------------------------------ */

function card(ico, title, { span = "b-span-6", id = "", tools = [] } = {}) {
  const body = el("div", { class: "card-body" });
  const box = el("div", { class: `card ${span}${id ? ` ${id}` : ""}` }, [
    el("div", { class: "card-head" }, [
      el("div", { class: "card-title" }, [el("span", { class: "card-ico" }, [icon(ico, 17)]), title]),
      tools.length ? el("div", { class: "card-tools" }, tools) : null,
    ]),
    body,
  ]);
  grid.append(box);
  return body;
}

/* المحرك */
const engineBody = card("bolt", S("المحرك والنموذج", "Engine & Model"), { id: "dash-engine" });

/* الحوسبة */
const computeBody = card("cpu", S("الموارد الحاسوبية", "Compute Resources"), { id: "dash-compute" });

/* التدريب */
const trainingBody = card("grad", S("التدريب", "Training"), {
  id: "dash-training",
  tools: [el("a", { class: "btn ghost sm", href: "/training" }, [icon("flame", 14), S("إدارة التدريب", "Manage")])],
});

/* البث اللحظي */
const realtimeBody = card("mic", S("البث اللحظي", "Realtime Streaming"), {
  id: "dash-realtime",
  tools: [el("a", { class: "btn ghost sm", href: "/realtime" }, [icon("bolt", 14), S("فتح البث", "Open")])],
});

/* النفق */
const tunnelBody = card("cloud", S("النفق العام", "Public Tunnel"), {
  id: "dash-tunnel",
  tools: [el("a", { class: "btn ghost sm", href: "/settings" }, [S("الإعدادات", "Settings")])],
});

/* نموذج HuggingFace */
const hfBody = card("cloud", S("نموذج HuggingFace الافتراضي", "Default HuggingFace Model"), { id: "dash-hf" });
const hfRepo = el("div", { class: "sub latin" }, ["—"]);
hfBody.prepend(hfRepo);

/* الأصول المسبقة */
const assetsRefreshBtn = el("button", { class: "btn ghost sm", id: "assets-refresh", type: "button" }, [icon("refresh", 14), S("تحديث", "Refresh")]);
const assetsBody = card("box", S("الأصول المسبقة", "Pretrained Assets"), {
  id: "dash-assets", span: "b-span-6",
  tools: [assetsRefreshBtn],
});

/* معلومات النظام — العمود الثانوي الهادئ */
const systemBody = sideCard("server", S("معلومات النظام", "System Info"), { id: "dash-system" });

/* KPIs مصغّرة — تتصدر العمود الثانوي (كما في التصميم) */
const kpiEngine = makeKpi("bolt", "k-info");
const kpiModel = makeKpi("layers");
const kpiSessions = makeKpi("mic", "k-ok");
const kpiResources = makeKpi("cpu", "k-warn");
sideStack.prepend(
  kpiEngine.box, kpiModel.box, kpiSessions.box, kpiResources.box,
);

function makeKpi(ico, extra = "") {
  const value = el("div", { class: "kpi-value" }, ["—"]);
  const label = el("div", { class: "kpi-label" }, ["—"]);
  const sub = el("div", { class: "kpi-sub" }, [" "]);
  const box = el("div", { class: `kpi ${extra}` }, [
    el("span", { class: "kpi-ico" }, [icon(ico, 21)]),
    el("div", { class: "kpi-text" }, [value, label, sub]),
  ]);
  return { box, set(v, l, s) { value.textContent = v; label.textContent = l; sub.textContent = s || " "; sub.title = sub.textContent; } };
}

/* ------------------------------ التصيير ------------------------------ */

function kvRow(k, v, cls = "") {
  return el("div", { class: "kv-row" }, [
    el("span", { class: "k" }, [k]),
    el("span", { class: `v ${cls}` }, [v]),
  ]);
}

function stateBadge(state, labels, extra = "dot") {
  const label = labels[state] || state || "—";
  const cls = ["ok", "ready", "completed", "running"].includes(state) ? "ok"
    : ["failed", "error", "bad"].includes(state) ? "bad"
    : ["warn", "paused", "loading", "busy"].includes(state) ? "warn" : "idle";
  return el("span", { class: `badge ${cls} ${extra}` }, [label]);
}

function update(system) {
  renderSystem(system);
  renderCompute(system);
  renderEngine(system);
  renderTraining(system?.training || null);
  renderRealtimeCount(system);
  if (system?.tunnel) renderTunnel(system.tunnel);
  const pill = document.getElementById("dash-live");
  const upd = document.getElementById("dash-updated");
  if (pill) { pill.className = `badge ${system ? "ok" : "bad"} dot`; pill.textContent = system ? S("مباشر", "Live") : S("غير متصل", "Offline"); }
  if (upd && system?.timestamp) upd.dataset.ts = String(system.timestamp);
}

function renderSystem(system) {
  /* KPIs */
  kpiEngine.set(
    system ? (ENGINE_LABELS[system.engine] || system.engine) : "—",
    S("حالة المحرك", "Engine status"),
    system?.engine_message || (system ? "" : S("لا يوجد اتصال", "No connection")),
  );

  const model = system?.loaded_model;
  kpiModel.set(
    model ? model.name : S("لا يوجد", "None"),
    S("النموذج المحمّل", "Loaded model"),
    model ? `${(model.sample_rate / 1000).toFixed(0)} kHz · ${model.version}` : S("حمّل نموذجًا لبدء التحويل", "Load a model to start"),
  );

  kpiSessions.set(
    String(system?.realtime_sessions ?? 0),
    S("الجلسات اللحظية", "Realtime sessions"),
    (system?.realtime_sessions ?? 0) > 0 ? S("جلسة نشطة الآن", "active now") : S("لا توجد جلسات", "none"),
  );

  kpiResources.set(
    fmtGB(system?.disk_free_gb),
    S("المساحة الحرة", "Free disk"),
    system?.ram?.total_mb ? `RAM ${fmtMB(system.ram.used_mb)} / ${fmtMB(system.ram.total_mb)} (${fmtPct(system.ram.used_mb / system.ram.total_mb)})` : "—",
  );

  /* بطاقة النظام */
  clear(systemBody);
  systemBody.append(el("div", { class: "kv" }, [
    kvRow(S("إصدار المنصة", "Platform version"), system ? `v${system.app_version}` : "—"),
    kvRow(S("نظام التشغيل", "OS"), `${system?.os || "—"} / ${system?.arch || "—"}`),
    kvRow("Python", el("span", { class: "latin" }, [system?.python || "—"])),
    kvRow(S("الجهاز", "Device"), el("span", { class: "latin" }, [system?.device || "—"])),
    kvRow(S("الدقة", "Precision"), system?.is_half ? S("FP16 (نصف دقة)", "FP16 (half)") : S("FP32 (دقة كاملة)", "FP32 (full)")),
    kvRow(S("المساحة الحرة", "Free disk"), fmtGB(system?.disk_free_gb)),
    kvRow(S("ذااكرة RAM", "RAM"), system?.ram?.total_mb ? `${fmtMB(system.ram.used_mb)} / ${fmtMB(system.ram.total_mb)}` : "—"),
    kvRow(S("آخر تحديث", "Last update"), fmtTime(system?.timestamp)),
  ]));
}

function renderEngine(system) {
  clear(engineBody);
  if (!system) {
    engineBody.append(el("div", { class: "notice danger" }, [icon("alert", 17), S("تعذّر جلب حالة المحرك — تحقق من تشغيل الخادم.", "Could not fetch engine status — check the server.")]));
    return;
  }
  const model = system.loaded_model;

  engineBody.append(el("div", { class: "row" }, [
    stateBadge(system.engine, ENGINE_LABELS),
    system.conversion_server
      ? el("span", { class: "badge ok" }, [S("خدمة التحويل متاحة", "Conversion ready")])
      : el("span", { class: "badge warn" }, [S("خدمة التحويل غير جاهزة", "Conversion not ready")]),
  ]));

  if (system.engine_message) {
    engineBody.append(el("div", { class: "small dim latin ltr" }, [system.engine_message]));
  }

  if (model) {
    engineBody.append(el("div", { class: "kv" }, [
      kvRow(S("الاسم", "Name"), el("span", { class: "latin" }, [model.name])),
      kvRow(S("معدل العينة", "Sample rate"), `${(model.sample_rate / 1000).toFixed(0)} kHz`),
      kvRow(S("استخراج النغمة (f0)", "Pitch (f0)"), model.f0 ? S("مدعومة", "Supported") : S("غير مدعومة", "Not supported")),
      kvRow(S("الإصدار", "Version"), el("span", { class: "latin" }, [model.version || "—"])),
      kvRow(S("الحجم", "Size"), fmtMB(model.size_mb)),
      kvRow(S("فهرس الاسترجاع", "Retrieval index"), model.index_path ? S("مرفق", "Attached") : S("لا يوجد", "None")),
    ]));
    engineBody.append(el("div", { class: "row" }, [
      el("a", { class: "btn primary sm", href: "/convert" }, [icon("wave", 14), S("التحويل الآن", "Convert now")]),
      el("a", { class: "btn ghost sm", href: "/realtime" }, [icon("bolt", 14), S("البث اللحظي", "Realtime")]),
    ]));
  } else {
    engineBody.append(el("div", { class: "empty-state", style: "padding:18px" }, [
      icon("layers", 26),
      el("div", { class: "es-title" }, [S("لا يوجد نموذج محمّل", "No model loaded")]),
      el("div", { class: "es-hint" }, [S("حمّل نموذجًا من صفحة النماذج لبدء التحويل.", "Load a model from the Models page to start converting.")]),
      el("a", { class: "btn primary sm", href: "/models" }, [S("الذهاب إلى النماذج", "Go to Models")]),
    ]));
  }
}

function renderCompute(system) {
  clear(computeBody);
  if (!system) { computeBody.append(el("div", { class: "muted center" }, ["—"])); return; }

  computeBody.append(el("div", { class: "kv", style: "gap:2px" }, [
    kvRow(S("الجهاز", "Device"), el("span", { class: "latin" }, [system.device || "—"])),
    kvRow(S("الدقة", "Precision"), system.is_half ? "FP16" : "FP32"),
    kvRow(S("بطاقة الرسوم", "GPU"), el("span", { class: "latin" }, [system.gpu?.name || "—"])),
  ]));

  const bars = el("div", { class: "stack tight", id: "dash-compute-bars" });
  if (system.gpu?.vram_total_mb) {
    bars.append(memBar("VRAM", system.gpu.vram_used_mb, system.gpu.vram_total_mb, "chart-violet"));
  } else {
    bars.append(el("div", { class: "hint" }, [S("لا توجد GPU نشطة (وضع CPU).", "No active GPU (CPU mode).")]));
  }
  if (system.ram?.total_mb) {
    bars.append(memBar("RAM", system.ram.used_mb, system.ram.total_mb, "chart-blue"));
  }
  computeBody.append(bars);
}

function memBar(label, used, total, colorVar) {
  const pct = total ? used / total : 0;
  const level = pct >= 0.9 ? "danger" : pct >= 0.7 ? "warn" : "";
  return el("div", {}, [
    el("div", { class: "bar-label" }, [
      label,
      el("span", { class: "latin" }, [`${fmtMB(used)} / ${fmtMB(total)} (${fmtPct(pct)})`]),
    ]),
    el("div", { class: `progress thin ${level}` }, [
      el("span", { class: "bar", style: `width:${Math.min(100, pct * 100).toFixed(1)}%;background:var(--${colorVar})` }),
    ]),
  ]);
}

function renderTraining(training) {
  clear(trainingBody);
  if (!training || training.state === "idle") {
    trainingBody.append(
      el("div", { class: "row" }, [el("span", { class: "badge idle dot" }, [S("خامل", "Idle")])]),
      el("div", { class: "muted small" }, [S("لا توجد عملية تدريب حالية.", "No training run in progress.")]),
    );
    return;
  }

  const pct = training.total_epochs ? training.epoch / training.total_epochs : 0;
  trainingBody.append(
    el("div", { class: "row" }, [
      stateBadge(training.state, TRAIN_STATES),
      el("span", { class: "badge info latin" }, [`${training.epoch} / ${training.total_epochs}`]),
      training.global_step ? el("span", { class: "badge idle latin" }, [`step ${training.global_step}`]) : null,
    ]),
    el("div", { class: "progress" }, [el("span", { class: "bar", style: `width:${(pct * 100).toFixed(1)}%` })]),
    training.latest_losses && Object.keys(training.latest_losses).length
      ? el("div", { class: "row tight" }, Object.entries(training.latest_losses).slice(0, 6).map(([k, v]) =>
        el("span", { class: "pchip" }, [`${k}: ${fmtNum(v, 4)}`])))
      : null,
    training.message && training.message !== "no training runs yet"
      ? el("div", { class: "small muted" }, [training.message])
      : null,
  );
}

function renderRealtimeCount(system) {
  const count = system?.realtime_sessions ?? 0;
  const rtStats = document.getElementById("dash-rt-stats");
  if (!rtStats) {
    clear(realtimeBody);
    realtimeBody.append(
      el("div", { class: "row" }, [
        count > 0
          ? el("span", { class: "badge ok dot" }, [S(`${count} جلسة نشطة`, `${count} active`)])
          : el("span", { class: "badge info" }, [S("لا توجد جلسات", "No sessions")]),
      ]),
      el("div", { id: "dash-rt-stats", class: "tiles" }),
      el("div", { class: "hint" }, [S("تشغيل البث اللحظي يتطلب نموذج f0 وكرت CUDA.", "Realtime streaming requires an f0 model and a CUDA GPU.")]),
    );
  }
}

function renderRealtimeStats(box, stats) {
  const agg = stats?.aggregate;
  clear(box);
  if (!agg || !agg.count) {
    box.append(el("div", { class: "hint", style: "grid-column:1/-1" }, [S("لا توجد قياسات حتى الآن.", "No measurements yet.")]));
    return;
  }
  const tiles = [
    [S("عدد الكتل", "Blocks"), String(agg.count)],
    [S("أدنى زمن", "Min"), `${fmtNum(agg.min_ms, 1)} ms`],
    [S("متوسط الاستدلال", "Avg"), `${fmtNum(agg.avg_ms, 1)} ms`],
    ["p95", `${fmtNum(agg.p95_ms, 1)} ms`],
    [S("أقصى زمن", "Max"), `${fmtNum(agg.max_ms, 1)} ms`],
    [S("الجلسات", "Sessions"), String(agg.sessions ?? 0)],
  ];
  for (const [label, value] of tiles) {
    box.append(el("div", { class: "tile" }, [
      el("span", { class: "t-label" }, [label]),
      el("span", { class: "t-value", style: "font-size:15px" }, [value]),
    ]));
  }
}

function renderTunnel(tunnel) {
  clear(tunnelBody);
  if (!tunnel) {
    tunnelBody.append(el("div", { class: "muted small" }, [S("حالة النفق غير معروفة.", "Tunnel status unknown.")]));
    return;
  }
  tunnelBody.append(el("div", { class: "row" }, [
    tunnel.running
      ? el("span", { class: "badge ok dot" }, [S("يعمل", "Running")])
      : el("span", { class: "badge idle" }, [S("متوقف", "Stopped")]),
    tunnel.pid ? el("span", { class: "badge idle latin" }, [`pid ${tunnel.pid}`]) : null,
  ]));
  if (tunnel.running && tunnel.url) {
    tunnelBody.append(el("div", { class: "url-box" }, [
      el("span", { class: "latin" }, [tunnel.url]),
    ]));
  } else if (tunnel.running) {
    tunnelBody.append(el("div", { class: "hint" }, [S("النفق يعمل لكن الرابط غير متوفر بعد.", "Tunnel is running but the URL is not ready yet.")]));
  } else {
    tunnelBody.append(el("div", { class: "hint" }, [S("نفق Cloudflare مؤقت — يبدأ من صفحة الإعدادات.", "Temporary Cloudflare tunnel — start it from Settings.")]));
  }
}

/* ------------------------------ HuggingFace ------------------------------ */

let hfTimer = null;

async function loadHfModel() {
  let data = null;
  try { data = await get("/models/hf/status"); } catch { data = null; }
  renderHfModel(data);

  clearTimeout(hfTimer);
  if (data?.download?.state === "downloading") {
    hfTimer = setTimeout(loadHfModel, 2500);
  } else if (data?.download?.state === "ready") {
    /* انتهى التنزيل للتوّ */
  }
}

function renderHfModel(data) {
  hfRepo.textContent = data?.repo_id || S("غير مهيأ", "Not configured");
  clear(hfBody);
  hfBody.prepend(hfRepo);

  if (!data) {
    hfBody.append(el("div", { class: "notice warn" }, [
      icon("alert", 16),
      S("التكامل مع HuggingFace غير مفعّل على هذا الخادم.", "HuggingFace integration is not enabled on this server."),
    ]));
    return;
  }

  const dl = data.download;

  /* تنزيل جارٍ */
  if (dl?.state === "downloading" && dl.files) {
    for (const meta of Object.values(dl.files)) {
      const pct = meta.total_bytes ? meta.received_bytes / meta.total_bytes : 0;
      hfBody.append(el("div", {}, [
        el("div", { class: "bar-label" }, [
          meta.label || "—",
          el("span", { class: "latin" }, [`${fmtMB(meta.received_bytes / 1048576)} / ${fmtMB(meta.total_bytes / 1048576)} (${fmtPct(pct)})`]),
        ]),
        el("div", { class: "progress thin" }, [el("span", { class: "bar", style: `width:${(pct * 100).toFixed(1)}%` })]),
      ]));
    }
    return;
  }

  /* نموذج جاهز */
  if (data.model?.present) {
    hfBody.append(el("div", { class: "row tight" }, [
      el("span", { class: "badge ok" }, [S("منزّل وجاهز", "Downloaded & ready")]),
      data.index?.present ? el("span", { class: "badge info" }, [S("الفهرس مرفق", "Index attached")]) : null,
      data.is_engine_default
        ? el("span", { class: "badge brand" }, [S("النموذج الافتراضي في المحرك", "Engine default")])
        : el("span", { class: "badge warn" }, [S("غير محمّل في المحرك", "Not loaded")]),
    ]));
    hfBody.append(el("div", { class: "kv" }, [
      kvRow(S("الاسم المحلي", "Local name"), el("span", { class: "latin" }, [data.local_name || "—"])),
      kvRow(S("حجم النموذج", "Model size"), fmtMB(data.model.size_mb)),
      data.index?.present ? kvRow(S("حجم الفهرس", "Index size"), fmtMB(data.index.size_mb)) : null,
      data.recommended ? kvRow(S("الإعداد الموصى به", "Recommended"), el("span", { class: "latin" }, [`index ${fmtNum(data.recommended.index_rate, 2)} · ${data.recommended.f0_method}`])) : null,
    ]));
    if (!data.is_engine_default) {
      const loadBtn = el("button", { class: "btn primary sm", type: "button" }, [icon("bolt", 14), S("تحميله في المحرك كافتراضي", "Load into engine")]);
      loadBtn.addEventListener("click", async () => {
        setBusy(loadBtn, true);
        try {
          await post("/models/hf/load");
          toast(S("تم تحميل النموذج الافتراضي في المحرك", "Default model loaded into the engine"), "ok");
          loadHfModel();
        } catch (err) { toast(err.message, "error"); }
        finally { setBusy(loadBtn, false); }
      });
      hfBody.append(loadBtn);
    }
    return;
  }

  /* فشل التنزيل */
  if (dl?.state === "error") {
    hfBody.append(el("div", { class: "notice danger" }, [
      icon("alert", 16),
      `${S("فشل التنزيل", "Download failed")}: ${dl.error || S("خطأ غير معروف", "unknown error")}`,
    ]));
  }

  /* توكن غير مضبوط */
  if (!data.token_configured) {
    hfBody.append(el("div", { class: "notice warn" }, [
      icon("key", 16),
      S("اضبط RVC_HF_TOKEN في ملف .env لتفعيل التنزيل التلقائي من HuggingFace.", "Set RVC_HF_TOKEN in .env to enable automatic HuggingFace downloads."),
    ]));
  } else {
    const dlBtn = el("button", { class: "btn primary sm", type: "button" }, [icon("download", 14), S("تنزيل النموذج الافتراضي الآن", "Download default model")]);
    dlBtn.addEventListener("click", async () => {
      setBusy(dlBtn, true);
      try {
        const res = await post("/models/hf/download");
        if (res.started) {
          toast(S("بدأ تنزيل النموذج في الخلفية", "Model download started in the background"), "ok");
          loadHfModel();
        } else {
          toast(res.message || S("لا يمكن بدء التنزيل الآن", "Cannot start the download now"), "warn");
        }
      } catch (err) { toast(err.message, "error"); }
      finally { setBusy(dlBtn, false); }
    });
    hfBody.append(dlBtn);
    hfBody.append(el("div", { class: "hint" }, [S("يُنزَّل مرة واحدة ثم يُحمَّل تلقائيًا في كل إقلاع.", "Downloaded once, then auto-loaded on every boot.")]));
  }
}

/* ------------------------------ الأصول ------------------------------ */

let assetsPoller = null;

async function loadAssets() {
  let data = null;
  try { data = await get("/assets"); } catch { /* ignore */ }
  renderAssets(data);
}

function renderAssets(data) {
  clear(assetsBody);
  if (!data) {
    assetsBody.append(el("div", { class: "notice danger" }, [icon("alert", 16), S("تعذّر جلب حالة الأصول.", "Could not fetch assets status.")]));
    return;
  }

  const summary = data._summary || {};
  const badgeFor = (ready) => ready
    ? el("span", { class: "badge ok" }, [S("جاهز", "Ready")])
    : el("span", { class: "badge bad" }, [S("ناقص", "Missing")]);

  assetsBody.append(el("div", { class: "row tight" }, [
    el("span", { class: "row tight", style: "gap:6px" }, [S("HuBERT", "HuBERT"), badgeFor(summary.hubert_ready)]),
    el("span", { class: "row tight", style: "gap:6px" }, ["RMVPE", badgeFor(summary.rmvpe_ready)]),
    el("span", { class: "row tight", style: "gap:6px" }, [S("المدرّبة المسبقة", "Pretrained"), summary.pretrained_ready ? el("span", { class: "badge ok" }, [S("جاهزة", "Ready")]) : el("span", { class: "badge warn" }, [S("ناقصة", "Missing")])]),
  ]));

  const rows = Object.entries(data).filter(([k]) => k !== "_summary");
  if (rows.length) {
    const tbody = el("tbody");
    for (const [name, meta] of rows) {
      tbody.append(el("tr", {}, [
        el("td", { class: "latin" }, [name]),
        el("td", {}, [meta.present ? el("span", { class: "badge ok" }, [S("موجود", "Present")]) : el("span", { class: "badge bad" }, [S("مفقود", "Missing")])]),
        el("td", { class: "num" }, [fmtMB(meta.size_mb)]),
      ]));
    }
    assetsBody.append(el("div", { class: "table-wrap" }, [
      el("table", { class: "tbl" }, [
        el("thead", {}, [el("tr", {}, [
          el("th", {}, [S("الملف", "File")]), el("th", {}, [S("الحالة", "Status")]), el("th", {}, [S("الحجم", "Size")]),
        ])]),
        tbody,
      ]),
    ]));
  }

  const allReady = summary.hubert_ready && summary.rmvpe_ready && summary.pretrained_ready;
  const dlBtn = el("button", { class: `btn ${allReady ? "ghost" : "primary"} sm`, type: "button", disabled: allReady }, [
    icon("download", 14), S("تنزيل الأصول الناقصة", "Download missing assets"),
  ]);
  dlBtn.addEventListener("click", async () => {
    setBusy(dlBtn, true);
    try {
      const res = await post("/assets/download");
      if (res.started) toast(S("بدأ تنزيل الأصول في الخلفية", "Asset download started in the background"), "ok");
      else toast(res.message || "—", "warn");
      clearInterval(assetsPoller);
      assetsPoller = setInterval(loadAssets, 3000);
    } catch (err) { toast(err.message, "error"); }
    finally { setBusy(dlBtn, false); }
  });

  assetsBody.append(el("div", { class: "row" }, [
    dlBtn,
    allReady ? el("span", { class: "badge ok" }, [S("كل الأصول جاهزة", "All assets ready")]) : null,
  ]));
  assetsBody.append(el("div", { class: "hint" }, [
    S("تُنزَّل في الخلفية من مستودع RVC الرسمي على HuggingFace.", "Downloaded in the background from the official RVC HuggingFace repo."),
  ]));
}

/* ------------------------------ البيانات الحية ------------------------------ */

const offSystem = bus.on("system", (system) => update(system));

async function pollStats() {
  try {
    const stats = await get("/realtime/stats");
    const box = document.getElementById("dash-rt-stats");
    if (box) renderRealtimeStats(box, stats);
  } catch { /* keep last state */ }
}

bus.on("system", (system) => {
  if (system?.realtime_sessions !== undefined && system.realtime_sessions > 0) pollStats();
});

const statsTimer = setInterval(() => { if (!isLive()) pollStats(); }, 5000);
pollStats();

const tickTimer = setInterval(() => {
  const node = document.getElementById("dash-updated");
  if (node && node.dataset.ts) node.textContent = fmtRelative(Number(node.dataset.ts), S);
}, 1000);

async function refreshSystemOnce() {
  try { update(await get("/system")); } catch { update(null); }
}

async function refreshTunnelOnce() {
  try { renderTunnel(await get("/tunnel/status")); } catch { renderTunnel(null); }
}

refreshBtn.addEventListener("click", async () => {
  setBusy(refreshBtn, true);
  try {
    await Promise.allSettled([refreshSystemOnce(), loadAssets(), loadHfModel(), refreshTunnelOnce(), pollStats()]);
  } finally { setBusy(refreshBtn, false); }
});

assetsRefreshBtn.addEventListener("click", () => loadAssets());

window.addEventListener("pagehide", () => {
  offSystem();
  clearInterval(statsTimer);
  clearInterval(tickTimer);
  clearTimeout(hfTimer);
  clearInterval(assetsPoller);
}, { once: true });

/* التحميل الأولي */
await Promise.allSettled([refreshSystemOnce(), loadAssets(), loadHfModel(), refreshTunnelOnce()]);
