/* ============================================================
   dashboard.js — لوحة التحكم (Dashboard v3)
   ------------------------------------------------------------
   واجهة مراقبة حيّة لمنصة الصوت:
   - صفّ مؤشرات KPI في الأعلى (حالة المحرك / النموذج / الجلسات / الموارد)
   - شبكة بطاقات مرتّبة (bento): المحرك، المعالج، التدريب، الجلسات اللحظية،
     النفق، نموذج HuggingFace، الأصول المسبقة، معلومات النظام
   - كل البيانات حقيقية من /api/system + /api/assets + /api/models/hf/status
     + /api/tunnel/status + /api/realtime/stats، عبر بث SSE + استقصاء احتياطي
   - لا React، لا تبعيات ثقيلة: DOM خالص + CSS
   ============================================================ */

import {
  bus, get, post, toast, el, clear, icon,
  ENGINE_LABELS, TRAIN_STATES, fmtNum, fmtMB, fmtGB, fmtMs, fmtPct, fmtTime, fmtRelative,
  setBusy, isLive,
} from "../api.js";

export default { mount };

let hfTimer = null;       // polling handle for the HF model download progress
let assetsPoller = null;  // polling handle for assets download progress
let statsTimer = null;    // realtime stats fallback poll
let tickTimer = null;     // 1s "last updated" clock tick

/* ------------------------------ mount ------------------------------ */

async function mount(root) {
  const offSystem = bus.on("system", (system) => update(system));

  root.replaceChildren(buildShell());

  async function refreshSystemOnce() {
    try { update(await get("/system")); }
    catch { update(null); }
  }
  async function refreshTunnelOnce() {
    try { renderTunnel(await get("/tunnel/status")); }
    catch { renderTunnel(null); }
  }
  async function pollStats() {
    try {
      const stats = await get("/realtime/stats");
      const box = document.getElementById("dash-rt-stats");
      if (box) renderRealtimeStats(box, stats);
    } catch { /* latency panel keeps its last state on failure */ }
  }

  /* realtime aggregate stats also arrive with every system snapshot over SSE */
  const offRt = bus.on("system", (system) => {
    if (system?.realtime_sessions !== undefined && system.realtime_sessions > 0) pollStats();
  });

  /* poll realtime stats only as fallback while SSE is down */
  statsTimer = setInterval(() => { if (!isLive()) pollStats(); }, 5000);
  pollStats();

  /* assets refresh button (header) */
  const assetsRefresh = document.getElementById("assets-refresh");
  if (assetsRefresh) assetsRefresh.addEventListener("click", () => loadAssets());

  /* header refresh button — re-pull every data source */
  const refreshBtn = document.getElementById("dash-refresh");
  if (refreshBtn) {
    refreshBtn.addEventListener("click", async () => {
      setBusy(refreshBtn, true, "");
      try {
        await Promise.allSettled([refreshSystemOnce(), loadAssets(), loadHfModel(), refreshTunnelOnce(), pollStats()]);
      } finally { setBusy(refreshBtn, false); }
    });
  }

  /* "last updated" ticker */
  const updatedNode = () => document.getElementById("dash-updated");
  tickTimer = setInterval(() => {
    const node = updatedNode();
    if (node && node.dataset.ts) node.textContent = fmtRelative(Number(node.dataset.ts));
  }, 1000);

  await Promise.allSettled([refreshSystemOnce(), loadAssets(), loadHfModel(), refreshTunnelOnce()]);

  function update(system) {
    renderSystem(system);
    renderCompute(system);
    renderEngine(system);
    updateKpi(system);
    renderTraining(system?.training || null);
    renderRealtimeCount(system);
    if (system?.tunnel) renderTunnel(system.tunnel);
    markUpdated();
  }

  return function cleanup() {
    offSystem();
    offRt();
    if (statsTimer) clearInterval(statsTimer);
    if (tickTimer) clearInterval(tickTimer);
    if (hfTimer) { clearInterval(hfTimer); hfTimer = null; }
    if (assetsPoller) { clearInterval(assetsPoller); assetsPoller = null; }
    statsTimer = null; tickTimer = null;
  };
}

function markUpdated() {
  const node = document.getElementById("dash-updated");
  if (!node) return;
  const ts = Date.now() / 1000;
  node.dataset.ts = String(ts);
  node.textContent = fmtRelative(ts);
}

/* ------------------------------ shell ------------------------------ */

function buildShell() {
  const shell = el("div", { class: "dash", id: "dash-root" });

  /* ----- page header ----- */
  shell.append(el("header", { class: "dash-header" }, [
    el("div", { class: "dash-head-main" }, [
      el("div", { class: "dash-title-row" }, [
        el("h1", { class: "dash-title" }, ["لوحة التحكم"]),
        el("span", { class: "live-pill", id: "dash-live", dataset: { state: "ok" } }, [
          el("span", { class: "live-dot-mini" }),
          el("span", { id: "dash-live-label" }, ["مباشر"]),
        ]),
      ]),
      el("p", { class: "dash-sub" }, [
        "نظرة عامة حيّة على حالة المحرك، المعالج، التدريب، الجلسات، والأصول — تُحدَّث تلقائياً.",
      ]),
    ]),
    el("div", { class: "dash-head-actions" }, [
      el("span", { class: "updated-pill", id: "dash-updated-wrap" }, [
        icon("clock", 13),
        el("span", { id: "dash-updated" }, ["—"]),
      ]),
      el("button", { class: "btn sm icon-btn", type: "button", id: "dash-refresh", title: "تحديث الكل" }, [
        icon("refresh", 15), el("span", { class: "btn-text" }, ["تحديث"]),
      ]),
    ]),
  ]));

  /* ----- KPI row ----- */
  shell.append(el("section", { class: "kpi-grid", id: "dash-kpi", "aria-label": "مؤشرات رئيسية" }, [
    kpi("المحرك", "—", "kpi-engine", "bolt", "حالة محرك التحويل"),
    kpi("النموذج المحمّل", "—", "kpi-model", "cpu", "النموذج النشط في المحرك"),
    kpi("الجلسات اللحظية", "—", "kpi-sessions", "wave", "جلسات البث اللحظي النشطة"),
    kpi("الموارد", "—", "kpi-resources", "db", "المساحة الحرة / الذاكرة"),
  ]));

  /* ----- quick actions ----- */
  shell.append(el("section", { class: "quick-actions", "aria-label": "إجراءات سريعة" }, [
    el("span", { class: "qa-label" }, ["إجراءات سريعة"]),
    el("a", { class: "qa-btn", href: "#models" }, [icon("cpu", 15), "النماذج"]),
    el("a", { class: "qa-btn", href: "#convert" }, [icon("wave", 15), "تحويل ملفات"]),
    el("a", { class: "qa-btn", href: "#realtime" }, [icon("mic", 15), "البث اللحظي"]),
    el("a", { class: "qa-btn", href: "#training" }, [icon("brain", 15), "التدريب"]),
    el("a", { class: "qa-btn", href: "#optimizer" }, [icon("target", 15), "التحسين الذكي"]),
    el("a", { class: "qa-btn", href: "#analytics" }, [icon("chart", 15), "التحليلات"]),
  ]));

  /* ----- main bento grid ----- */
  const grid = el("section", { class: "dash-grid", id: "dash-grid" }, []);

  /* engine */
  grid.append(cardShell({
    id: "dash-engine-card", cls: "span-7", title: "المحرك والنموذج المحمّل", sub: "Engine", iconName: "cpu",
    bodyId: "dash-engine", body: [loading()],
  }));

  /* compute */
  grid.append(cardShell({
    id: "dash-compute-card", cls: "span-5", title: "المعالج والذاكرة", sub: "Device", iconName: "gauge",
    body: [
      el("dl", { class: "kv kv-grid", id: "dash-compute" }, []),
      el("div", { class: "stack", id: "dash-compute-bars", style: "margin-top:14px" }, []),
    ],
  }));

  /* training */
  grid.append(cardShell({
    id: "dash-training-card", cls: "span-4", title: "التدريب", sub: "Training", iconName: "brain",
    bodyId: "dash-training", body: [loading()],
    foot: el("a", { class: "card-link", href: "#training" }, ["فتح تبويب التدريب", icon("logout", 13)]),
  }));

  /* realtime */
  grid.append(cardShell({
    id: "dash-rt-card", cls: "span-4", title: "الجلسات اللحظية", sub: "Realtime", iconName: "wave",
    body: [
      el("div", { id: "dash-rt-count" }, [el("span", { class: "badge info" }, ["— جلسة"])]),
      el("div", { class: "mt", id: "dash-rt-stats" }, []),
    ],
    foot: el("a", { class: "card-link", href: "#realtime" }, ["فتح البث اللحظي", icon("logout", 13)]),
  }));

  /* tunnel */
  grid.append(cardShell({
    id: "dash-tunnel-card", cls: "span-4", title: "النفق العام", sub: "Cloudflare Tunnel", iconName: "shield",
    bodyId: "dash-tunnel", body: [loading()],
    foot: el("a", { class: "card-link", href: "#settings" }, ["إدارة النفق من الإعدادات", icon("logout", 13)]),
  }));

  /* HuggingFace default model */
  grid.append(cardShell({
    id: "dash-hf", cls: "span-6", title: "نموذج HuggingFace الافتراضي", sub: "Iraqi-v3", iconName: "download",
    subId: "dash-hf-repo", bodyId: "dash-hf-box", body: [loading()],
  }));

  /* assets */
  grid.append(cardShell({
    id: "dash-assets", cls: "span-6", title: "الأصول المسبقة", sub: "HuBERT · RMVPE · Pretrained", iconName: "layers",
    bodyId: "dash-assets-body",
    actions: el("button", { class: "btn sm icon-btn", type: "button", id: "assets-refresh", title: "تحديث حالة الأصول" }, [icon("refresh", 14), el("span", { class: "btn-text" }, ["تحديث"])]),
    body: [loading("جارٍ التحقق من الأصول…")],
  }));

  /* system */
  grid.append(cardShell({
    id: "dash-system-card", cls: "span-12", title: "النظام", sub: "System", iconName: "list",
    body: [el("dl", { class: "kv kv-grid kv-4", id: "dash-system" }, [])],
  }));

  shell.append(grid);
  return shell;
}

function kpi(label, value, id, iconName, hint = "") {
  return el("div", { class: "kpi", title: hint }, [
    el("div", { class: "kpi-head" }, [
      el("span", { class: "kpi-label" }, [label]),
      el("span", { class: "kpi-icon" }, [icon(iconName, 16)]),
    ]),
    el("div", { class: "kpi-value", id }, [value]),
    el("div", { class: "kpi-sub", id: `${id}-sub` }, [""]),
  ]);
}

function cardShell({ id = "", cls = "", title, sub = "", subId = "", iconName = "info", bodyId = "", body = [], actions = null, foot = null }) {
  const card = el("article", { class: `card dash-card ${cls}`.trim(), ...(id ? { id } : {}) });
  const titleEl = el("h2", { class: "card-title" }, [
    el("span", { class: "card-title-icon" }, [icon(iconName, 16)]),
    el("span", { class: "card-title-text" }, [title]),
    sub ? el("span", { class: "sub latin", ...(subId ? { id: subId } : {}) }, [sub]) : null,
  ]);
  const head = el("div", { class: "card-head" }, [titleEl, actions]);
  card.append(head);
  const bodyWrap = el("div", { class: "card-body", ...(bodyId ? { id: bodyId } : {}) }, body);
  card.append(bodyWrap);
  if (foot) card.append(el("div", { class: "card-foot" }, [foot]));
  return card;
}

function loading(text = "…") {
  return el("div", { class: "loading-line" }, [el("span", { class: "spin" }), text]);
}


/* translate well-known backend engine messages for the Arabic UI */
function engineMessage(system) {
  const m = (system?.engine_message || "").trim();
  if (!m) return "";
  if (m === "no model loaded") return "لا يوجد نموذج محمّل";
  return m;
}

/* ------------------------------ KPI ------------------------------ */

function setKpi(id, value, sub = "", state = "") {
  const node = document.getElementById(id);
  if (node) { node.textContent = value; if (state) node.dataset.state = state; }
  const subNode = document.getElementById(`${id}-sub`);
  if (subNode) subNode.textContent = sub;
}

function updateKpi(system) {
  if (!system) {
    setKpi("kpi-engine", "—", "غير متصل");
    setKpi("kpi-model", "—", "");
    setKpi("kpi-sessions", "—", "");
    setKpi("kpi-resources", "—", "");
    setLive(false);
    return;
  }
  const state = system.engine;
  setKpi("kpi-engine", ENGINE_LABELS[state] || state, engineMessage(system), state);
  const loaded = system.loaded_model;
  setKpi("kpi-model", loaded ? loaded.name : "لا يوجد", loaded ? `${fmtNum(loaded.sample_rate / 1000, 1)} kHz · ${loaded.version || "—"}` : "حمّل نموذجاً من النماذج");
  setKpi("kpi-sessions", fmtNum(system.realtime_sessions, 0), system.realtime_sessions ? "جلسة نشطة" : "لا توجد جلسات");
  const disk = fmtGB(system.disk_free_gb);
  const ramPct = system.ram?.total_mb ? fmtPct(system.ram.used_mb / system.ram.total_mb) : "—";
  setKpi("kpi-resources", disk, `RAM ${ramPct}`);
  setLive(true);
}

function setLive(on) {
  const node = document.getElementById("dash-live");
  if (node) node.dataset.state = on ? "ok" : "error";
  const label = document.getElementById("dash-live-label");
  if (label) label.textContent = on ? "مباشر" : "غير متصل";
}

/* ------------------------------ system card ------------------------------ */

function renderSystem(system) {
  const dl = document.getElementById("dash-system");
  if (!dl) return;
  clear(dl);
  if (!system) { dl.append(...kv("إصدار المنصة", "—"), ...kv("نظام التشغيل", "—")); return; }
  dl.append(
    ...kv("إصدار المنصة", el("span", { class: "latin" }, [`v${system.app_version}`])),
    ...kv("نظام التشغيل", el("span", { class: "latin" }, [`${system.os} / ${system.arch}`])),
    ...kv("Python", el("span", { class: "latin" }, [system.python])),
    ...kv("الجهاز", el("span", { class: "latin" }, [system.device])),
    ...kv("الدقة", system.is_half ? "FP16 (نصف دقة)" : "FP32 (دقة كاملة)"),
    ...kv("المساحة الحرة", fmtGB(system.disk_free_gb)),
    ...kv("ذاكرة RAM", `${fmtMB(system.ram?.used_mb)} / ${fmtMB(system.ram?.total_mb)}`),
    ...kv("آخر تحديث", el("span", { class: "latin small" }, [fmtTime(system.timestamp)])),
  );
}

function kv(key, value) {
  const dt = el("dt", {}, [key]);
  const dd = el("dd", {});
  dd.append(value instanceof Node ? value : document.createTextNode(String(value)));
  return [dt, dd];
}

/* ------------------------------ compute card ------------------------------ */

function bar(label, used, total, unit = "MB") {
  const frac = total > 0 ? Math.min(1, used / total) : 0;
  const level = frac >= 0.9 ? "danger" : frac >= 0.7 ? "warn" : "";
  return el("div", { class: "meter-block" }, [
    el("div", { class: "progress-label" }, [
      label,
      el("span", { class: "latin" }, [`${fmtNum(used, 0)} / ${fmtNum(total, 0)} ${unit} (${fmtPct(frac)})`]),
    ]),
    el("div", { class: `progress amber ${level}`.trim() }, [el("div", { class: "bar", style: `width:${(frac * 100).toFixed(1)}%` })]),
  ]);
}

function renderCompute(system) {
  const dl = document.getElementById("dash-compute");
  const bars = document.getElementById("dash-compute-bars");
  if (!dl || !bars) return;
  clear(dl); clear(bars);
  if (!system) { dl.append(...kv("الجهاز", "—")); return; }
  dl.append(
    ...kv("الجهاز", el("span", { class: "latin" }, [system.device])),
    ...kv("الدقة", system.is_half ? "FP16 (نصف دقة)" : "FP32 (دقة كاملة)"),
    ...kv("بطاقة GPU", system.gpu?.name ? el("span", { class: "latin" }, [system.gpu.name]) : "—"),
  );
  if (system.gpu && system.gpu.vram_total_mb) {
    bars.append(bar("VRAM — ذاكرة الفيديو", system.gpu.vram_used_mb || 0, system.gpu.vram_total_mb));
  } else {
    bars.append(el("p", { class: "muted small", style: "margin:0" }, ["لا توجد GPU نشطة (وضع CPU)."]));
  }
  if (system.ram && system.ram.total_mb) {
    bars.append(bar("RAM — ذاكرة النظام", system.ram.used_mb || 0, system.ram.total_mb));
  }
}

/* ------------------------------ engine card ------------------------------ */

function renderEngine(system) {
  const box = document.getElementById("dash-engine");
  if (!box) return;
  clear(box);
  if (!system) { box.append(el("p", { class: "muted" }, ["لا يوجد اتصال."])); return; }

  const state = system.engine;
  const head = el("div", { class: "engine-head" }, [
    el("span", { class: `badge ${state} dot` }, [ENGINE_LABELS[state] || state]),
    system.conversion_server
      ? el("span", { class: "badge ok" }, ["خدمة التحويل متاحة"])
      : el("span", { class: "badge warn" }, ["خدمة التحويل غير جاهزة"]),
  ]);
  box.append(head);
  if (system.engine_message) {
    box.append(el("p", { class: "small muted engine-msg" }, [engineMessage(system)]));
  }

  const loaded = system.loaded_model;
  if (loaded) {
    box.append(el("div", { class: "mt" }, [
      el("dl", { class: "kv kv-grid" }, [
        ...kv("الاسم", loaded.name),
        ...kv("معدل العينة", `${fmtNum(loaded.sample_rate / 1000, 1)} kHz`),
        ...kv("الطبقة (f0)", loaded.f0 ? "مدعومة" : "غير مدعومة"),
        ...kv("الإصدار", el("span", { class: "latin" }, [loaded.version])),
        ...kv("الحجم", fmtMB(loaded.size_mb)),
        ...kv("الفهرس", loaded.index_path ? el("span", { class: "latin small" }, ["مرفق"]) : "لا يوجد"),
      ]),
    ]));
    box.append(el("div", { class: "row mt" }, [
      el("a", { class: "btn sm", href: "#convert" }, ["الانتقال إلى التحويل"]),
      el("a", { class: "btn sm ghost", href: "#realtime" }, ["البث اللحظي"]),
    ]));
  } else {
    box.append(el("p", { class: "muted small mt" }, ["لا يوجد نموذج محمّل — حمّل نموذجًا من تبويب النماذج."]));
    box.append(el("a", { class: "btn sm primary mt", href: "#models" }, ["فتح تبويب النماذج"]));
  }
}

/* ------------------------------ training card ------------------------------ */

function renderTraining(training) {
  const box = document.getElementById("dash-training");
  if (!box) return;
  clear(box);

  const idle = !training || !training.state || training.state === "idle";
  if (idle) {
    box.append(el("div", { class: "idle-state" }, [
      el("span", { class: "badge info dot" }, ["خامل"]),
      el("p", { class: "muted small mt", style: "margin-bottom:0" }, ["لا توجد عملية تدريب حالية."]),
    ]));
    return;
  }

  const stateLabel = TRAIN_STATES[training.state] || training.state;
  box.append(el("div", { class: "row" }, [
    el("span", { class: `badge ${training.state} dot` }, [stateLabel]),
    el("span", { class: "small dim" }, [`الدورة ${fmtNum(training.epoch, 0)} / ${fmtNum(training.total_epochs, 0)}`]),
    training.global_step ? el("span", { class: "small latin dim" }, [`step ${training.global_step}`]) : null,
  ]));
  const frac = training.total_epochs > 0 ? Math.min(1, training.epoch / training.total_epochs) : 0;
  box.append(el("div", { class: "mt" }, [
    el("div", { class: "progress" }, [el("div", { class: "bar", style: `width:${(frac * 100).toFixed(1)}%` })]),
    el("div", { class: "progress-label" }, [el("span", {}, ["تقدم الدورات"]), el("span", {}, [fmtPct(frac)])]),
  ]));
  const losses = training.latest_losses || {};
  const keys = Object.keys(losses);
  if (keys.length) {
    const lossRow = el("div", { class: "row small mt" });
    for (const k of keys) lossRow.append(el("span", { class: "badge" }, [`${k}: ${fmtNum(losses[k], 4)}`]));
    box.append(lossRow);
  }
  if (training.message && !["no training runs yet"].includes(training.message)) {
    box.append(el("p", { class: "small muted mt", style: "margin-bottom:0" }, [training.message]));
  }
}

/* ------------------------------ realtime card ------------------------------ */

function renderRealtimeCount(system) {
  const box = document.getElementById("dash-rt-count");
  if (!box || !system) return;
  clear(box);
  const n = system.realtime_sessions || 0;
  box.append(el("div", { class: "row" }, [
    el("span", { class: `badge ${n ? "ok" : "info"} dot` }, [`${fmtNum(n, 0)} جلسة نشطة`]),
  ]));
}

function renderRealtimeStats(box, stats) {
  clear(box);
  const agg = stats?.aggregate || {};
  if (!agg || agg.count === undefined || !agg.count) {
    box.append(el("p", { class: "muted small", style: "margin:0" }, ["لا توجد قياسات حتى الآن."]));
    return;
  }
  const grid = el("div", { class: "latency-grid" });
  grid.append(
    tile("عدد الكتل", fmtNum(agg.count, 0)),
    tile("أدنى زمن", fmtMs(agg.min_ms)),
    tile("متوسط زمن الاستدلال", fmtMs(agg.avg_ms)),
    tile("p95", fmtMs(agg.p95_ms)),
    tile("أقصى زمن", fmtMs(agg.max_ms)),
    tile("الجلسات", fmtNum(agg.sessions ?? 0, 0)),
  );
  box.append(grid);
}

function tile(label, value, id = "") {
  return el("div", { class: "stat-tile", ...(id ? { id } : {}) }, [
    el("div", { class: "t-label" }, [label]),
    el("div", { class: "t-value" }, [value]),
  ]);
}

/* ------------------------------ tunnel card ------------------------------ */

function renderTunnel(tunnel) {
  const box = document.getElementById("dash-tunnel");
  if (!box) return;
  clear(box);
  if (!tunnel) { box.append(el("p", { class: "muted" }, ["حالة النفق غير معروفة."])); return; }
  box.append(el("div", { class: "row" }, [
    tunnel.running
      ? el("span", { class: "badge ok dot" }, ["يعمل"])
      : el("span", { class: "badge idle" }, ["متوقف"]),
    tunnel.pid ? el("span", { class: "small latin dim" }, [`pid ${tunnel.pid}`]) : null,
  ]));
  if (tunnel.url) {
    box.append(el("div", { class: "url-box mt" }, [el("span", { class: "url" }, [tunnel.url])]));
  } else if (tunnel.running) {
    box.append(el("p", { class: "small muted mt" }, ["النفق يعمل لكن الرابط غير متوفر بعد."]));
  }
}

/* ------------------------------ HuggingFace default model card ------------------------------ */

async function loadHfModel() {
  let hf = null;
  try { hf = await get("/models/hf/status"); }
  catch { hf = null; } // integration not configured on this server
  renderHfModel(hf);
  scheduleHfPolling(hf);
}

function scheduleHfPolling(hf) {
  if (hfTimer) { clearInterval(hfTimer); hfTimer = null; }
  if (!hf || hf.download.state !== "downloading") return;
  hfTimer = setInterval(async () => {
    const box = document.getElementById("dash-hf-box");
    if (!box) { clearInterval(hfTimer); hfTimer = null; return; }
    try {
      const fresh = await get("/models/hf/status");
      renderHfModel(fresh);
      if (fresh.download.state !== "downloading") {
        clearInterval(hfTimer); hfTimer = null;
        if (fresh.download.state === "ready" || fresh.model.present) {
          toast("نموذج الصوت العراقي جاهز — أصبح النموذج الافتراضي للمنصة.", "success");
        } else if (fresh.download.state === "error") {
          toast(`فشل تنزيل النموذج: ${fresh.download.error || "خطأ غير معروف"}`, "error", 10000);
        }
      }
    } catch { /* transient poll failure — keep trying */ }
  }, 2500);
}

function renderHfModel(hf) {
  const card = document.getElementById("dash-hf");
  const box = document.getElementById("dash-hf-box");
  if (!card || !box) return;

  /* NOTE: clear ONLY the inner box — never the whole card (keeps header + #dash-hf-box attached) */
  clear(box);

  const repoNode = document.getElementById("dash-hf-repo");
  if (repoNode) repoNode.textContent = hf ? hf.repo_id : "غير مهيأ";

  if (!hf) {
    box.append(el("p", { class: "muted small" }, ["تكامل HuggingFace غير مفعل على هذا الخادم."]));
    return;
  }

  const dl = hf.download;
  if (dl.state === "downloading") {
    box.append(el("div", { class: "row" }, [el("span", { class: "badge loading dot" }, ["جارٍ التنزيل من HuggingFace…"])]));
    for (const meta of Object.values(dl.files || {})) {
      const total = meta.total_bytes || 0;
      const done = meta.received_bytes || 0;
      const pct = total ? Math.min(100, (done / total) * 100) : 0;
      box.append(el("div", { class: "mt" }, [
        el("div", { class: "progress-label" }, [
          meta.label,
          el("span", { class: "latin" }, [`${fmtNum(done / (1024 * 1024), 1)} / ${fmtNum(total / (1024 * 1024), 1)} MB (${fmtPct(pct / 100)})`]),
        ]),
        el("div", { class: "progress" }, [el("div", { class: "bar", style: `width:${pct.toFixed(1)}%` })]),
      ]));
    }
    return;
  }

  if (hf.model.present) {
    box.append(el("div", { class: "row" }, [
      el("span", { class: "badge ok dot" }, ["منزّل وجاهز"]),
      hf.index.present ? el("span", { class: "badge ok" }, ["الفهرس مرفق"]) : null,
      hf.is_engine_default
        ? el("span", { class: "badge info dot" }, ["النموذج الافتراضي في المحرك"])
        : el("span", { class: "badge warn" }, ["غير محمّل في المحرك"]),
    ]));
    box.append(el("dl", { class: "kv kv-grid mt" }, [
      el("dt", {}, ["الاسم المحلي"]), el("dd", { class: "latin" }, [hf.local_name]),
      el("dt", {}, ["حجم النموذج"]), el("dd", { class: "latin" }, [fmtMB(hf.model.size_mb)]),
      el("dt", {}, ["حجم الفهرس"]), el("dd", { class: "latin" }, [fmtMB(hf.index.size_mb)]),
      el("dt", {}, ["الإعداد الموصى به"]),
      el("dd", { class: "latin" }, [`index ${fmtNum(hf.recommended.index_rate, 2)} · ${hf.recommended.f0_method}`]),
    ]));
    const actions = el("div", { class: "row mt" }, []);
    if (!hf.is_engine_default) {
      const btnLoad = el("button", { class: "btn sm primary", type: "button" }, [icon("cpu", 14), "تحميله في المحرك كافتراضي"]);
      btnLoad.addEventListener("click", async () => {
        setBusy(btnLoad, true, "جارٍ التحميل…");
        try { await post("/models/hf/load"); toast("تم تحميل النموذج في المحرك.", "success"); await loadHfModel(); }
        catch (err) { toast(err.message, "error"); }
        finally { setBusy(btnLoad, false); }
      });
      actions.append(btnLoad);
    }
    actions.append(el("a", { class: "btn sm", href: "#realtime" }, ["فتح البث اللحظي"]));
    box.append(actions);
    return;
  }

  /* model missing */
  if (!hf.token_configured) {
    box.append(el("div", { class: "notice warn" }, [
      el("span", { class: "n-icon" }, [icon("alert", 16)]),
      el("p", { style: "margin:0" }, [
        "النموذج الافتراضي مستودع خاص — أضف ",
        el("span", { class: "latin" }, ["RVC_HF_TOKEN"]), " في ملف ", el("span", { class: "latin" }, [".env"]),
        " (انسخ من ", el("span", { class: "latin" }, [".env.example"]), ") ثم أعد تشغيل الخادم.",
      ]),
    ]));
    return;
  }
  if (dl.state === "error") {
    box.append(el("div", { class: "notice danger" }, [
      el("span", { class: "n-icon" }, [icon("alert", 16)]),
      el("p", { style: "margin:0" }, [`فشل التنزيل: ${dl.error || "خطأ غير معروف"}`]),
    ]));
  }
  const btn = el("button", { class: "btn primary", type: "button" }, [icon("download", 15), "تنزيل النموذج الافتراضي الآن"]);
  btn.addEventListener("click", async () => {
    setBusy(btn, true, "جارٍ بدء التنزيل…");
    try {
      const res = await post("/models/hf/download");
      if (res && res.started) { toast("بدأ التنزيل في الخلفية — تابع التقدم هنا.", "success"); await loadHfModel(); }
      else { toast(res?.message || "التنزيل قيد التنفيذ بالفعل.", "warn"); scheduleHfPolling(await get("/models/hf/status").catch(() => null)); }
    } catch (err) { toast(err.message, "error"); }
    finally { setBusy(btn, false); }
  });
  box.append(el("div", { class: "row mt" }, [btn]));
  box.append(el("p", { class: "small dim mt", style: "margin-bottom:0" }, [
    "بعد اكتمال التنزيل يُحمّل النموذج تلقائيًا في المحرك ويصبح الافتراضي في كل صفحات المنصة.",
  ]));
}

/* ------------------------------ assets ------------------------------ */

async function loadAssets() {
  const body = document.getElementById("dash-assets-body");
  if (!body) return;
  try { renderAssets(await get("/assets")); }
  catch (err) {
    clear(body);
    body.append(el("div", { class: "notice danger" }, [el("p", {}, [err.message])]));
  }
}

function renderAssets(assets) {
  const body = document.getElementById("dash-assets-body");
  if (!body) return;
  clear(body);

  const summary = assets?._summary || {};
  const entries = Object.entries(assets || {}).filter(([k]) => k !== "_summary");

  body.append(el("div", { class: "row" }, [
    el("span", { class: `badge ${summary.hubert_ready ? "ok" : "bad"}` }, [`HuBERT: ${summary.hubert_ready ? "جاهز" : "مفقود"}`]),
    el("span", { class: `badge ${summary.rmvpe_ready ? "ok" : "bad"}` }, [`RMVPE: ${summary.rmvpe_ready ? "جاهز" : "مفقود"}`]),
    el("span", { class: `badge ${summary.pretrained_ready ? "ok" : "warn"}` }, [`Pretrained: ${summary.pretrained_ready ? "جاهز" : "مفقود"}`]),
  ]));

  const table = el("div", { class: "table-wrap mt" });
  const tbody = el("tbody");
  for (const [name, info] of entries) {
    tbody.append(el("tr", {}, [
      el("td", { class: "latin small" }, [name]),
      el("td", {}, [info.present ? el("span", { class: "badge ok" }, ["موجود"]) : el("span", { class: "badge bad" }, ["مفقود"])]),
      el("td", { class: "num" }, [fmtMB(info.size_mb)]),
    ]));
  }
  table.append(el("table", { class: "tbl" }, [
    el("thead", {}, [el("tr", {}, [el("th", {}, ["الملف"]), el("th", {}, ["الحالة"]), el("th", {}, ["الحجم"])])]),
    tbody,
  ]));
  body.append(table);

  const allReady = summary.hubert_ready && summary.rmvpe_ready && summary.pretrained_ready;
  const actions = el("div", { class: "row mt" }, []);
  const btnDownload = el("button", { class: "btn primary", type: "button" }, [icon("download", 15), "تنزيل الأصول الناقصة"]);
  btnDownload.addEventListener("click", () => downloadAssets(btnDownload));
  actions.append(btnDownload);
  if (allReady) actions.append(el("span", { class: "badge ok" }, ["كل الأصول جاهزة"]));
  body.append(actions);
  body.append(el("p", { class: "small muted mt", style: "margin-bottom:0" }, [
    "التنزيل يجري في الخلفية من مستودع RVC الرسمي (HuggingFace) — راقب الحالة بالتحديث الدوري أو زر التحديث.",
  ]));
}

async function downloadAssets(button) {
  setBusy(button, true, "جارٍ بدء التنزيل…");
  try {
    const res = await post("/assets/download");
    if (res && res.started) toast("بدأ تنزيل الأصول في الخلفية — سيُحدَّث المؤشر تلقائيًا.", "success");
    else toast(res?.message || "التنزيل قيد التنفيذ بالفعل.", "warn");
    startAssetsPolling();
  } catch (err) { toast(err.message, "error"); }
  finally { setBusy(button, false); }
}

function startAssetsPolling() {
  if (assetsPoller) clearInterval(assetsPoller);
  assetsPoller = setInterval(async () => {
    const body = document.getElementById("dash-assets-body");
    if (!body) { clearInterval(assetsPoller); assetsPoller = null; return; }
    try {
      const assets = await get("/assets");
      renderAssets(assets);
      const s = assets?._summary || {};
      if (s.hubert_ready && s.rmvpe_ready && s.pretrained_ready) {
        clearInterval(assetsPoller); assetsPoller = null;
        toast("اكتمل تنزيل جميع الأصول.", "success");
      }
    } catch { /* transient poll failure — keep trying */ }
  }, 3000);
}
