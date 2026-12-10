/* ============================================================
   shell.js — الهيكل المشترك لكل الصفحات (MPA) — نمط Atelier
   ------------------------------------------------------------
   - TopNavBar sticky (قائمة جوال + بحث + هوية) + عمود تنقل
     جانبي مرآوي RTL/LTR + درج منزلق للجوال
   - CTA تسجيل مباشر (مرجان — عنصر التوقيع) في العمود
   - شريط حالة النظام تحت العلوي (محرك/بث/توكن/إصدار)
   - لوحة أوامر Ctrl+K + اختصارات عامة (؟ / Alt+أسهم)
   - تبديل الثيم (فاتح افتراضي) واللغة
   initShell() تُستدعى أول شيء في كل صفحة وتعيد جذر الصفحة.
   ============================================================ */

import { S, lang, setLang } from "./i18n.js";
import { el, qs, icon, fmtRelative } from "./dom.js";
import { bus, get, post, getToken, clearToken, openEvents, ENGINE_LABELS } from "./api.js";
import { toast } from "./ui.js";
import { getTheme, toggleTheme } from "./theme.js";

/* ------------------------------ سجل الصفحات ------------------------------ */

export const GROUPS = [
  { ar: "الرئيسية", en: "Overview" },
  { ar: "الاستوديو", en: "Studio" },
  { ar: "الذكاء", en: "Intelligence" },
  { ar: "النظام", en: "System" },
];

export const PAGES = [
  { id: "dashboard", ar: "لوحة التحكم", en: "Dashboard", ico: "gauge", group: 0 },
  { id: "analytics", ar: "مركز التحليلات", en: "Analytics", ico: "chart", group: 0 },
  { id: "monitor", ar: "مراقب النظام", en: "System Monitor", ico: "monitor", group: 0 },
  { id: "models", ar: "النماذج", en: "Models", ico: "layers", group: 1 },
  { id: "modelhub", ar: "متجر وتنزيل النماذج", en: "Model Hub", ico: "download", group: 1 },
  { id: "evaluate", ar: "تقييم النماذج", en: "Model Evaluation", ico: "target", group: 1 },
  { id: "convert", ar: "تحويل الملفات", en: "Convert Files", ico: "wave", group: 1 },
  { id: "batch", ar: "التحويل الدفعي", en: "Batch Convert", ico: "list", group: 1 },
  { id: "history", ar: "سجل التحويلات", en: "History", ico: "history", group: 1 },
  { id: "realtime", ar: "البث اللحظي", en: "Realtime", ico: "bolt", group: 1 },
  { id: "forgestream", ar: "بث Forge اللحظي", en: "Forge Stream", ico: "flame", group: 1 },
  { id: "vcforge", ar: "وحدة VCClient Forge", en: "VCClient Forge Unit", ico: "puzzle", group: 3 },
  { id: "optimizer", ar: "التحسين الذكي", en: "AI Optimizer", ico: "brain", group: 2 },
  { id: "sessions", ar: "الجلسات والذاكرة", en: "Sessions & Memory", ico: "db", group: 2 },
  { id: "training", ar: "التدريب", en: "Training", ico: "grad", group: 3 },
  { id: "hf", ar: "وحدة HuggingFace", en: "HuggingFace Unit", ico: "cloud", group: 3 },
  { id: "settings", ar: "الإعدادات", en: "Settings", ico: "settings", group: 3 },
  { id: "guide", ar: "الدليل", en: "Guide", ico: "book", group: 3 },
];

const pageOf = (id) => PAGES.find((p) => p.id === id) || PAGES[0];

const BRAND_AR = "VoiceCall Audio Atelier";
const BRAND_EN = "VoiceCall Audio Atelier";

/* ------------------------------ الشعار ------------------------------ */

function brandMarkSvg(size = 22) {
  const span = el("span", { class: "brand-mark" });
  span.innerHTML =
    `<svg width="${size}" height="${size}" viewBox="0 0 40 40" fill="none" aria-hidden="true">` +
    `<path d="M6 20 L11 20 L14 12 L18 28 L22 12 L26 28 L29 20 L34 20"` +
    ` stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
  return span;
}

/* ------------------------------ البناء ------------------------------ */

export function initShell() {
  const pageId = document.body.dataset.page || "dashboard";
  const page = pageOf(pageId);

  document.title = `${S(page.ar, page.en)} · ${BRAND_AR}`;

  buildSidebar(pageId);
  buildTopbar(page);
  buildStateStrip();
  buildFooter();
  buildBottomNav(pageId);

  startStatusLoop();
  bindShortcuts(pageId);

  return qs("#page");
}

/* ------------------------------ شريط التنقل السفلي (الجوال — نمط التصميم) ------------------------------
   أربع تبويبات كبرى كالتصميم الجوالي: الرئيسية / الاستوديو / الذكاء / النظام —
   التبويب النشط كبسولة primary-container (معبأة في الداكن). يظهر ≤1024px فقط
   (display عبر CSS) ويُخفى فوق ذلك؛ العمود الجانبي يظل التنقل الكامل عبر الدرج.
-------------------------------------------------------------------------------------------- */

function buildBottomNav(pageId) {
  if (qs("#bottom-nav")) return;

  const TABS = [
    { id: "overview", ar: "الرئيسية", en: "Overview", ico: "gauge", match: ["dashboard", "analytics", "monitor"] },
    { id: "studio", ar: "الاستوديو", en: "Studio", ico: "mic", match: ["models", "modelhub", "evaluate", "convert", "batch", "history", "realtime", "forgestream"] },
    { id: "intelligence", ar: "الذكاء", en: "Intelligence", ico: "brain", match: ["optimizer", "sessions"] },
    { id: "system", ar: "النظام", en: "System", ico: "settings", match: ["vcforge", "training", "hf", "settings", "guide"] },
  ];

  const nav = el("nav", { class: "bottom-nav", id: "bottom-nav", "aria-label": S("التنقل الرئيسي", "Primary Navigation") });
  for (const tab of TABS) {
    const on = tab.match.includes(pageId);
    const a = el("a", {
      class: `bn-item${on ? " on" : ""}`,
      href: `/${tab.match[0]}`,
      "aria-current": on ? "page" : null,
    }, [
      el("span", { class: "bn-ico" }, [icon(tab.ico, 22)]),
      el("span", { class: "bn-label" }, [S(tab.ar, tab.en)]),
    ]);
    nav.append(a);
  }
  document.body.append(nav);
}

/* ------------------------------ العمود الجانبي المرآوي ------------------------------ */

function buildSidebar(pageId) {
  const sidebar = qs("#sidebar");
  if (!sidebar) return;

  /* رأس العمود — الشعار */
  sidebar.append(
    el("div", { class: "sidebar-head" }, [
      el("a", { class: "brand", href: "/dashboard" }, [
        brandMarkSvg(),
        el("div", { class: "brand-text" }, [
          el("span", { class: "brand-title" }, [BRAND_AR]),
          el("span", { class: "brand-sub" }, [S("لوحة تحكم الصوت", "Audio Control Panel")]),
        ]),
      ]),
    ]),
  );

  /* CTA التسجيل المباشر — مرجان (عنصر التوقيع) */
  const cta = el("button", { class: "nav-cta", type: "button" }, [
    el("span", { class: "pulse-dot" }),
    el("span", {}, [S("تسجيل مباشر", "Record")]),
  ]);
  cta.addEventListener("click", () => { location.href = "/realtime"; });
  sidebar.append(cta);

  /* مجموعات التنقل */
  const nav = el("div", { class: "sidebar-nav" });
  GROUPS.forEach((group, gi) => {
    const items = PAGES.filter((p) => p.group === gi);
    if (!items.length) return;
    const box = el("div", { class: "nav-group" }, [
      el("div", { class: "nav-group-label" }, [S(group.ar, group.en)]),
    ]);
    for (const item of items) {
      box.append(el("a", {
        class: `nav-link${item.id === pageId ? " active" : ""}`,
        href: `/${item.id}`,
        "aria-current": item.id === pageId ? "page" : null,
        title: S(item.ar, item.en),
      }, [
        el("span", { class: "nav-ico" }, [icon(item.ico, 20)]),
        el("span", { class: "nav-label" }, [S(item.ar, item.en)]),
      ]));
    }
    nav.append(box);
  });
  sidebar.append(nav);

  /* ذيل العمود — المساعدة + الإصدار */
  sidebar.append(
    el("div", { class: "sidebar-foot" }, [
      el("a", { class: "nav-link", href: "/guide" }, [
        el("span", { class: "nav-ico" }, [icon("book", 20)]),
        el("span", { class: "nav-label" }, [S("المساعدة", "Help")]),
      ]),
      el("div", { class: "row", style: "gap:6px;padding:8px 12px;opacity:.75" }, [
        el("span", { id: "sb-version", class: "latin small" }, ["—"]),
      ]),
    ]),
  );
}

/* ------------------------------ الشريط العلوي (TopNavBar) ------------------------------ */

function buildTopbar(page) {
  const topbar = qs("#topbar");
  if (!topbar) return;

  /* بدء السطر: قائمة الجوال + بحث + هوية */
  const lead = el("div", { class: "row", style: "gap:12px;min-width:0" });

  const burger = el("button", {
    class: "menu-btn", id: "sidebar-toggle", type: "button",
    "aria-label": S("التنقل", "Navigation"), "aria-expanded": "false",
  });
  burger.append(icon("menu", 22));
  burger.addEventListener("click", () => {
    const sb = qs("#sidebar");
    const bd = qs("#sidebar-backdrop");
    const open = sb?.classList.toggle("open");
    bd?.classList.toggle("show", open);
    burger.setAttribute("aria-expanded", String(Boolean(open)));
  });
  lead.append(burger);

  /* بحث في الصفحات */
  const search = el("div", { class: "topbar-search", role: "search" }, [
    (() => { const s = el("span"); s.innerHTML = `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><circle cx="11" cy="11" r="7.5"/><path d="m21 21-4.5-4.5"/></svg>`; s.style.display = "inline-flex"; return s; })(),
    el("input", { type: "search", placeholder: S("ابحث في الصفحات…", "Search pages…"), "aria-label": S("بحث", "Search"), id: "topbar-search-input" }),
  ]);
  search.querySelector("input").addEventListener("keydown", (ev) => {
    if (ev.key !== "Enter") return;
    const q = ev.target.value.trim().toLowerCase();
    if (!q) return;
    const hit = PAGES.find((p) => (p.ar + " " + p.en + " " + p.id).toLowerCase().includes(q));
    if (hit) location.href = `/${hit.id}`;
    else toast(S("لا توجد صفحة مطابقة", "No matching page"), "warn");
  });
  lead.append(search);

  /* هوية المنتج (تظهر في الشاشات المتوسطة+) */
  lead.append(el("span", { class: "topbar-title", style: "display:none" }, [BRAND_EN]));

  topbar.append(lead);

  /* نهاية السطر: إجراءات */
  const actions = el("div", { class: "topbar-actions" });

  /* لوحة الأوامر Ctrl+K */
  const palBtn = el("button", {
    class: "btn outline sm", type: "button", title: "Ctrl+K",
    style: "min-height:40px",
  }, [
    (() => { const i = el("span"); i.innerHTML = `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><circle cx="11" cy="11" r="7.5"/><path d="m21 21-4.5-4.5"/></svg>`; i.style.display = "inline-flex"; return i; })(),
    el("span", {}, [S("بحث سريع…", "Quick search…")]),
    el("kbd", {}, ["Ctrl K"]),
  ]);
  palBtn.addEventListener("click", openPalette);
  actions.append(palBtn);

  /* تبديل اللغة */
  const langBtn = el("button", {
    class: "btn outline sm", type: "button",
    title: lang() === "ar" ? "Switch to English" : "التبديل إلى العربية",
    style: "min-height:40px",
  }, [icon("globe", 16), lang() === "ar" ? "EN / عربي" : "ع / English"]);
  langBtn.addEventListener("click", () => setLang(lang() === "ar" ? "en" : "ar"));
  actions.append(langBtn);

  /* تبديل الثيم — فاتح افتراضي */
  const themeBtn = el("button", { class: "icon-btn", id: "theme-toggle", type: "button", title: S("تبديل الثيم", "Toggle theme") });
  themeBtn.append(icon(getTheme() === "dark" ? "moon" : "sun", 18));
  themeBtn.addEventListener("click", () => {
    const next = toggleTheme();
    themeBtn.replaceChildren(icon(next === "dark" ? "moon" : "sun", 18));
  });
  actions.append(themeBtn);

  topbar.append(actions);

  /* خلفية الدرج للجوال */
  if (!qs("#sidebar-backdrop")) {
    const bd = el("div", { class: "sidebar-backdrop", id: "sidebar-backdrop" });
    bd.addEventListener("click", () => {
      qs("#sidebar")?.classList.remove("open");
      bd.classList.remove("show");
    });
    document.body.append(bd);
  }
}

/* ------------------------------ شريط حالة النظام ------------------------------ */

function buildStateStrip() {
  const main = qs(".main") || document.body;
  const pageEl = qs("#page");
  if (!pageEl) return;

  const strip = el("div", { class: "state-strip", role: "status", "aria-live": "polite" }, [
    el("div", { class: "state-strip-chips" }, [
      el("span", { class: "state-chip ok", id: "chip-conn" }, [
        el("span", { class: "dot" }), el("span", { class: "sc-label" }, [S("متصل", "Online")]),
      ]),
      el("span", { class: "state-sep" }, ["|"]),
      el("span", { class: "state-chip info", id: "chip-engine" }, [
        el("span", { class: "dot" }), el("span", { class: "sc-label" }, [S("المحرك: —", "Engine: —")]),
      ]),
      el("span", { class: "state-sep", style: "display:none", "data-min": "sm" }, ["|"]),
      el("span", { class: "state-chip", id: "chip-sse", style: "display:none", "data-min": "sm" }, [
        el("span", { class: "dot" }), el("span", { class: "sc-label" }, [S("بث حي", "Live")]),
      ]),
      el("span", { class: "state-sep", style: "display:none", "data-min": "sm" }, ["|"]),
      el("span", { class: "state-chip", id: "chip-version", style: "display:none", "data-min": "sm" }, [
        el("span", { class: "dot" }), el("span", { class: "sc-label" }, ["v—"]),
      ]),
    ]),
    el("span", { class: "small latin", id: "strip-updated", style: "white-space:nowrap" }, ["—"]),
  ]);

  pageEl.before(strip);
  const sm = window.matchMedia("(min-width: 640px)");
  const sync = () => {
    for (const n of strip.querySelectorAll("[data-min]")) n.style.display = sm.matches ? "" : "none";
  };
  sm.addEventListener?.("change", sync);
  sync();
}

/* ------------------------------ التذييل ------------------------------ */

function buildFooter() {
  const footer = qs("#footer");
  if (!footer) return;
  footer.append(
    el("span", {}, [S(
      "VoiceCall Audio Atelier — واجهة تحكم محلية متعددة الصفحات لمنصة تحويل الصوت.",
      "VoiceCall Audio Atelier — local multi-page control panel for the voice platform.",
    )]),
    el("span", { class: "latin", id: "footer-version" }, ["—"]),
  );
}

/* ------------------------------ حلقة الحالة ------------------------------ */

let statusTimer = null;

function startStatusLoop() {
  const setChip = (id, cls, label) => {
    const chip = qs(`#${id}`);
    if (!chip) return;
    chip.className = `state-chip ${cls}`;
    const l = chip.querySelector(".sc-label");
    if (l) l.textContent = label;
  };

  const renderConn = (ok) =>
    setChip("chip-conn", ok ? "ok" : "bad", ok ? S("متصل بالخادم", "Server online") : S("غير متصل", "Offline"));

  const renderEngine = (system) => {
    if (!system?.engine) { setChip("chip-engine", "", S("المحرك: —", "Engine: —")); return; }
    const st = system.engine;
    const cls = ["ready", "ok", "completed", "running"].includes(st) ? "ok"
      : ["failed", "error", "bad"].includes(st) ? "bad"
      : ["warn", "paused", "loading", "busy"].includes(st) ? "warn" : "info";
    const chip = qs("#chip-engine");
    if (chip) chip.title = system.engine_message || "";
    setChip("chip-engine", cls, `${S("المحرك", "Engine")}: ${ENGINE_LABELS[st] || st}`);
  };

  const renderVersion = (system) => {
    const v = system?.app_version ? `v${system.app_version}` : "—";
    const f = qs("#footer-version"); if (f) f.textContent = v;
    const s = qs("#sb-version"); if (s) s.textContent = v;
    const stripV = qs("#chip-version .sc-label, #chip-version");
    if (stripV) stripV.textContent = v;
  };

  let sseUp = false;
  let hasConnected = false;
  let failCount = 0;
  let retryTimer = null;
  let inRefresh = false;

  const applySystem = (system) => {
    if (!system) return;
    hasConnected = true;
    failCount = 0;
    clearTimeout(retryTimer);
    retryTimer = null;
    renderConn(true);
    renderEngine(system);
    renderVersion(system);
    const upd = qs("#strip-updated");
    if (upd && system.timestamp) upd.textContent = fmtRelative(system.timestamp, S);
  };

  const refresh = async () => {
    try {
      const system = await get("/system");
      applySystem(system);
      inRefresh = true;
      try { bus.emit("system", system); } finally { inRefresh = false; }
    } catch {
      if (sseUp) return;
      failCount += 1;
      if (hasConnected && failCount === 1) {
        clearTimeout(retryTimer);
        retryTimer = setTimeout(() => {
          retryTimer = null;
          if (!sseUp && document.visibilityState === "visible") refresh();
        }, 1000);
        return;
      }
      renderConn(false);
      renderEngine(null);
      inRefresh = true;
      try { bus.emit("system", null); } finally { inRefresh = false; }
    }
  };

  const offSystem = bus.on("system", (system) => {
    if (!inRefresh && system) applySystem(system);
  });

  const offSse = bus.on("sse", (state) => {
    sseUp = Boolean(state?.connected);
    setChip("chip-sse", sseUp ? "ok" : "warn", sseUp ? S("بث حي", "Live") : S("استقصاء", "Polling"));
    if (sseUp) {
      failCount = 0;
      clearTimeout(retryTimer);
      retryTimer = null;
      renderConn(true);
    } else if (document.visibilityState === "visible") {
      refresh();
    }
  });

  const sseHandle = openEvents();
  const offToken = bus.on("token", () => {
    sseHandle?.restart?.();
    refresh();
  });

  refresh();

  clearInterval(statusTimer);
  statusTimer = setInterval(() => {
    if (document.visibilityState !== "visible" || sseUp) return;
    refresh();
  }, 4000);

  const onVis = () => {
    if (document.visibilityState === "visible") refresh();
  };
  document.addEventListener("visibilitychange", onVis);

  window.addEventListener("pagehide", () => {
    clearInterval(statusTimer);
    clearTimeout(retryTimer);
    document.removeEventListener("visibilitychange", onVis);
    offSse();
    offSystem();
    offToken();
  }, { once: true });
}

/* ------------------------------ لوحة الأوامر ------------------------------ */

let paletteOpen = false;

function openPalette() {
  if (paletteOpen) return;
  paletteOpen = true;

  const actions = [];

  for (const p of PAGES) {
    actions.push({
      label: S(p.ar, p.en),
      hint: S(GROUPS[p.group].ar, GROUPS[p.group].en),
      ico: p.ico,
      run: () => { location.href = `/${p.id}`; },
    });
  }

  actions.push(
    { label: S("إعادة تحميل الصفحة", "Reload page"), hint: S("تحديث", "Refresh"), ico: "refresh", run: () => location.reload() },
    {
      label: S("فحص صحة الخادم", "Check server health"), hint: S("تشخيص", "Diagnostics"), ico: "heart",
      run: async () => {
        try { await get("/health"); toast(S("الخادم يعمل بشكل سليم", "Server is healthy"), "ok"); }
        catch (err) { toast(err.message, "error"); }
      },
    },
    {
      label: S("تسجيل الخروج (إنهاء الجلسة ومسح الرمز)", "Log out (end session and clear token)"), hint: S("أمان", "Security"), ico: "key",
      run: async () => {
        try { await post("/auth/logout"); } catch { /* الجلسة قد تكون منتهية أصلًا */ }
        clearToken();
        toast(S("تم تسجيل الخروج", "Logged out"), "ok");
        location.replace("/login");
      },
    },
    {
      label: S("تبديل الثيم (فاتح/داكن)", "Toggle theme (light/dark)"), hint: S("مظهر", "Appearance"), ico: "sun",
      run: () => {
        const next = toggleTheme();
        toast(S(`الثيم الآن: ${next === "dark" ? "داكن" : "فاتح"}`, `Theme: ${next}`), "info");
        const btn = qs("#theme-toggle");
        if (btn) btn.replaceChildren(icon(next === "dark" ? "moon" : "sun", 18));
      },
    },
    {
      label: S("تبديل اللغة (عربي/English)", "Toggle language (Arabic/English)"), hint: S("لغة", "Language"), ico: "globe",
      run: () => setLang(lang() === "ar" ? "en" : "ar"),
    },
  );

  const input = el("input", {
    class: "palette-input", type: "text",
    placeholder: S("انتقل إلى صفحة أو نفّذ أمرًا…", "Jump to a page or run a command…"),
    autocomplete: "off",
  });

  const list = el("div", { class: "palette-list", role: "listbox" });
  let filtered = actions;
  let activeIdx = 0;

  const renderList = () => {
    list.replaceChildren();
    if (!filtered.length) {
      list.append(el("div", { class: "palette-empty" }, [S("لا توجد نتائج مطابقة", "No matching results")]));
      return;
    }
    filtered.forEach((action, i) => {
      const item = el("div", { class: `palette-item${i === activeIdx ? " sel" : ""}`, role: "option" }, [
        icon(action.ico, 18),
        el("span", {}, [action.label]),
        el("span", { class: "pi-hint" }, [action.hint]),
      ]);
      item.addEventListener("click", () => { close(); action.run(); });
      item.addEventListener("mousemove", () => { if (activeIdx !== i) { activeIdx = i; renderList(); } });
      list.append(item);
    });
    const active = list.children[activeIdx];
    if (active) active.scrollIntoView({ block: "nearest" });
  };

  const onInput = () => {
    const q = input.value.trim().toLowerCase();
    filtered = q
      ? actions.filter((a) => a.label.toLowerCase().includes(q) || a.hint.toLowerCase().includes(q)).slice(0, 12)
      : actions;
    activeIdx = 0;
    renderList();
  };
  input.addEventListener("input", onInput);

  const onKey = (ev) => {
    if (ev.key === "Escape") { ev.preventDefault(); close(); }
    else if (ev.key === "ArrowDown") { ev.preventDefault(); activeIdx = Math.min(filtered.length - 1, activeIdx + 1); renderList(); }
    else if (ev.key === "ArrowUp") { ev.preventDefault(); activeIdx = Math.max(0, activeIdx - 1); renderList(); }
    else if (ev.key === "Enter") { ev.preventDefault(); const a = filtered[activeIdx]; if (a) { close(); a.run(); } }
  };
  input.addEventListener("keydown", onKey);

  const backdrop = el("div", { class: "palette-backdrop" }, [
    el("div", { class: "palette", role: "dialog", "aria-modal": "true" }, [input, list]),
  ]);

  function close() {
    paletteOpen = false;
    document.removeEventListener("keydown", globalKey, true);
    backdrop.remove();
  }

  function globalKey(ev) { if (ev.key === "Escape") { ev.stopPropagation(); close(); } }
  document.addEventListener("keydown", globalKey, true);
  backdrop.addEventListener("mousedown", (ev) => { if (ev.target === backdrop) close(); });

  document.body.append(backdrop);
  input.focus();
  renderList();
}

/* ------------------------------ الاختصارات العامة ------------------------------ */

function bindShortcuts(pageId) {
  document.addEventListener("keydown", (ev) => {
    /* Ctrl+K لوحة الأوامر */
    if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "k") {
      ev.preventDefault();
      if (paletteOpen) return;
      openPalette();
      return;
    }

    const tag = (ev.target?.tagName || "").toLowerCase();
    const inField = ["input", "textarea", "select"].includes(tag) || ev.target?.isContentEditable;

    /* ؟ يفتح الدليل على الاختصارات */
    if (ev.key === "?" && !inField) {
      ev.preventDefault();
      location.href = "/guide#shortcuts";
      return;
    }

    /* Alt + أسهم للتنقل بين الصفحات */
    if (ev.altKey && (ev.key === "ArrowLeft" || ev.key === "ArrowRight")) {
      ev.preventDefault();
      const idx = PAGES.findIndex((p) => p.id === pageId);
      if (idx < 0) return;
      const rtl = lang() === "ar";
      const dir = ev.key === "ArrowLeft" ? 1 : -1; /* RTL: يسار = التالي */
      const effective = rtl ? dir : -dir;
      const next = PAGES[(idx + effective + PAGES.length) % PAGES.length];
      location.href = `/${next.id}`;
    }
  });
}
