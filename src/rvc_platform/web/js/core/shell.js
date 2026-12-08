/* ============================================================
   shell.js — الهيكل المشترك لكل الصفحات (MPA)
   ------------------------------------------------------------
   - بناء الشريط الجانبي والشريط العلوي والتذييل في كل صفحة
   - شرائط الحالة الحية (اتصال/محرك/بث/رمز) عبر SSE + استقصاء
   - لوحة الأوامر Ctrl+K + اختصارات عامة (؟ / Alt+أسهم)
   - تبديل الثيم واللغة
   initShell() تُستدعى أول شيء في كل صفحة وتعيد جذر الصفحة.
   ============================================================ */

import { S, lang, setLang } from "./i18n.js";
import { el, qs, icon, fmtRelative } from "./dom.js";
import { bus, get, getToken, clearToken, openEvents, ENGINE_LABELS } from "./api.js";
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
  const isAr = lang() === "ar";

  /* عنوان الصفحة */
  document.title = `${S(page.ar, page.en)} · ${S("استوديو الصوت العراقي", "Iraqi Voice Studio")}`;

  buildSidebar(pageId, isAr);
  buildTopbar(page, isAr);
  buildFooter();

  startStatusLoop();
  bindShortcuts(pageId);

  return qs("#page");
}

/* ------------------------------ الشريط الجانبي ------------------------------ */

function buildSidebar(pageId, isAr) {
  const sidebar = qs("#sidebar");
  if (!sidebar) return;

  sidebar.append(
    el("div", { class: "sidebar-head" }, [
      el("a", { class: "brand", href: "/dashboard" }, [
        brandMarkSvg(),
        el("div", { class: "brand-text" }, [
          el("span", { class: "brand-title" }, [S("استوديو الصوت العراقي", "Iraqi Voice Studio")]),
          el("span", { class: "brand-sub latin" }, ["RVC v2 · " + S("لوحة التحكم", "Control Panel")]),
        ]),
      ]),
    ]),
  );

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
      }, [
        el("span", { class: "nav-ico" }, [icon(item.ico, 19)]),
        el("span", { class: "nav-label" }, [S(item.ar, item.en)]),
      ]));
    }
    nav.append(box);
  });
  sidebar.append(nav);

  sidebar.append(
    el("div", { class: "sidebar-foot" }, [
      el("span", { id: "sb-version", class: "latin" }, ["—"]),
      el("span", { class: "row tight", style: "gap:5px" }, [
        el("span", { id: "sb-live-dot", class: "chip-dot", style: "width:7px;height:7px;border-radius:50%;background:var(--idle);display:inline-block" }),
        el("span", { id: "sb-live-label" }, [S("البث الحي", "Live")]),
      ]),
    ]),
  );
}

/* ------------------------------ الشريط العلوي ------------------------------ */

function buildTopbar(page, isAr) {
  const topbar = qs("#topbar");
  if (!topbar) return;

  /* زر القائمة للجوال */
  const burger = el("button", { class: "icon-btn", id: "sidebar-toggle", type: "button", "aria-label": S("القائمة", "Menu") });
  burger.append(icon("menu", 19));
  burger.addEventListener("click", () => {
    const sb = qs("#sidebar");
    const bd = qs("#sidebar-backdrop");
    sb?.classList.toggle("open");
    bd?.classList.toggle("show");
  });

  topbar.append(
    burger,
    el("div", { class: "topbar-title" }, [
      el("h1", {}, [S(page.ar, page.en)]),
      el("span", { class: "crumb" }, [S(GROUPS[page.group].ar, GROUPS[page.group].en)]),
    ]),
  );

  const actions = el("div", { class: "topbar-actions" });

  /* شرائط الحالة */
  actions.append(el("div", { class: "chips" }, [
    el("span", { class: "chip", id: "chip-conn", "data-state": "unknown", title: S("حالة الاتصال بالخادم", "Server connection") },
      [el("span", { class: "chip-dot" }), el("span", { class: "chip-label" }, [S("الاتصال", "Conn")])]),
    el("span", { class: "chip", id: "chip-engine", "data-state": "unknown", title: S("حالة محرك التحويل", "Engine status") },
      [el("span", { class: "chip-dot" }), el("span", { class: "chip-label" }, [S("المحرك", "Engine")])]),
    el("span", { class: "chip", id: "chip-sse", "data-state": "unknown", title: S("حالة البث الحي للتحديثات", "Live updates stream") },
      [el("span", { class: "chip-dot" }), el("span", { class: "chip-label" }, [S("البث", "Live")])]),
    el("a", { class: "chip", id: "chip-token", href: "/settings", "data-state": "unknown", title: S("إدارة رمز المصادقة", "Auth token") },
      [el("span", { class: "chip-dot" }), el("span", { class: "chip-label" }, [S("الرمز", "Token")])]),
  ]));

  /* لوحة الأوامر */
  const palBtn = el("button", { class: "palette-btn", type: "button", title: "Ctrl+K" }, [
    (() => { const i = el("span"); i.innerHTML = `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="11" cy="11" r="7.5"/><path d="m21 21-4.5-4.5"/></svg>`; return i; })(),
    el("span", { class: "palette-label" }, [S("بحث سريع…", "Quick search…")]),
    el("kbd", {}, ["Ctrl K"]),
  ]);
  palBtn.addEventListener("click", openPalette);
  actions.append(palBtn);

  /* تبديل اللغة */
  const langBtn = el("button", {
    class: "icon-btn lang-btn", type: "button",
    title: isAr ? "Switch to English" : "التبديل إلى العربية",
  }, [isAr ? "EN" : "ع"]);
  langBtn.addEventListener("click", () => setLang(isAr ? "en" : "ar"));
  actions.append(langBtn);

  /* تبديل الثيم */
  const themeBtn = el("button", { class: "icon-btn", id: "theme-toggle", type: "button", title: S("تبديل الثيم", "Toggle theme") });
  themeBtn.append(icon(getTheme() === "dark" ? "moon" : "sun", 17));
  themeBtn.addEventListener("click", () => {
    const next = toggleTheme();
    const btn = qs("#theme-toggle");
    if (btn) { btn.innerHTML = ""; btn.append(icon(next === "dark" ? "moon" : "sun", 17)); }
  });
  actions.append(themeBtn);

  topbar.append(actions);

  /* خلفية الشريط الجانبي للجوال */
  if (!qs("#sidebar-backdrop")) {
    const bd = el("div", { class: "sidebar-backdrop", id: "sidebar-backdrop" });
    bd.addEventListener("click", () => {
      qs("#sidebar")?.classList.remove("open");
      bd.classList.remove("show");
    });
    document.body.append(bd);
  }
}

/* ------------------------------ التذييل ------------------------------ */

function buildFooter() {
  const footer = qs("#footer");
  if (!footer) return;
  footer.append(
    el("span", {}, [S(
      "استوديو الصوت العراقي — واجهة تحكم محلية متعددة الصفحات لمنصة RVC v2.",
      "Iraqi Voice Studio — local multi-page control panel for the RVC v2 platform.",
    )]),
    el("span", { class: "latin", id: "footer-version" }, ["—"]),
  );
}

/* ------------------------------ حلقة الحالة ------------------------------ */

let statusTimer = null;

function startStatusLoop() {
  const renderConn = (ok) => {
    const chip = qs("#chip-conn");
    if (!chip) return;
    chip.dataset.state = ok ? "ok" : "error";
    chip.querySelector(".chip-label").textContent = ok ? S("متصل", "Online") : S("غير متصل", "Offline");
  };

  const renderEngine = (system) => {
    const chip = qs("#chip-engine");
    if (!chip) return;
    if (!system) { chip.dataset.state = "error"; chip.querySelector(".chip-label").textContent = S("المحرك: —", "Engine: —"); return; }
    chip.dataset.state = system.engine || "unknown";
    chip.title = system.engine_message || "";
    chip.querySelector(".chip-label").textContent =
      `${S("المحرك", "Engine")}: ${ENGINE_LABELS[system.engine] || system.engine || "—"}`;
  };

  const renderToken = () => {
    const chip = qs("#chip-token");
    if (!chip) return;
    const has = Boolean(getToken());
    chip.dataset.state = has ? "ok" : "warn";
    chip.querySelector(".chip-label").textContent = has ? S("الرمز: محفوظ", "Token: set") : S("الرمز: غير محدد", "Token: none");
  };

  const renderVersion = (system) => {
    const v = system?.app_version ? `v${system.app_version}` : "—";
    const f = qs("#footer-version"); if (f) f.textContent = v;
    const s = qs("#sb-version"); if (s) s.textContent = v;
  };

  let sseUp = false;

  const refresh = async () => {
    try {
      const system = await get("/system");
      renderConn(true);
      renderEngine(system);
      renderVersion(system);
      bus.emit("system", system);
    } catch {
      renderConn(false);
      renderEngine(null);
      bus.emit("system", null);
    }
  };

  const offSse = bus.on("sse", (state) => {
    sseUp = Boolean(state?.connected);
    const chip = qs("#chip-sse");
    if (chip) {
      chip.dataset.state = sseUp ? "ok" : "warn";
      chip.querySelector(".chip-label").textContent = sseUp ? S("بث حي", "Live") : S("بث متوقف", "Polling");
    }
    const dot = qs("#sb-live-dot");
    const lbl = qs("#sb-live-label");
    if (dot) dot.style.background = sseUp ? "var(--ok)" : "var(--warn)";
    if (lbl) lbl.textContent = sseUp ? S("بث حي", "Live") : S("استقصاء", "Polling");
  });

  bus.on("token", renderToken);
  renderToken();

  openEvents();
  refresh();

  clearInterval(statusTimer);
  statusTimer = setInterval(() => {
    if (document.visibilityState !== "visible" || sseUp) return;
    refresh();
  }, 4000);

  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") refresh();
  });

  /* تنظيف عند مغادرة الصفحة */
  window.addEventListener("pagehide", () => {
    clearInterval(statusTimer);
    offSse();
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
      label: S("مسح رمز المصادقة", "Clear auth token"), hint: S("أمان", "Security"), ico: "key",
      run: () => { clearToken(); toast(S("تم مسح الرمز", "Token cleared"), "ok"); },
    },
    {
      label: S("تبديل الثيم (داكن/فاتح)", "Toggle theme (dark/light)"), hint: S("مظهر", "Appearance"), ico: "sun",
      run: () => { const next = toggleTheme(); toast(S(`الثيم الآن: ${next === "dark" ? "داكن" : "فاتح"}`, `Theme: ${next}`), "info"); const btn = qs("#theme-toggle"); if (btn) { btn.innerHTML = ""; btn.append(icon(next === "dark" ? "moon" : "sun", 17)); } },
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
      const item = el("div", { class: `palette-item${i === activeIdx ? " active" : ""}`, role: "option" }, [
        icon(action.ico, 17),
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
