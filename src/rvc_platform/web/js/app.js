/* ============================================================
   app.js — SPA bootstrap (dashboard v2).
   - hash router with grouped navigation (14 sections, 4 groups)
   - ARIA tablist semantics + full keyboard navigation
   - single shared SSE stream (push updates replace polling)
   - command palette (Ctrl+K), global shortcuts, beforeunload guard
   - periodic /api/system polling ONLY as the SSE fallback
   ============================================================ */

import {
  bus, get, getToken, ENGINE_LABELS, el, qsa, toast, openEvents,
} from "./api.js";
import dashboard from "./views/dashboard.js";
import analytics from "./views/analytics.js";
import monitor from "./views/monitor.js";
import models from "./views/models.js";
import evaluate from "./views/evaluate.js";
import convert from "./views/convert.js";
import batch from "./views/batch.js";
import history from "./views/history.js";
import optimizer from "./views/optimizer.js";
import sessions from "./views/sessions.js";
import realtime from "./views/realtime.js";
import training from "./views/training.js";
import hf from "./views/hf.js";
import settings from "./views/settings.js";
import guide from "./views/guide.js";

/* ------------------------------ routes ------------------------------ */

const GROUPS = [
  {
    label: "الرئيسية",
    routes: [
      { id: "dashboard", label: "لوحة التحكم", view: dashboard },
      { id: "analytics", label: "مركز التحليلات", view: analytics },
      { id: "monitor", label: "مراقب النظام", view: monitor },
    ],
  },
  {
    label: "الاستوديو",
    routes: [
      { id: "models", label: "النماذج", view: models },
      { id: "evaluate", label: "تقييم النماذج", view: evaluate },
      { id: "convert", label: "تحويل الملفات", view: convert },
      { id: "batch", label: "التحويل الدفعي", view: batch },
      { id: "history", label: "سجل التحويلات", view: history },
      { id: "realtime", label: "البث اللحظي", view: realtime },
    ],
  },
  {
    label: "الذكاء",
    routes: [
      { id: "optimizer", label: "التحسين الذكي", view: optimizer },
      { id: "sessions", label: "الجلسات والذاكرة", view: sessions },
    ],
  },
  {
    label: "النظام",
    routes: [
      { id: "training", label: "التدريب", view: training },
      { id: "hf", label: "وحدة HuggingFace", view: hf },
      { id: "settings", label: "الإعدادات", view: settings },
      { id: "guide", label: "الدليل", view: guide },
    ],
  },
];

const ROUTES = GROUPS.flatMap((g) => g.routes.map((r) => ({ ...r, group: g.label })));

const viewRoot = document.getElementById("view-root");
const tabsNav = document.getElementById("tabs");
let currentCleanup = null;
let currentRoute = null;

/* ------------------------------ nav ------------------------------ */

function buildTabs() {
  tabsNav.setAttribute("role", "tablist");
  tabsNav.setAttribute("aria-label", "أقسام المنصة");
  for (const group of GROUPS) {
    const box = el("div", { class: "tab-group" });
    box.append(el("div", { class: "tab-group-label" }, [group.label]));
    const strip = el("div", { class: "tab-strip", role: "presentation" });
    for (const route of group.routes) {
      const link = el("a", {
        href: `#${route.id}`,
        class: "tab",
        dataset: { route: route.id },
        role: "tab",
        "aria-selected": "false",
        tabindex: "-1",
      }, [route.label]);
      link.addEventListener("keydown", (ev) => onTabKey(ev, link));
      link.addEventListener("click", (ev) => {
        // Ctrl/Cmd+click (or middle-click semantics) forces a remount
        if (ev.ctrlKey || ev.metaKey) {
          ev.preventDefault();
          currentRoute = null;
          location.hash = `#${route.id}`;
          route();
        }
      });
      strip.append(link);
    }
    box.append(strip);
    tabsNav.append(box);
  }
}

function tabLinks() { return qsa("a.tab", tabsNav); }

function markActiveTab(routeId) {
  for (const link of tabLinks()) {
    const active = link.dataset.route === routeId;
    link.classList.toggle("active", active);
    link.setAttribute("aria-selected", active ? "true" : "false");
    link.setAttribute("tabindex", active ? "0" : "-1");
  }
}

/* roving-tabindex keyboard navigation inside the tablist */
function onTabKey(ev, link) {
  const links = tabLinks();
  const idx = links.indexOf(link);
  let target = null;
  if (ev.key === "ArrowLeft") target = links[(idx + 1) % links.length];   // RTL: left = next
  else if (ev.key === "ArrowRight") target = links[(idx - 1 + links.length) % links.length];
  else if (ev.key === "Home") target = links[0];
  else if (ev.key === "End") target = links[links.length - 1];
  if (target) {
    ev.preventDefault();
    target.focus();
    target.click();
  }
}

/* ------------------------------ router ------------------------------ */

async function route() {
  let hash = (location.hash || "").replace(/^#/, "").split("?")[0].split("/")[0];
  if (!ROUTES.some((r) => r.id === hash)) {
    hash = "dashboard";
    if (location.hash !== `#${hash}`) {
      location.hash = `#${hash}`;
    }
  }
  if (currentRoute === hash && currentCleanup !== null) return;

  if (currentCleanup) {
    try { currentCleanup(); } catch (err) { console.error("cleanup failed", err); }
    currentCleanup = null;
  }
  currentRoute = hash;

  markActiveTab(hash);
  viewRoot.replaceChildren();
  viewRoot.append(el("div", { class: "loading-line" }, [
    el("span", { class: "spin" }),
    document.createTextNode("جارٍ تحميل القسم…"),
  ]));

  const routeDef = ROUTES.find((r) => r.id === hash);
  let cleanup = null;
  try {
    cleanup = await routeDef.view.mount(viewRoot);
  } catch (err) {
    console.error("view mount failed", err);
    viewRoot.replaceChildren();
    viewRoot.append(renderError(err));
  }
  if (currentRoute === hash) {
    currentCleanup = typeof cleanup === "function" ? cleanup : null;
  } else if (typeof cleanup === "function") {
    cleanup();
  }
}

function renderError(err) {
  return el("div", { class: "card" }, [
    el("h2", { class: "card-title" }, ["تعذّر تحميل القسم"]),
    el("div", { class: "notice danger" }, [
      el("span", { class: "n-icon" }),
      el("p", {}, [err?.message || "خطأ غير معروف"]),
    ]),
    el("button", {
      class: "btn primary",
      type: "button",
      onclick: () => { currentRoute = null; route(); },
    }, ["إعادة المحاولة"]),
  ]);
}

/* ------------------------------ beforeunload guard ------------------------------ */
/* the guard itself lives in api.js (setUnloadGuard) so views can import it */

/* ------------------------------ topbar chips ------------------------------ */

const chipConn = document.getElementById("chip-conn");
const chipEngine = document.getElementById("chip-engine");
const chipToken = document.getElementById("chip-token");

function renderChips(system) {
  if (chipConn) {
    chipConn.dataset.state = system ? "ok" : "error";
    chipConn.querySelector(".chip-label").textContent = system ? "متصل" : "غير متصل";
  }
  if (chipEngine) {
    const state = system ? system.engine : "unavailable";
    chipEngine.dataset.state = state;
    chipEngine.querySelector(".chip-label").textContent =
      system ? `المحرك: ${ENGINE_LABELS[state] || state}` : "المحرك: غير متصل";
    chipEngine.title = system?.engine_message || "";
  }
}

function renderTokenChip() {
  if (!chipToken) return;
  const hasToken = Boolean(getToken());
  chipToken.dataset.state = hasToken ? "ok" : "warn";
  chipToken.querySelector(".chip-label").textContent = hasToken ? "الرمز: محفوظ" : "الرمز: غير محدد";
}

/* ------------------------------ system status (SSE-first) ------------------------------ */

function refreshSystem() {
  return get("/system").then((system) => {
    renderChips(system);
    bus.emit("system", system);
  }).catch(() => {
    renderChips(null);
    bus.emit("system", null);   // consistent failure signal for every listener
  });
}

/* keep a slow poll ONLY as fallback while SSE is down (visibility-aware) */
let pollTimer = null;
const POLL_MS = 4000;

function startPolling() {
  if (pollTimer) clearInterval(pollTimer);
  pollTimer = setInterval(() => {
    if (document.visibilityState === "visible" && !sseConnected) refreshSystem();
  }, POLL_MS);
}

document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible") refreshSystem();
});

bus.on("token", () => {
  renderTokenChip();
  restartSse();
  refreshSystem();
  // a newly saved/cleared token must re-render the current view: its data
  // was likely fetched unauthenticated (401) before the token existed
  currentRoute = null;
  route();
});

bus.on("system", (system) => { renderChips(system); });

/* ------------------------------ SSE ------------------------------ */

let sseHandle = null;
let sseConnected = false;

function restartSse() {
  if (sseHandle) { try { sseHandle.close(); } catch { /* noop */ } }
  sseHandle = openEvents();
}

bus.on("sse", (state) => {
  sseConnected = !!(state && state.connected);
  const node = document.getElementById("sse-state");
  if (node) {
    node.dataset.state = sseConnected ? "ok" : "warn";
    node.title = sseConnected
      ? "البث الحي (SSE) متصل — التحديثات تصل فورياً بدون استقصاء"
      : "البث الحي غير متصل — تعمل الواجهة بوضع الاستقصاء الاحتياطي";
  }
});

/* ------------------------------ command palette (Ctrl+K) ------------------------------ */

let paletteBox = null;

function closePalette() {
  if (paletteBox) { paletteBox.remove(); paletteBox = null; }
}

function openPalette() {
  if (paletteBox) { closePalette(); return; }
  const backdrop = el("div", { class: "palette-backdrop" });
  paletteBox = el("div", {
    class: "palette", role: "dialog", "aria-modal": "true", "aria-label": "لوحة الأوامر",
  });
  const input = el("input", {
    class: "palette-input", type: "text", placeholder: "انتقل إلى قسم أو نفّذ أمرًا…",
    "aria-label": "بحث الأوامر",
  });
  const list = el("div", { class: "palette-list", role: "listbox" });
  paletteBox.append(input, list);
  backdrop.append(paletteBox);
  document.body.append(backdrop);

  const actions = [
    ...ROUTES.map((r) => ({
      kind: "section", label: r.label, hint: r.group,
      run: () => { location.hash = `#${r.id}`; },
    })),
    { kind: "action", label: "إعادة تحميل الواجهة", hint: "تحديث", run: () => location.reload() },
    { kind: "action", label: "فحص صحة الخادم", hint: "تشخيص", run: async () => {
        try {
          await get("/health");
          toast("الخادم يستجيب بشكل سليم", "ok");
        } catch (err) { toast(err.message, "error"); }
      } },
    { kind: "action", label: "مسح رمز المصادقة", hint: "أمان", run: () => {
        localStorage.removeItem("ivs_token");
        bus.emit("token", "");
        toast("تم مسح الرمز", "ok");
      } },
  ];

  const render = (query) => {
    const q = (query || "").trim().toLowerCase();
    const matches = q
      ? actions.filter((a) => a.label.toLowerCase().includes(q) || a.hint.includes(q))
      : actions;
    list.replaceChildren();
    for (const action of matches.slice(0, 12)) {
      const item = el("div", { class: "palette-item", role: "option", tabindex: "0" }, [
        el("span", { class: "pi-label" }, [action.label]),
        el("span", { class: "pi-hint" }, [action.hint]),
      ]);
      const activate = () => { closePalette(); action.run(); };
      item.addEventListener("click", activate);
      item.addEventListener("keydown", (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); activate(); } });
      list.append(item);
    }
    if (!matches.length) {
      list.append(el("div", { class: "palette-empty" }, ["لا توجد نتائج مطابقة"]));
    }
  };

  input.addEventListener("input", () => render(input.value));
  backdrop.addEventListener("click", (ev) => { if (ev.target === backdrop) closePalette(); });
  render("");
  input.focus();
}

/* ------------------------------ global keyboard shortcuts ------------------------------ */

document.addEventListener("keydown", (ev) => {
  const inField = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement?.tagName || "");
  // command palette
  if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "k") {
    ev.preventDefault();
    openPalette();
    return;
  }
  if (ev.key === "Escape" && paletteBox) { closePalette(); return; }
  if (inField) return;
  // shortcuts overlay
  if (ev.key === "?") {
    ev.preventDefault();
    location.hash = "#guide";
    setTimeout(() => bus.emit("guide-show-shortcuts"), 60);
  }
  // Alt+Arrow cycles sections (RTL aware)
  if (ev.altKey && (ev.key === "ArrowLeft" || ev.key === "ArrowRight")) {
    ev.preventDefault();
    const links = tabLinks();
    const current = links.findIndex((l) => l.dataset.route === currentRoute);
    const step = ev.key === "ArrowLeft" ? 1 : -1; // RTL: left = next
    const next = links[(current + step + links.length) % links.length];
    if (next) next.click();
  }
});

/* ------------------------------ footer version ------------------------------ */

async function refreshFooterVersion() {
  try {
    const system = await get("/system");
    const node = document.getElementById("footer-version");
    if (node) node.textContent = `v${system.app_version || "?"}`;
  } catch { /* footer is cosmetic; errors surface elsewhere */ }
}

/* ------------------------------ boot ------------------------------ */

window.addEventListener("hashchange", route);

buildTabs();
renderTokenChip();
route();
refreshSystem();
restartSse();
startPolling();
refreshFooterVersion();

/* expose a tiny debug handle (no data fabrication — live endpoint check) */
window.ivs = {
  health: () => get("/health").catch((e) => { toast(e.message, "error"); return null; }),
  sse: () => ({ connected: sseConnected }),
};
