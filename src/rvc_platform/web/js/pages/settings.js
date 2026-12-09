/* ============================================================
   settings.js — صفحة الإعدادات
   ------------------------------------------------------------
   - رمز المصادقة: حفظ/مسح/اختبار (Bearer + WebSocket)
   - تكامل HuggingFace: مستودع النموذج الافتراضي وحالته
   - النفق العام (Cloudflare): بدء/إيقاف/نسخ الرابط
   - كشف النظام: OS/CUDA/GPU/RAM/أدوات سطر الأوامر
   - سجلات المنصة + الإعداد الفعّال + بطاقة تعريف
   ============================================================ */

import { S } from "../core/i18n.js";
import { initShell } from "../core/shell.js";
import {
  bus, get, post, getToken, setToken, clearToken, ENGINE_LABELS,
} from "../core/api.js";
import { toast } from "../core/ui.js";
import {
  el, clear, icon, fmtMB, fmtGB, fmtTime, copyText, setBusy,
} from "../core/dom.js";

const root = initShell();

/* ------------------------------ رأس الصفحة ------------------------------ */

root.append(
  el("div", { class: "page-head" }, [
    el("div", { class: "page-head-text" }, [
      el("div", { class: "page-title" }, [
        el("span", { class: "title-ico" }, [icon("settings", 22)]),
        S("الإعدادات", "Settings"),
      ]),
      el("div", { class: "page-sub" }, [
        S("رمز المصادقة، تكامل HuggingFace، النفق العام، كشف النظام، السجلات والإعداد الفعّل للخدمة.",
          "Auth token, HuggingFace integration, public tunnel, system detection, logs and the effective service config."),
      ]),
    ]),
    el("div", { class: "page-actions" }, [
      el("a", { class: "btn ghost sm", href: "/guide" }, [icon("book", 14), S("الدليل", "Guide")]),
    ]),
  ]),

  el("div", { class: "grid side", id: "st-grid" }),
);

const grid = document.getElementById("st-grid");

/* ------------------------------ بطاقة عامة ------------------------------ */

function card(ico, title, { span = "" } = {}) {
  const body = el("div", { class: "card-body" });
  const tools = el("div", { class: "card-tools" });
  grid.append(el("div", { class: `card${span ? ` ${span}` : ""}` }, [
    el("div", { class: "card-head" }, [
      el("div", { class: "card-title" }, [
        el("span", { class: "card-ico" }, [icon(ico, 17)]),
        title,
      ]),
      tools,
    ]),
    body,
  ]));
  return { body, tools };
}

function kvRow(k, v) {
  return el("div", { class: "kv-row" }, [
    el("span", { class: "k" }, [k]),
    el("span", { class: "v" }, [v]),
  ]);
}

/* ============================== رمز المصادقة ============================== */

const tokenCard = card("key", S("رمز الوصول", "Access Token"));

const tokenInput = el("input", {
  type: "password", id: "st-token", class: "input ltr",
  placeholder: S("ألصق الرمز هنا", "Paste the token here"),
  autocomplete: "off", spellcheck: "false",
});
const tokenState = el("div", { class: "row tight", id: "st-token-state" }, []);
const btnTokenSave = el("button", { class: "btn primary", type: "button", id: "st-token-save" }, [
  icon("check", 15), S("حفظ الرمز", "Save token"),
]);
const btnTokenClear = el("button", { class: "btn danger", type: "button", id: "st-token-clear" }, [
  icon("trash", 15), S("مسح الرمز", "Clear token"),
]);
const btnTokenTest = el("button", { class: "btn", type: "button", id: "st-token-test" }, [
  icon("bolt", 15), S("اختبار الرمز", "Test token"),
]);

tokenCard.body.append(
  el("div", { class: "field" }, [
    el("label", { for: "st-token" }, [
      S("رمز الوصول (من ملف logs/auth.token أو خلية Colab) — نفس رمز صفحة الدخول", "Access token (from logs/auth.token or the Colab cell) — the same token as the login page"),
    ]),
    tokenInput,
    el("span", { class: "hint" }, [
      S("هذا هو رمز الدخول الموحّد: يعمل في لوحة التحكم (جلسة الدخول) وللوصول الخارجي (سكربتات، API، CI، WebSocket من أجهزة أخرى). حفظه هنا اختصار للدخول بلا لصقه في كل مرة.",
        "This is the single access token: it powers the panel (login session) and external access (scripts, API, CI, WebSocket from other machines). Saving it here is a shortcut so you don't retype it."),
    ]),
  ]),
  el("div", { class: "row" }, [btnTokenSave, btnTokenClear, btnTokenTest]),
  tokenState,
  el("div", { class: "notice info" }, [
    icon("shield", 16),
    S("إذا كان النفق العام مفعّلًا فإن الخادم يفرض المصادقة بالرمز إجباريًا على كل نداءات API، وتغيير الرمز يُنهي كل الجلسات المفتوحة.",
      "When the public tunnel is enabled the server enforces the token on every API call, and rotating the token kills every open session."),
  ]),
);

function renderTokenState() {
  const has = Boolean(getToken());
  clear(tokenState);
  tokenState.append(
    has
      ? el("span", { class: "badge ok dot" }, [S("رمز محفوظ في هذا المتصفح", "Token saved in this browser")])
      : el("span", { class: "badge idle" }, [S("غير محفوظ — سجّل الدخول من صفحة /login", "Not saved — log in from /login")]),
    el("span", { class: "small dim" }, [
      has
        ? S("يُستخدم للطلبات وWebSocket.", "Used for requests and WebSocket.")
        : S("أضفه إن كان الخادم يطلب المصادقة.", "Add it if the server requires authentication."),
    ]),
  );
}

btnTokenSave.addEventListener("click", () => {
  const value = tokenInput.value.trim();
  if (!value) {
    toast(S("أدخل رمزًا أولًا أو استخدم زر المسح.", "Enter a token first, or use the clear button."), "warn");
    return;
  }
  setToken(value);
  renderTokenState();
  toast(S("تم حفظ الرمز — سيُطبَّق على الطلبات القادمة.", "Token saved — it will apply to upcoming requests."), "ok");
});

btnTokenClear.addEventListener("click", () => {
  clearToken();
  tokenInput.value = "";
  renderTokenState();
  toast(S("تم مسح الرمز.", "Token cleared."), "info");
});

btnTokenTest.addEventListener("click", async () => {
  setBusy(btnTokenTest, true, S("جارٍ الاختبار…", "Testing…"));
  try {
    const system = await get("/system");
    const engine = ENGINE_LABELS[system.engine] || system.engine || "—";
    toast(S(`الرمز يعمل — المحرك: ${engine}`, `Token works — engine: ${engine}`), "ok");
  } catch (err) {
    toast(err.message, "error", 10000);
  } finally {
    setBusy(btnTokenTest, false);
  }
});

tokenInput.addEventListener("keydown", (ev) => {
  if (ev.key === "Enter") btnTokenSave.click();
});

tokenInput.value = getToken();
renderTokenState();

/* ============================== تكامل HuggingFace ============================== */

const hfBody = card("cloud", S("تكامل HuggingFace", "HuggingFace Integration")).body;

async function loadHf() {
  let hf = null;
  try { hf = await get("/models/hf/status"); } catch { hf = null; }
  clear(hfBody);

  if (!hf) {
    hfBody.append(el("div", { class: "muted small" }, [
      S("التكامل غير مفعّل على هذا الخادم.", "Integration is not enabled on this server."),
    ]));
    return;
  }

  hfBody.append(
    el("div", { class: "kv" }, [
      kvRow(S("المستودع", "Repository"), el("span", { class: "latin" }, [hf.repo_id || "—"])),
    ]),
    el("div", {}, [
      el("div", { class: "small dim", style: "margin-bottom:4px" }, [S("رابط النموذج", "Model URL")]),
      el("div", { class: "url-box" }, [
        el("span", { class: "latin" }, [hf.model_url || "—"]),
      ]),
    ]),
    el("div", { class: "kv" }, [
      kvRow(S("التوكن", "Token"),
        hf.token_configured
          ? el("span", { class: "badge ok" }, [S("مضبوط من RVC_HF_TOKEN", "Set from RVC_HF_TOKEN")])
          : el("span", { class: "badge warn" }, [S("غير مضبوط — أضفه في .env", "Not set — add it in .env")])),
      kvRow(S("الاسم المحلي", "Local name"), el("span", { class: "latin" }, [hf.local_name || "—"])),
      kvRow(S("الحالة", "Status"),
        hf.model?.present
          ? el("span", { class: "badge ok" }, [
              S(`منزّل (${fmtMB(hf.model.size_mb)})${hf.index?.present ? " + فهرس" : ""}`,
                `Downloaded (${fmtMB(hf.model.size_mb)})${hf.index?.present ? " + index" : ""}`),
            ])
          : el("span", { class: "badge warn" }, [S("غير منزّل بعد", "Not downloaded yet")])),
      kvRow(S("تنزيل تلقائي عند الإقلاع", "Auto download on boot"),
        hf.auto_download
          ? el("span", { class: "badge ok" }, [S("مفعّل", "Enabled")])
          : el("span", { class: "badge idle" }, [S("معطّل", "Disabled")])),
      kvRow(S("تحميل تلقائي كافتراضي", "Auto load as default"),
        hf.auto_load
          ? el("span", { class: "badge ok" }, [S("مفعّل", "Enabled")])
          : el("span", { class: "badge idle" }, [S("معطّل", "Disabled")])),
    ]),
    el("div", { class: "hint" }, [
      S("كل القيم تُجلب من متغيرات البيئة أو ملف ", "All values come from environment variables or the "),
      el("span", { class: "latin" }, [".env"]),
      S(" — لا يُخزن أي توكن داخل الواجهة. لإدارة التنزيل راجع بطاقة النموذج في لوحة التحكم.",
        " file — no token is stored in the UI. To manage the download see the model card on the Dashboard."),
    ]),
  );
}

/* ============================== النفق العام ============================== */

const tunnelCard = card("globe", S("النفق العام", "Public Tunnel"));

const btnTunnelStart = el("button", { class: "btn primary", type: "button", id: "st-tunnel-start" }, [
  icon("play", 15), S("بدء النفق", "Start tunnel"),
]);
const btnTunnelStop = el("button", { class: "btn danger", type: "button", id: "st-tunnel-stop" }, [
  icon("stop", 15), S("إيقاف النفق", "Stop tunnel"),
]);
const tunnelBox = el("div", { class: "stack tight", id: "st-tunnel-box" }, []);

tunnelCard.body.append(
  el("div", { class: "small dim" }, [
    S("ينشئ رابط trycloudflare.com مؤقتًا يعرض هذه المنصة للإنترنت. أثناء تشغيل النفق تُفرض المصادقة بالرمز.",
      "Creates a temporary trycloudflare.com link exposing this platform to the internet. While the tunnel runs, token authentication is enforced."),
  ]),
  el("div", { class: "row" }, [btnTunnelStart, btnTunnelStop]),
  tunnelBox,
);

function renderTunnelStatus(status) {
  clear(tunnelBox);
  const running = Boolean(status?.running);

  tunnelBox.append(el("div", { class: "row tight" }, [
    running
      ? el("span", { class: "badge ok dot" }, [S("النفق يعمل", "Tunnel running")])
      : el("span", { class: "badge idle" }, [S("النفق متوقف", "Tunnel stopped")]),
    status?.pid ? el("span", { class: "badge idle latin" }, [`pid ${status.pid}`]) : null,
    status?.started_at ? el("span", { class: "small dim" }, [S("منذ", "since"), " ", fmtTime(status.started_at)]) : null,
  ]));

  const urlText = status?.url || "";
  const btnCopy = el("button", { class: "btn ghost sm", type: "button", title: S("نسخ الرابط", "Copy link") }, [
    icon("copy", 14), S("نسخ", "Copy"),
  ]);
  if (!urlText) btnCopy.disabled = true;
  else {
    btnCopy.addEventListener("click", async () => {
      const ok = await copyText(urlText);
      if (ok) toast(S("تم نسخ رابط النفق.", "Tunnel link copied."), "ok", 2500);
      else toast(S("تعذّر النسخ تلقائيًا — انسخ الرابط يدويًا.", "Could not copy automatically — copy it manually."), "warn");
    });
  }
  tunnelBox.append(el("div", { class: "url-box" }, [
    el("span", { class: "latin" }, [urlText || S("لا يوجد رابط بعد.", "No link yet.")]),
    btnCopy,
  ]));

  if (urlText) {
    tunnelBox.append(el("div", { class: "hint" }, [
      S("افتح الرابط من أي متصفح مع تفعيل الرمز المحفوظ أعلاه — الرابط مؤقت ويتغير مع كل بدء.",
        "Open the link from any browser with the token saved above — the link is temporary and changes on every start."),
    ]));
  }
}

async function loadTunnelStatus() {
  try {
    renderTunnelStatus(await get("/tunnel/status"));
  } catch (err) {
    clear(tunnelBox);
    tunnelBox.append(el("div", { class: "notice danger" }, [icon("alert", 16), err.message]));
  }
}

btnTunnelStart.addEventListener("click", async () => {
  setBusy(btnTunnelStart, true, S("جارٍ إنشاء النفق (قد يستغرق ~30 ثانية)…", "Creating tunnel (may take ~30s)…"));
  try {
    const res = await post("/tunnel/start");
    toast(res?.message || S("بدأ النفق.", "Tunnel started."), "ok", 8000);
    renderTunnelStatus(await get("/tunnel/status"));
  } catch (err) {
    toast(err.message, "error", 12000);
    if (err.detail) toast(err.detail, "error", 12000);
  } finally {
    setBusy(btnTunnelStart, false);
  }
});

btnTunnelStop.addEventListener("click", async () => {
  setBusy(btnTunnelStop, true, S("جارٍ الإيقاف…", "Stopping…"));
  try {
    await post("/tunnel/stop");
    toast(S("أُوقف النفق.", "Tunnel stopped."), "ok");
  } catch (err) {
    toast(err.message, "error");
  } finally {
    setBusy(btnTunnelStop, false);
    loadTunnelStatus();
  }
});

/* تحديث حي لحالة النفق عبر SSE */
const offTunnel = bus.on("tunnel", (status) => {
  if (status && typeof status === "object" && "running" in status) renderTunnelStatus(status);
});

/* ============================== كشف النظام ============================== */

const detectCard = card("cpu", S("كشف النظام", "System Detect"));

const detectBox = el("div", { id: "st-detect-box" }, [
  el("div", { class: "loading-line" }, [el("span", { class: "spin" }), S("جارٍ الكشف…", "Detecting…")]),
]);
const btnDetect = el("button", { class: "btn ghost sm", type: "button", id: "st-detect-refresh" }, [
  icon("refresh", 14), S("إعادة الكشف", "Re-detect"),
]);
detectCard.body.append(detectBox);
detectCard.body.append(btnDetect);

function yesNo(v, yesText, noText) {
  return v
    ? el("span", { class: "badge ok" }, [yesText || S("متوفر", "Available")])
    : el("span", { class: "badge idle" }, [noText || S("غير متوفر", "Not available")]);
}

function renderDetect(detect) {
  clear(detectBox);
  const d = detect || {};
  const gpus = Array.isArray(d.gpus) ? d.gpus : [];

  detectBox.append(el("div", { class: "kv" }, [
    kvRow(S("نظام التشغيل", "OS"), el("span", { class: "latin" }, [`${d.os || "—"} ${d.os_release || ""}`.trim()])),
    kvRow(S("المعمارية", "Architecture"), el("span", { class: "latin" }, [d.arch || "—"])),
    kvRow("Python", el("span", { class: "latin" }, [d.python || "—"])),
    kvRow("CUDA", el("span", { class: "latin" }, [d.cuda || "—"])),
    kvRow(S("عدد بطاقات GPU", "GPU count"), el("span", { class: "latin" }, [String(gpus.length)])),
    kvRow(S("ذاكرة RAM", "RAM"), el("span", { class: "latin" }, [fmtMB(d.ram_mb)])),
    kvRow(S("المساحة الحرة", "Free disk"), el("span", { class: "latin" }, [fmtGB(d.disk_free_gb)])),
    kvRow("ffmpeg", yesNo(d.ffmpeg)),
    kvRow("cloudflared", d.cloudflared
      ? el("span", { class: "badge ok latin" }, [String(d.cloudflared)])
      : el("span", { class: "badge idle" }, [S("غير مثبت", "Not installed")])),
    kvRow("Colab", d.colab
      ? el("span", { class: "badge brand" }, [S("نعم", "Yes")])
      : el("span", { class: "badge idle" }, [S("لا", "No")])),
    kvRow("Drive", d.drive_mounted
      ? el("span", { class: "badge ok" }, [S("مرفق", "Mounted")])
      : el("span", { class: "badge idle" }, [S("غير مرفق", "Not mounted")])),
    kvRow("uv", d.uv
      ? el("span", { class: "badge ok latin" }, [String(d.uv)])
      : el("span", { class: "badge idle" }, [S("غير مثبت", "Not installed")])),
  ]));

  for (const gpu of gpus) {
    const cc = Array.isArray(gpu.compute_capability) && gpu.compute_capability.length
      ? ` (CC ${gpu.compute_capability.join(".")})` : "";
    detectBox.append(el("div", { class: "notice ok" }, [
      icon("cpu", 16),
      el("span", { class: "latin" }, [
        `GPU ${gpu.index ?? 0}: ${gpu.name || "—"} — ${fmtMB(gpu.memory_mb)}${cc}`,
      ]),
    ]));
  }
}

async function loadDetect() {
  try {
    renderDetect(await get("/system/detect"));
  } catch (err) {
    clear(detectBox);
    detectBox.append(el("div", { class: "notice danger" }, [icon("alert", 16), err.message]));
  }
}

btnDetect.addEventListener("click", async () => {
  setBusy(btnDetect, true, S("جارٍ الكشف…", "Detecting…"));
  clear(detectBox);
  detectBox.append(el("div", { class: "loading-line" }, [el("span", { class: "spin" }), S("جارٍ الكشف…", "Detecting…")]));
  try {
    renderDetect(await get("/system/detect"));
  } catch (err) {
    clear(detectBox);
    detectBox.append(el("div", { class: "notice danger" }, [icon("alert", 16), err.message]));
  } finally {
    setBusy(btnDetect, false);
  }
});

/* ============================== سجلات المنصة ============================== */

const logsCard = card("list", S("سجلات المنصة", "Platform Logs"), { span: "span-2" });

const logsLines = el("select", { class: "select", id: "st-logs-lines", style: "max-width:150px" }, [
  el("option", { value: "100" }, [S("100 سطر", "100 lines")]),
  el("option", { value: "200", selected: true }, [S("200 سطر", "200 lines")]),
  el("option", { value: "500" }, [S("500 سطر", "500 lines")]),
]);
const btnLogs = el("button", { class: "btn ghost sm", type: "button", id: "st-logs-refresh" }, [
  icon("refresh", 14), S("تحديث", "Refresh"),
]);
logsCard.tools.append(logsLines, btnLogs);

const logsViewer = el("pre", { class: "log-viewer", id: "st-logs" }, [
  S("جارٍ جلب السجلات…", "Loading logs…"),
]);
logsCard.body.append(logsViewer);

async function loadLogs() {
  const lines = logsLines.value || "200";
  try {
    const data = await get(`/logs?lines=${encodeURIComponent(lines)}`);
    const arr = Array.isArray(data?.lines) ? data.lines : [];
    logsViewer.textContent = arr.length ? arr.join("\n") : S("(السجل فارغ)", "(log is empty)");
    logsViewer.scrollTop = logsViewer.scrollHeight;
  } catch (err) {
    logsViewer.textContent = err.message;
  }
}

btnLogs.addEventListener("click", () => loadLogs());
logsLines.addEventListener("change", () => loadLogs());

/* ============================== عن المنصة ============================== */

const aboutCard = card("info", S("عن المنصة", "About"));
const aboutVersion = el("span", { class: "latin" }, ["—"]);

aboutCard.body.append(el("div", { class: "kv" }, [
  kvRow(S("اسم المنصة", "Platform name"), [
    S("استوديو الصوت العراقي", "Iraqi Voice Studio"),
    " — ",
    el("span", { class: "latin" }, ["Iraqi Voice Studio"]),
  ]),
  kvRow(S("الإصدار", "Version"), aboutVersion),
  kvRow(S("الواجهة", "UI"), S("واجهة متعددة الصفحات (MPA) بدون اعتمادات خارجية — تعمل محليًا وفي Colab.",
    "Multi-page app (MPA) with zero external dependencies — runs locally and in Colab.")),
  kvRow(S("المحرك", "Engine"), el("span", { class: "latin" }, ["RVC v2 · HuBERT · RMVPE/FCPE/PM"])),
]));

async function loadAbout() {
  try {
    const system = await get("/system");
    aboutVersion.textContent = `v${system.app_version || "؟"}`;
  } catch (err) {
    aboutVersion.textContent = "—";
    aboutVersion.title = err.message;
  }
}

/* ============================== الإعداد الفعّال ============================== */

const configCard = card("code", S("الإعداد الفعّل للخدمة", "Effective Config"));

const configViewer = el("pre", { class: "log-viewer", style: "max-height:340px" }, [
  S("جارٍ جلب الإعداد…", "Loading config…"),
]);
configCard.body.append(
  el("div", { class: "hint" }, [
    S("كل مفاتيح الإعداد المطبّقة فعليًا (بعد دمج الافتراضيات + ملف yaml + متغيرات البيئة) — قراءة فقط، والأسرار مموّهة.",
      "Every effectively applied config key (after merging defaults + yaml file + environment variables) — read-only, secrets are masked."),
  ]),
  el("details", { class: "config-details", id: "st-config-box" }, [
    el("summary", {}, [S("عرض الإعداد الكامل (بدون أسرار)", "Show full config (secrets masked)")]),
    configViewer,
  ]),
);

async function loadConfig() {
  try {
    const data = await get("/system/config");
    configViewer.textContent = JSON.stringify(data?.config ?? data, null, 2);
  } catch (err) {
    configViewer.textContent = S("تعذّر الجلب", "Failed to fetch") + `: ${err.message}`;
  }
}

/* ============================== الإقلاع والتنظيف ============================== */

window.addEventListener("pagehide", () => {
  offTunnel();
}, { once: true });

await Promise.allSettled([loadTunnelStatus(), loadDetect(), loadLogs(), loadAbout(), loadHf(), loadConfig()]);
