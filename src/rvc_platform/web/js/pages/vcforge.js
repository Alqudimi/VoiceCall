/* ============================================================
   vcforge.js — صفحة وحدة VCClient Forge (لوحة تحكم كاملة)
   ------------------------------------------------------------
   أقسام (تبويبات):
   1. الحالة       — خط الأنابيب الكامل + حالة الخادم/النموذج/PipeWire
   2. الإعداد      — clone → uv sync → pipewire → نموذج → خادم (تقدم حي)
   3. النموذج      — كتالوج Forge + ترتيب + أيقونة + حذف + استيراد
   4. الإعدادات    — قراءة/كتابة settings/vc_conf.json عبر ETag
                     (model_id، input_gain، chunk_sec، محول f0…)
   5. الجلسة       — PUT/DELETE /api/session مع حقول مقفلة ومحدثات حية
   6. الأجهزة      — audio/compute + إعادة تحميل + auto-select
   7. السجلات      — /api/logs نصي حي + ذيل حالة الوحدة
   8. فحص API      — verify_api لكل نقاط REST الخاصة بـ Forge

   كل الطلبات تجري عبر البروكسي نفسه الأصل /api/vcforge/api/* أو
   مسارات الوحدة /api/vcforge/* — لا كشف لمنفذ Forge إطلاقًا.
   ============================================================ */

import { S } from "../core/i18n.js";
import { initShell } from "../core/shell.js";
import { API_BASE, get, post, del, getToken, liveData } from "../core/api.js";
import {
  el, clear, icon, qs, fmtMB, fmtTime, copyText, setBusy, saveLocal, loadLocal,
} from "../core/dom.js";
import { toast, confirmDialog } from "../core/ui.js";

const root = initShell();

/* ------------------------------ ثوابت ------------------------------ */

const PROXY = "/vcforge/api";          /* وكيل REST → Forge عبر api.js (/api/vcforge/api) */
const PROXY_FETCH = `${API_BASE}${PROXY}`;
const POLL_MS = 4000;
const FAST_POLL_MS = 1000;
const ACTIVE_STATES = new Set(["cloning", "syncing", "pipewire", "model", "starting", "importing"]);

const isForgeRunning = (u) => Boolean(u?.forge?.running ?? u?.forge?.server_running);
const isModelDefault = (u) => Boolean(u?.model?.is_default ?? u?.model?.engine_default);

async function proxyFetch(path, options = {}) {
  const headers = Object.assign({}, options.headers || {});
  const token = getToken();
  if (token) headers.Authorization = `Bearer ${token}`;
  return fetch(`${PROXY_FETCH}${path}`, {
    credentials: options.credentials || "same-origin",
    ...options,
    headers,
  });
}

const F0_METHODS = ["rmvpe", "crepe", "fcpe", "pm", "harvest", "dio"];
const INPUT_MODES = ["client", "host"];
const CHUNK_CHOICES = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0];

/* حقول snapshot لكل الجلسة — مقفلة (تتطلب إعادة بناء) مقابل حية */
const SESSION_FIELDS = [
  { key: "model_id", kind: "model", label: S("النموذج", "Model") },
  { key: "pitch_shift", kind: "num", min: -24, max: 24, step: 1, label: S("انزياح النغمة", "Pitch shift") },
  { key: "index_ratio", kind: "num", min: 0, max: 1, step: 0.05, label: S("نسبة الفهرس", "Index ratio") },
  { key: "chunk_sec", kind: "choice", choices: CHUNK_CHOICES, locked: true, label: S("حجم الكتلة (ث)", "Chunk (s)") },
  { key: "pitch_estimator", kind: "choice", choices: F0_METHODS, locked: true, label: S("مستخرج النبرة", "Pitch estimator") },
  { key: "extra_frame_sec", kind: "num", min: 0, max: 2, step: 0.1, locked: true, label: S("إطارات إضافية", "Extra frames") },
  { key: "input_gain", kind: "num", min: 0.1, max: 10, step: 0.1, live: true, label: S("كسب الإدخال", "Input gain") },
  { key: "input_mode", kind: "choice", choices: INPUT_MODES, locked: true, label: S("وضع الإدخال", "Input mode") },
  { key: "compute_device_id", kind: "num", min: 0, max: 16, step: 1, locked: true, label: S("معرف جهاز الحوسبة", "Compute device") },
];

/* حالة الصفحة */
const state = {
  unit: null,          /* /api/vcforge/status */
  models: [],          /* كتالوج Forge */
  settings: null,      /* settings/vc_conf.json */
  etag: null,          /* ETag للإعدادات */
  session: null,       /* حالة الجلسة الحية */
  devices: { audio: null, compute: null },
  logs: "",
  verify: null,
  activeTab: loadLocal("ivs_vcf_tab", "status") || "status",
};

/* ------------------------------ مساعدات ------------------------------ */

function card(ico, title, sub = "", tools = null) {
  const body = el("div", { class: "card-body" });
  const box = el("div", { class: "card" }, [
    el("div", { class: "card-head" }, [
      el("div", { class: "card-title" }, [
        el("span", { class: "card-ico" }, [icon(ico, 17)]),
        el("span", {}, [title]),
        sub ? el("span", { class: "card-sub" }, [sub]) : null,
      ]),
      tools ? el("div", { class: "card-tools" }, [tools]) : null,
    ]),
    body,
  ]);
  return { box, body };
}

function loading(text) {
  return el("div", { class: "loading-line" }, [el("span", { class: "spin" }), text]);
}

function badge(ok, yes, no) {
  return el("span", { class: `badge ${ok ? "ok" : "warn"}` }, [ok ? yes : no]);
}

function kv(k, v) {
  return el("div", { class: "kv-row" }, [
    el("span", { class: "k" }, [k]),
    el("span", { class: "v" }, [v]),
  ]);
}

function stateBadge(st) {
  const map = {
    idle: S("خامل", "Idle"), cloning: S("استنساخ", "Cloning"), syncing: S("مزامنة", "Syncing"),
    pipewire: S("PipeWire", "PipeWire"), model: S("النموذج", "Model"),
    starting: S("تشغيل", "Starting"), importing: S("استيراد", "Importing"),
    running: S("جاهز", "Ready"), error: S("خطأ", "Error"),
  };
  return el("span", { class: `badge ${st === "running" ? "ok" : st === "error" ? "warn" : ""}` },
    [map[st] || st]);
}

/* ------------------------------ رأس الصفحة ------------------------------ */

root.append(
  el("div", { class: "page-head" }, [
    el("div", { class: "page-head-text" }, [
      el("div", { class: "page-title" }, [
        el("span", { class: "title-ico" }, [icon("puzzle", 22)]),
        S("وحدة VCClient Forge", "VCClient Forge Unit"),
      ]),
      el("div", { class: "page-sub" }, [
        S(
          "إدارة كاملة لوحدة VCClient Forge: التثبيت والنموذج وخادم Forge، ثم كل الإعدادات والضبط والتخصيص عبر بروكسي آمن نفس الأصل — مع قسم بث لحظي مستقل عبر Forge مباشرة.",
          "Full control of the VCClient Forge unit: install, model and Forge server, then every setting and tweak through a same-origin proxy — plus a dedicated realtime stream page driven directly by Forge.",
        ),
      ]),
    ]),
    el("div", { class: "page-actions" }, [
      el("a", { class: "btn ghost sm", href: "/forgestream" },
        [icon("bolt", 14), S("البث اللحظي عبر Forge", "Forge realtime stream")]),
      el("a", { class: "btn ghost sm", href: "/guide" }, [icon("book", 14), S("الدليل", "Guide")]),
    ]),
  ]),
);

/* ------------------------------ شريط الحالة العلوي ------------------------------ */

function progressBarNode(u, { compact = false } = {}) {
  const pct = Math.max(0, Math.min(100, Math.round((u?.progress || 0) * 100)));
  const st = u?.state || "idle";
  const cls = st === "running" ? "ok" : st === "error" ? "warn" : "";
  const active = ACTIVE_STATES.has(st);
  const stepText = u?.step
    ? u.step
    : st === "running"
      ? S("اكتمل الإعداد ودمج النموذج وتشغيل الخادم بالكامل ✓", "Setup, model import & server ready ✓")
      : st === "error"
        ? S("توقف المسار عند خطأ", "Pipeline stopped with error")
        : S("جاهز للتشغيل بضغطة واحدة", "Ready for one-click launch");
  const lastLog = Array.isArray(u?.log_tail) && u.log_tail.length
    ? u.log_tail[u.log_tail.length - 1]
    : "";

  return el("div", { class: "stack tight", style: compact ? "margin-top:10px" : "margin-top:6px" }, [
    el("div", { class: "progress-label" }, [
      el("span", {}, [active ? `${S("جارٍ التنفيذ", "Running")}: ${stepText}` : stepText]),
      el("span", { class: "latin" }, [`${pct}%`]),
    ]),
    el("div", { class: "progress" }, [
      el("div", { class: `fill ${cls}`, style: `width:${pct}%` }),
    ]),
    compact && lastLog
      ? el("div", { class: "small dim latin", style: "overflow:hidden;text-overflow:ellipsis;white-space:nowrap" }, [lastLog])
      : null,
  ]);
}

const runAllBtn = el("button", { class: "btn primary sm", id: "vcf-run-all", type: "button" },
  [icon("bolt", 14), S("إعداد ودمج وتشغيل الكل", "Setup, import & start all")]);
runAllBtn.addEventListener("click", async () => {
  if (!(await confirmDialog({
    title: S("تشغيل وحدة VCClient Forge بالكامل", "Run full VCClient Forge setup"),
    message: S(
      "سيقوم هذا الزر بإعداد الوحدة بالكامل (استنساخ وتثبيت Forge + PipeWire) ثم تنزيل ودمج النموذج وتشغيل الخادم بالكامل مع متابعة حية للتقدم. متابعة؟",
      "This runs full setup (clone & sync Forge + PipeWire), imports the model, and starts the full server with live progress. Continue?",
    ),
    confirmText: S("بدء التشغيل الكامل", "Start full setup"),
  }))) return;
  setBusy(runAllBtn, true, S("جارٍ التشغيل الكامل…", "Running all…"));
  try {
    const res = await post("/vcforge/run-all", {});
    toast(res.message || S("بدأ الإعداد ودمج النموذج وتشغيل الخادم — تابع التقدم الحي أدناه.", "Full setup, model import & server start launched."), "ok");
    await refreshUnit();
    scheduleFastPoll();
  } catch (err) { toast(err.message, "error"); }
  finally { setBusy(runAllBtn, false); }
});

const serverBtn = el("button", { class: "btn ghost sm", type: "button" }, [icon("server", 14), S("خادم Forge", "Forge server")]);
serverBtn.addEventListener("click", () => {
  state.activeTab = "server";
  saveLocal("ivs_vcf_tab", "server");
  updateTabStrip(); renderPanel();
});

const stripCard = card("puzzle", S("حالة الوحدة", "Unit status"), "", el("div", { class: "row tight" }, [runAllBtn, serverBtn]));
root.append(stripCard.box);

/* ------------------------------ التبويبات ------------------------------ */

const TABS = [
  { id: "status", ico: "gauge", label: () => S("الحالة", "Status") },
  { id: "server", ico: "server", label: () => S("الخادم", "Server") },
  { id: "models", ico: "layers", label: () => S("النماذج", "Models") },
  { id: "settings", ico: "settings", label: () => S("الإعدادات", "Settings") },
  { id: "session", ico: "bolt", label: () => S("الجلسة الحية", "Live session") },
  { id: "devices", ico: "cpu", label: () => S("الأجهزة", "Devices") },
  { id: "logs", ico: "history", label: () => S("السجلات", "Logs") },
  { id: "verify", ico: "heart", label: () => S("فحص API", "API check") },
];

const tabRow = el("div", { class: "tabs-strip", role: "tablist", "aria-label": S("أقسام وحدة Forge", "Forge unit sections") });
for (const tab of TABS) {
  const btn = el("button", {
    class: "tab-btn", type: "button", role: "tab",
    "aria-selected": String(tab.id === state.activeTab),
    dataset: { tab: tab.id },
  }, [icon(tab.ico, 15), tab.label()]);
  btn.addEventListener("click", () => {
    state.activeTab = tab.id;
    saveLocal("ivs_vcf_tab", tab.id);
    updateTabStrip(); renderPanel();
  });
  tabRow.append(btn);
}
root.append(tabRow);

function updateTabStrip() {
  for (const b of Array.from(tabRow.children)) {
    const on = b.dataset.tab === state.activeTab;
    b.classList.toggle("active", on);
    b.setAttribute("aria-selected", String(on));
  }
}

const panel = el("div", {});
root.append(panel);

/* ------------------------------ تبويب: الحالة ------------------------------ */

function renderStatus() {
  const box = el("div", { class: "stack" });
  const u = state.unit;
  if (!u) { box.append(loading(S("جارٍ جلب الحالة…", "Loading status…"))); return box; }

  /* خط الأنابيب */
  const prog = progressBarNode(u);
  box.append(el("div", { class: "card" }, [
    el("div", { class: "card-head" }, [
      el("div", { class: "card-title" }, [
        el("span", { class: "card-ico" }, [icon("gauge", 17)]),
        S("خط الأنابيب", "Pipeline"),
      ]),
    ]),
    el("div", { class: "card-body" }, [
      el("div", { class: "row tight", style: "gap:8px;flex-wrap:wrap" }, [
        stateBadge(u.state),
        el("span", { class: "latin" }, [`${Math.round((u.progress || 0) * 100)}%`]),
      ]),
      prog,
      u.error ? el("div", { class: "notice danger" }, [icon("alert", 16), u.error]) : null,
    ]),
  ]));

  /* بطاقات kpi */
  const f = u.forge || {}, m = u.model || {}, pw = u.pipewire || {};
  const running = isForgeRunning(u);
  const kpis = el("div", { class: "kpis" }, [
    el("div", { class: "kpi" }, [
      el("span", { class: "kpi-label" }, [S("خادم Forge", "Forge server")]),
      el("span", { class: "kpi-value" }, [running ? S("يعمل", "UP") : S("متوقف", "DOWN")]),
      el("span", { class: "kpi-sub latin" }, [f.base_url || `:${f.port || 18888}`]),
    ]),
    el("div", { class: "kpi" }, [
      el("span", { class: "kpi-label" }, [S("النموذج", "Model")]),
      el("span", { class: "kpi-value" }, [m.imported ? S("مُدمج", "Imported") : S("غير مُدمج", "Missing")]),
      el("span", { class: "kpi-sub" }, [m.repo_id || "—"]),
    ]),
    el("div", { class: "kpi" }, [
      el("span", { class: "kpi-label" }, [S("PipeWire", "PipeWire")]),
      el("span", { class: "kpi-value" }, [pw.daemon_running ? S("نشِط", "Active") : S("متوقف", "Down")]),
      el("span", { class: "kpi-sub latin" }, [pw.version || "not installed"]),
    ]),
    el("div", { class: "kpi" }, [
      el("span", { class: "kpi-label" }, [S("الإصدار", "Version")]),
      el("span", { class: "kpi-value latin" }, [f.version || "—"]),
      el("span", { class: "kpi-sub latin" }, [f.python || "python —"]),
    ]),
  ]);
  box.append(kpis);

  /* تفاصيل النموذج + ذيل السجل */
  const detailCard = card("layers", S("تفاصيل النموذج والتكامل", "Model & integration details"));
  detailCard.body.append(
    kv(S("مستودع HF", "HF repo"), m.repo_id || "—"),
    kv(S("الاسم المحلي", "Local name"), m.local_name || "iraqi_voice"),
    kv(S("التوكن", "Token"), m.token_configured ? S("مضبوط ✓", "set ✓") : S("غير مضبوط", "not set")),
    kv(S("افتراضي في Forge", "Forge default"), isModelDefault(u) ? S("نعم ✓", "yes ✓") : S("لا", "no")),
    kv(S("نقطة خادم Forge", "Forge endpoint"), f.base_url || `http://127.0.0.1:${f.port || 18888}`),
  );
  box.append(detailCard.box);

  const logCard = card("history", S("ذيل سجل الوحدة", "Unit log tail"));
  const pre = el("pre", { class: "log-viewer", style: "max-height:220px" },
    [(u.log_tail || []).join("\n") || "—"]);
  logCard.body.append(pre);
  box.append(logCard.box);

  return box;
}

/* ------------------------------ تبويب: الخادم ------------------------------ */

function renderServer() {
  const box = el("div", { class: "stack" });
  const u = state.unit || {};
  const f = u.forge || {};
  const running = isForgeRunning(u);

  const startBtn = el("button", { class: "btn", type: "button" }, [icon("play", 14), S("تشغيل خادم Forge", "Start Forge server")]);
  startBtn.addEventListener("click", async () => {
    setBusy(startBtn, true, S("جارٍ التشغيل…", "Starting…"));
    try {
      const res = await post("/vcforge/server/start", {});
      toast(res.message || (res.started ? S("بدأ تشغيل الخادم — تابع التقدم الحي أعلاه.", "Server starting — watch live progress above.") : S("الخادم يعمل أصلًا.", "Server already running.")), "ok");
      await refreshUnit();
      scheduleFastPoll();
      renderPanel();
    } catch (err) { toast(err.message, "error"); }
    finally { setBusy(startBtn, false); }
  });

  const stopBtn = el("button", { class: "btn ghost", type: "button" }, [icon("stop", 14), S("إيقاف الخادم", "Stop server")]);
  stopBtn.addEventListener("click", async () => {
    setBusy(stopBtn, true, S("جارٍ الإيقاف…", "Stopping…"));
    try {
      const res = await post("/vcforge/server/stop", {});
      toast(res.message || S("أُوقف الخادم.", "Server stopped."), "ok");
      await refreshUnit(); renderPanel();
    } catch (err) { toast(err.message, "error"); }
    finally { setBusy(stopBtn, false); }
  });

  const pwBtn = el("button", { class: "btn ghost", type: "button" }, [icon("wave", 14), S("تثبيت/تشغيل PipeWire", "Install/run PipeWire")]);
  pwBtn.addEventListener("click", async () => {
    setBusy(pwBtn, true, S("جارٍ تجهيز PipeWire…", "Preparing PipeWire…"));
    try {
      const res = await post("/vcforge/pipewire", {});
      if (res.pipewire?.daemon_running) toast(S("PipeWire يعمل (بدون root) ✓", "PipeWire running (user-space) ✓"), "ok");
      else toast(S("اكتمل التثبيت — الخدمة غير نشطة بعد.", "Install done — daemon not active yet."), "warn");
      await refreshUnit(); renderPanel();
    } catch (err) { toast(err.message, "error"); }
    finally { setBusy(pwBtn, false); }
  });

  const impBtn = el("button", { class: "btn ghost", type: "button" }, [icon("download", 14), S("استيراد النموذج إلى Forge", "Import model into Forge")]);
  impBtn.addEventListener("click", async () => {
    setBusy(impBtn, true, S("جارٍ الاستيراد…", "Importing…"));
    try {
      const res = await post("/vcforge/model/import", {});
      toast(S("استُورد النموذج وضُبط كافتراضي ✓", "Model imported and set as default ✓"), "ok");
      await refreshUnit(); loadForgeData(); renderPanel();
    } catch (err) { toast(err.message, "error"); }
    finally { setBusy(impBtn, false); }
  });

  const srvCard = card("server", S("تشغيل خادم VCClient Forge", "VCClient Forge server control"),
    running ? S("يعمل الآن", "running") : S("متوقف", "stopped"),
    el("div", { class: "row tight" }, [startBtn, stopBtn]));
  srvCard.body.append(
    kv(S("الحالة", "State"), running ? S("يعمل ✓", "UP ✓") : S("متوقف", "down")),
    kv(S("النقطة", "Endpoint"), f.base_url || `http://127.0.0.1:${f.port || 18888}`),
    kv(S("الإصدار", "Version"), f.version || "—"),
    kv(S("بايثون", "Python"), f.python || "—"),
    kv(S("PID", "PID"), String(f.pid || "—")),
  );
  box.append(srvCard.box);

  const pwCard = card("wave", S("طبقة الصوت PipeWire (user-space)", "PipeWire audio layer (user-space)"), "", el("div", { class: "row tight" }, [pwBtn]));
  const pw = u.pipewire || {};
  pwCard.body.append(
    kv(S("الخدمة", "Daemon"), pw.daemon_running ? S("نشِطة ✓", "active ✓") : S("غير نشِطة", "inactive")),
    kv(S("مثبتة", "Installed"), pw.installed ? S("نعم", "yes") : S("لا", "no")),
    kv(S("الإصدار", "Version"), pw.version || "—"),
    kv(S("المقبس", "Socket"), pw.socket || "—"),
  );
  box.append(pwCard.box);

  const modelCard = card("layers", S("استيراد النموذج إلى كتالوج Forge", "Model import into Forge catalog"), "", impBtn);
  const m = u.model || {};
  modelCard.body.append(
    kv(S("المصدر", "Source"), m.repo_id || "—"),
    kv(S("الملفات", "Files"), `${m.local_name || "iraqi_voice"}.pth + .index → ONNX`),
    kv(S("الحالة في الكتالوج", "In catalog"), m.imported ? S("موجود ✓", "present ✓") : S("غير موجود", "absent")),
  );
  box.append(modelCard.box);

  return box;
}

/* ------------------------------ تبويب: النماذج ------------------------------ */

function renderModels() {
  const box = el("div", { class: "stack" });
  if (!isForgeRunning(state.unit)) {
    box.append(el("div", { class: "notice warn" }, [
      icon("alert", 16),
      S("خادم Forge غير مشغّل — شغّله من تبويب الخادم لعرض النماذج.", "Forge server is down — start it from the Server tab to list models."),
    ]));
    return box;
  }
  if (!state.models.length) {
    box.append(loading(S("جارٍ جلب كتالوج النماذج…", "Loading model catalog…")));
    return box;
  }

  const tbl = el("div", { class: "table-wrap" }, [
    el("table", { class: "tbl" }, [
      el("thead", {}, [el("tr", {}, [
        el("th", {}, [S("النموذج", "Model")]),
        el("th", {}, [S("الخصائص", "Traits")]),
        el("th", {}, [S("النغمة/الفهرس", "Pitch/Index")]),
        el("th", {}, [S("افتراضي", "Default")]),
        el("th", {}, [S("إجراءات", "Actions")]),
      ])]),
      el("tbody", {}, state.models.map((m) => {
        const row = el("tr", {});
        const delBtn = el("button", { class: "btn ghost sm", type: "button" }, [icon("trash", 13), S("حذف", "Delete")]);
        delBtn.addEventListener("click", async () => {
          if (!(await confirmDialog(S(`حذف النموذج «${m.name}» من كتالوج Forge؟`, `Delete model “${m.name}” from the Forge catalog?`)))) return;
          try {
            await del(`${PROXY}/api/models/${m.id}`);
            toast(S("حُذف النموذج.", "Model deleted."), "ok");
            loadForgeData().then(renderPanel);
          } catch (err) { toast(err.message, "error"); }
        });
        row.append(
          el("td", {}, [
            el("div", { class: "row tight", style: "gap:8px" }, [
              m.has_icon ? el("img", { src: `${PROXY_FETCH}/api/models/${m.id}/icon`, style: "width:24px;height:24px;border-radius:4px", alt: "" }) : null,
              el("strong", {}, [m.name]),
            ]),
            el("div", { class: "latin kpi-sub" }, [m.id]),
          ]),
          el("td", {}, [
            `f0: ${m.supports_f0 ? "✓" : "✗"} · ${(m.sample_rate / 1000)}kHz · ${m.embedder || "—"}`,
          ]),
          el("td", {}, [
            `pitch ${m.pitch_shift ?? 0} · ${m.index_ratio ?? 0}`,
          ]),
          el("td", {}, [
            state.settings?.model_id === m.id ? badge(true, S("افتراضي ✓", "default ✓"), "") : "",
          ]),
          el("td", {}, [delBtn]),
        );
        return row;
      })),
    ]),
  ]);
  box.append(tbl);

  /* ضبط افتراضي + ترتيب */
  const defaultRow = el("div", { class: "row tight", style: "gap:8px;flex-wrap:wrap" });
  const selWrap = el("div", { class: "field" }, [
    el("label", { class: "bar-label" }, [S("النموذج الافتراضي", "Default model")]),
  ]);
  const sel = el("select", { class: "select" });
  for (const m of state.models) {
    sel.append(el("option", { value: m.id, selected: state.settings?.model_id === m.id }, [m.name]));
  }
  selWrap.append(sel);
  const setDefBtn = el("button", { class: "btn ghost sm", type: "button" }, [icon("check", 13), S("ضبط كافتراضي", "Set as default")]);
  setDefBtn.addEventListener("click", async () => {
    try {
      await saveSettings({ model_id: sel.value });
      toast(S("ضُبط النموذج الافتراضي في settings/vc_conf.json ✓", "Default model saved to settings/vc_conf.json ✓"), "ok");
      loadForgeData().then(renderPanel);
    } catch (err) { toast(err.message, "error"); }
  });
  defaultRow.append(selWrap, setDefBtn);
  box.append(defaultRow);

  return box;
}

/* ------------------------------ تبويب: الإعدادات ------------------------------ */

/* الحقول القابلة للتحرير في settings/vc_conf.json (المُتحقق منها فعليًا) */
const SETTINGS_FIELDS = [
  { key: "model_id", kind: "model", label: S("النموذج الافتراضي", "Default model") },
  { key: "input_gain", kind: "num", min: 0.1, max: 10, step: 0.1, label: S("كسب الإدخال", "Input gain") },
  { key: "input_volume", kind: "num", min: 0, max: 3, step: 0.05, label: S("حجم الإدخال", "Input volume") },
  { key: "output_volume", kind: "num", min: 0, max: 3, step: 0.05, label: S("حجم الإخراج", "Output volume") },
  { key: "crossfade_sec", kind: "num", min: 0, max: 1, step: 0.05, label: S("مزج تداخلي (ث)", "Crossfade (s)") },
  { key: "silence_threshold", kind: "num", min: 0, max: 1, step: 0.01, label: S("عتبة الصمت", "Silence threshold") },
  { key: "silence_frames", kind: "num", min: 0, max: 32, step: 1, label: S("إطارات الصمت", "Silence frames") },
  { key: "pitch_estimator", kind: "choice", choices: F0_METHODS, label: S("مستخرج النبرة", "Pitch estimator") },
  { key: "pitch_shift", kind: "num", min: -24, max: 24, step: 1, label: S("انزياح النغمة", "Pitch shift") },
  { key: "index_ratio", kind: "num", min: 0, max: 1, step: 0.05, label: S("نسبة الفهرس", "Index ratio") },
  { key: "extra_frame_sec", kind: "num", min: 0, max: 2, step: 0.1, label: S("إطارات إضافية (ث)", "Extra frames (s)") },
  { key: "chunk_sec", kind: "choice", choices: CHUNK_CHOICES, label: S("حجم الكتلة (ث)", "Chunk (s)") },
  { key: "input_mode", kind: "choice", choices: INPUT_MODES, label: S("وضع الإدخال", "Input mode") },
  { key: "compute_device_id", kind: "num", min: 0, max: 16, step: 1, label: S("جهاز الحوسبة", "Compute device") },
  { key: "theme", kind: "text", label: S("سمة الواجهة", "UI theme") },
  { key: "accent_color", kind: "text", label: S("لون التمييز", "Accent color") },
];

function renderSettings() {
  const box = el("div", { class: "stack" });
  if (!isForgeRunning(state.unit)) {
    box.append(el("div", { class: "notice warn" }, [
      icon("alert", 16),
      S("خادم Forge غير مشغّل — الإعدادات تُقرأ وتُكتب عبر خادم Forge نفسه.", "Forge server is down — settings are read/written through the Forge server itself."),
    ]));
    return box;
  }
  const st = state.settings;
  if (!st) { box.append(loading(S("جارٍ جلب الإعدادات…", "Loading settings…"))); return box; }

  const saveBtn = el("button", { class: "btn", type: "button" }, [icon("check", 14), S("حفظ الإعدادات", "Save settings")]);
  const grid = el("div", { class: "kv-grid" });
  const inputs = {};

  for (const f of SETTINGS_FIELDS) {
    const val = st[f.key];
    const fieldWrap = el("div", { class: "field" }, [el("label", { class: "bar-label" }, [f.label])]);
    let input;
    if (f.kind === "model") {
      input = el("select", { class: "select" });
      for (const m of state.models) {
        input.append(el("option", { value: m.id, selected: val === m.id }, [m.name]));
      }
    } else if (f.kind === "choice") {
      input = el("select", { class: "select" });
      for (const c of f.choices) {
        input.append(el("option", { value: String(c), selected: String(val) === String(c) },
          [String(c)]));
      }
    } else if (f.kind === "num") {
      input = el("input", { class: "input", type: "number", min: f.min, max: f.max, step: f.step, value: val ?? "" });
    } else {
      input = el("input", { class: "input", type: "text", value: val ?? "" });
    }
    inputs[f.key] = input;
    fieldWrap.append(input);
    grid.append(fieldWrap);
  }

  saveBtn.addEventListener("click", async () => {
    const patch = {};
    for (const f of SETTINGS_FIELDS) {
      const input = inputs[f.key];
      let v = input.value;
      if (f.kind === "num") v = Number(v);
      if (v !== st[f.key]) patch[f.key] = v;
    }
    if (!Object.keys(patch).length) { toast(S("لا تغييرات لحفظها.", "No changes to save."), "info"); return; }
    try {
      await saveSettings(patch);
      toast(S("حُفظت الإعدادات في settings/vc_conf.json (ETag ✓) — الحقول المقفلة تُطبق عند إعادة بناء الجلسة.", "Settings saved to settings/vc_conf.json (ETag ✓) — locked fields apply on session rebuild."), "ok");
      await loadForgeData(); renderPanel();
    } catch (err) { toast(err.message, "error"); }
  });

  const resetBtn = el("button", { class: "btn ghost sm", type: "button" }, [icon("refresh", 13), S("إعادة قراءة", "Reload")]);
  resetBtn.addEventListener("click", async () => { await loadForgeData(); renderPanel(); });

  const settingsCard = card("settings", S("إعدادات Forge — settings/vc_conf.json", "Forge settings — settings/vc_conf.json"),
    S("كتابة مباشرة عبر ETag", "ETag optimistic writes"),
    el("div", { class: "row tight" }, [resetBtn, saveBtn]));
  settingsCard.body.append(grid);
  box.append(settingsCard.box);

  /* ETag معلومات */
  const etagCard = card("shield", S("تزامن الكتابة", "Write concurrency"));
  etagCard.body.append(
    kv("ETag", state.etag || "—"),
    kv(S("آخر تحديث", "Last update"), fmtTime(Date.now())),
    kv(S("الحقول المقفلة", "Locked fields"), S("تُطبق عند إعادة بناء الجلسة (409 → session_rebuild_required)", "Applied on session rebuild (409 → session_rebuild_required)")),
  );
  box.append(etagCard.box);

  return box;
}

async function saveSettings(patch) {
  /* قراءة-تعديل-كتابة مع If-Match — نفس تحقق التسليم الفعلي */
  const cur = { ...state.settings, ...patch };
  const headers = state.etag ? { "If-Match": state.etag } : {};
  const res = await proxyFetch("/api/settings", {
    method: "PUT",
    headers: { "Content-Type": "application/json", ...headers },
    body: JSON.stringify(cur),
  });
  if (res.status === 422) throw new Error(S("قيمة غير صالحة — راجع المدخلات (422)", "Invalid value — check the inputs (422)"));
  if (res.status === 409) throw new Error(S("تعارض ETag — أعد القراءة ثم أعد المحاولة (409)", "ETag conflict — reload and retry (409)"));
  if (!res.ok) throw new Error(`PUT settings → ${res.status}`);
  const body = await res.json();
  state.settings = body;
  state.etag = res.headers.get("etag") || state.etag;
}

/* ------------------------------ تبويب: الجلسة الحية ------------------------------ */

function renderSession() {
  const box = el("div", { class: "stack" });
  if (!isForgeRunning(state.unit)) {
    box.append(el("div", { class: "notice warn" }, [
      icon("alert", 16),
      S("شغّل خادم Forge أولًا لبدء جلسة تحويل لحظية.", "Start the Forge server first to begin a realtime session."),
    ]));
    return box;
  }
  const sess = state.session;

  const startBtn = el("button", { class: "btn", type: "button" }, [icon("play", 14), S("بدء الجلسة (client mode)", "Start session (client mode)")]);
  const stopBtn = el("button", { class: "btn ghost", type: "button" }, [icon("stop", 14), S("إيقاف الجلسة", "Stop session")]);
  const goStream = el("a", { class: "btn ghost sm", href: "/forgestream" }, [icon("bolt", 13), S("افتح البث اللحظي", "Open realtime stream")]);

  const controlsCard = card("bolt", S("جلسة التحويل اللحظية في Forge", "Forge realtime conversion session"),
    sess?.status ? S(`الحالة: ${sess.status}`, `status: ${sess.status}`) : "",
    el("div", { class: "row tight" }, [startBtn, stopBtn, goStream]));
  controlsCard.body.append(
    kv(S("الحالة", "Status"), sess?.status || "—"),
    kv(S("النموذج", "Model"), sess?.model_id || "—"),
    kv(S("الوضع", "Mode"), sess?.input_mode || "client"),
    kv(S("معدل الإدخال", "Input SR"), `${sess?.input_sample_rate || "—"} Hz`),
    kv(S("الحقول المقفلة", "Locked fields"), (sess?.locked_fields || []).join(", ") || "—"),
  );
  box.append(controlsCard.box);

  /* محرر snapshot — الحقول الحية تُحدّث فورًا، المقفلة تفرض إعادة بناء */
  const snapCard = card("edit", S("محرر معاملات الجلسة (snapshot)", "Session snapshot editor"),
    S("حية = فورية، مقفلة = إعادة بناء", "live = instant, locked = rebuild"));
  const grid = el("div", { class: "kv-grid" });
  const inputs = {};
  const base = sess?.snapshot || sess || {};

  for (const f of SESSION_FIELDS) {
    const wrap = el("div", { class: "field" }, [
      el("label", { class: "bar-label" }, [
        f.label,
        f.locked ? el("span", { class: "badge warn" }, [S("مقفل", "locked")]) :
          f.live ? el("span", { class: "badge ok" }, [S("حي", "live")]) : null,
      ]),
    ]);
    let input;
    if (f.kind === "model") {
      input = el("select", { class: "select" });
      for (const m of state.models) {
        input.append(el("option", { value: m.id, selected: base[f.key] === m.id }, [m.name]));
      }
    } else if (f.kind === "choice") {
      input = el("select", { class: "select" });
      for (const c of f.choices) {
        input.append(el("option", { value: String(c), selected: String(base[f.key] ?? "") === String(c) }, [String(c)]));
      }
    } else {
      input = el("input", { class: "input", type: "number", min: f.min, max: f.max, step: f.step, value: base[f.key] ?? "" });
    }
    inputs[f.key] = input;
    wrap.append(input);
    grid.append(wrap);
  }
  snapCard.body.append(grid);

  const applyBtn = el("button", { class: "btn", type: "button" }, [icon("send", 14), S("تطبيق على الجلسة", "Apply to session")]);
  applyBtn.addEventListener("click", async () => {
    const snap = {};
    for (const f of SESSION_FIELDS) {
      let v = inputs[f.key].value;
      if (f.kind !== "model" && f.kind !== "choice") v = Number(v);
      snap[f.key] = v;
    }
    if (!snap.model_id) snap.model_id = state.models[0]?.id;
    if (!snap.input_mode) snap.input_mode = "client";
    if (!snap.compute_device_id && snap.compute_device_id !== 0) snap.compute_device_id = 0;
    try {
      const res = await proxyFetch("/api/session", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(snap),
      });
      const body = await res.json().catch(() => ({}));
      if (res.status === 202) {
        toast(S("الجلسة تُبنى الآن (starting) — الحقول الحية تُطبق فورًا.", "Session is rebuilding (starting) — live fields apply instantly."), "ok");
      } else if (res.status === 200) {
        toast(S("طُبّقت المعاملات الحية (200) ✓", "Live parameters applied (200) ✓"), "ok");
      } else if (res.status === 409 && body.code === "session_rebuild_required") {
        const fields = (body.details?.conflicting_fields || []).join(", ");
        toast(S(`تتطلب إعادة بناء — أوقف الجلسة ثم ابدأها بالقيم الجديدة (${fields})`, `Rebuild required — stop then start with new values (${fields})`), "warn");
      } else {
        toast(`PUT session → ${res.status}`, "error");
      }
      await loadSession(); renderPanel();
    } catch (err) { toast(err.message, "error"); }
  });
  snapCard.body.append(el("div", { class: "row end" }, [applyBtn]));
  box.append(snapCard.box);

  startBtn.addEventListener("click", async () => {
    const snap = { model_id: state.settings?.model_id || state.models[0]?.id, input_mode: "client", compute_device_id: 0 };
    try {
      const res = await proxyFetch("/api/session", {
        method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(snap),
      });
      if (res.status === 202) {
        toast(S("بدأت الجلسة (starting) — انتظر ثوانٍ ثم افتح البث اللحظي.", "Session started (starting) — wait a few seconds then open the realtime stream."), "ok");
        await new Promise((r) => setTimeout(r, 2500));
        await loadSession(); renderPanel();
      } else {
        const body = await res.json().catch(() => ({}));
        toast(body.message || `PUT session → ${res.status}`, "error");
      }
    } catch (err) { toast(err.message, "error"); }
  });

  stopBtn.addEventListener("click", async () => {
    try {
      await del(`${PROXY}/api/session`);
      toast(S("أُوقفت الجلسة.", "Session stopped."), "ok");
      await loadSession(); renderPanel();
    } catch (err) { toast(err.message, "error"); }
  });

  return box;
}

/* ------------------------------ تبويب: الأجهزة ------------------------------ */

function renderDevices() {
  const box = el("div", { class: "stack" });
  if (!isForgeRunning(state.unit)) {
    box.append(el("div", { class: "notice warn" }, [
      icon("alert", 16),
      S("شغّل خادم Forge لعرض الأجهزة.", "Start the Forge server to list devices."),
    ]));
    return box;
  }
  const audio = state.devices.audio, compute = state.devices.compute;
  if (!audio && !compute) { box.append(loading(S("جارٍ جلب الأجهزة…", "Loading devices…"))); return box; }

  /* صوت */
  const audioCard = card("speaker", S("أجهزة الصوت", "Audio devices"));
  if (audio) {
    const inputs = audio.inputs || [], outputs = audio.outputs || [];
    audioCard.body.append(
      el("div", { class: "bar-label" }, [S(`مدخلات (${inputs.length})`, `Inputs (${inputs.length})`)]),
      el("div", { class: "stack tight" }, inputs.map((d) => kv(d.name || d.id, d.is_default ? S("افتراضي", "default") : (d.channels ? `${d.channels}ch` : "—")))),
      el("div", { class: "bar-label" }, [S(`مخرجات (${outputs.length})`, `Outputs (${outputs.length})`)]),
      el("div", { class: "stack tight" }, outputs.map((d) => kv(d.name || d.id, d.is_default ? S("افتراضي", "default") : "—"))),
    );
  } else audioCard.body.append(loading(S("…", "…")));

  const reloadAudioBtn = el("button", { class: "btn ghost sm", type: "button" }, [icon("refresh", 13), S("إعادة تحميل", "Reload")]);
  reloadAudioBtn.addEventListener("click", async () => {
    try { await post(`${PROXY}/api/devices/audio/reload`, {}); toast(S("أُعيد تحميل أجهزة الصوت ✓", "Audio devices reloaded ✓"), "ok"); await loadDevices(); renderPanel(); }
    catch (err) { toast(err.message, "error"); }
  });
  audioCard.body.append(reloadAudioBtn);
  box.append(audioCard.box);

  /* حوسبة */
  const computeCard = card("cpu", S("أجهزة الحوسبة", "Compute devices"));
  if (compute) {
    computeCard.body.append(
      el("div", { class: "stack tight" }, (Array.isArray(compute) ? compute : [compute]).map((d) =>
        kv(`${d.provider || d.canonical_id || d.id}`, `${d.name || d.device || ""} ${d.id === 0 ? "(CPU)" : ""}`))),
    );
  } else computeCard.body.append(loading(S("…", "…")));

  const autoBtn = el("button", { class: "btn ghost sm", type: "button" }, [icon("bolt", 13), S("اختيار تلقائي", "Auto-select")]);
  autoBtn.addEventListener("click", async () => {
    try {
      const res = await post(`${PROXY}/api/devices/compute/auto-select`, {});
      toast(S(`اختير: ${res.device?.canonical_id || "✓"}`, `Selected: ${res.device?.canonical_id || "✓"}`), "ok");
      await loadDevices(); renderPanel();
    } catch (err) { toast(err.message, "error"); }
  });
  const reloadCompBtn = el("button", { class: "btn ghost sm", type: "button" }, [icon("refresh", 13), S("إعادة تحميل", "Reload")]);
  reloadCompBtn.addEventListener("click", async () => {
    try { await post(`${PROXY}/api/devices/compute/reload`, {}); toast(S("أُعيد تحميل أجهزة الحوسبة ✓", "Compute devices reloaded ✓"), "ok"); await loadDevices(); renderPanel(); }
    catch (err) { toast(err.message, "error"); }
  });
  computeCard.body.append(el("div", { class: "row tight" }, [autoBtn, reloadCompBtn]));
  box.append(computeCard.box);

  return box;
}

/* ------------------------------ تبويب: السجلات ------------------------------ */

function renderLogs() {
  const box = el("div", { class: "stack" });
  const logsCard = card("history", S("سجل Forge الخام — /api/logs", "Raw Forge log — /api/logs"));
  const pre = el("pre", { class: "log-viewer", style: "max-height:420px" }, [state.logs || "—"]);
  logsCard.body.append(pre);
  const copyBtn = el("button", { class: "btn ghost sm", type: "button" }, [icon("copy", 13), S("نسخ", "Copy")]);
  copyBtn.addEventListener("click", async () => {
    try { await copyText(state.logs || ""); toast(S("نُسخ السجل.", "Log copied."), "ok"); }
    catch { toast(S("تعذّر النسخ.", "Copy failed."), "warn"); }
  });
  const refreshBtn = el("button", { class: "btn ghost sm", type: "button" }, [icon("refresh", 13), S("تحديث", "Refresh")]);
  refreshBtn.addEventListener("click", async () => {
    try { state.logs = await proxyFetch("/api/logs").then((r) => r.text()); renderPanel(); }
    catch (err) { toast(err.message, "error"); }
  });
  logsCard.body.append(el("div", { class: "row tight" }, [copyBtn, refreshBtn]));
  box.append(logsCard.box);
  return box;
}

/* ------------------------------ تبويب: فحص API ------------------------------ */

function renderVerify() {
  const box = el("div", { class: "stack" });
  const runBtn = el("button", { class: "btn", type: "button" }, [icon("heart", 14), S("تشغيل الفحص الشامل", "Run full check")]);
  runBtn.addEventListener("click", async () => {
    setBusy(runBtn, true, S("جارٍ الفحص…", "Checking…"));
    try {
      state.verify = await get("/vcforge/verify");
      renderPanel();
      const v = state.verify;
      if (v.ok) toast(S(`كل النقاط سليمة (${v.passed}/${v.checked}) ✓`, `All endpoints healthy (${v.passed}/${v.checked}) ✓`), "ok");
      else toast(S(`تعطلت ${v.checked - v.passed} من ${v.checked} نقاط — راجع القائمة.`, `${v.checked - v.passed} of ${v.checked} endpoints failed — see the list.`), "warn");
    } catch (err) { toast(err.message, "error"); }
    finally { setBusy(runBtn, false); }
  });

  const vCard = card("heart", S("فحص REST API لخادم Forge", "Forge REST API health check"), "", runBtn);
  if (!state.verify) {
    vCard.body.append(el("div", { class: "empty-state" }, [
      icon("heart", 20),
      S("لم يُشغّل الفحص بعد — يفحص كل نقاط REST الموثقة (session/models/settings/devices/logs/docs).", "No check run yet — probes every documented REST endpoint (session/models/settings/devices/logs/docs)."),
    ]));
  } else if (state.verify.error) {
    vCard.body.append(el("div", { class: "notice danger" }, [icon("alert", 16), state.verify.error]));
  } else {
    const rows = Object.entries(state.verify.endpoints || {}).map(([label, r]) =>
      el("div", { class: "kv-row" }, [
        el("span", { class: "k" }, [label]),
        el("span", { class: "v" }, [
          badge(r.ok, `${r.status} ✓`, `${r.status} ✗`),
        ]),
      ]));
    vCard.body.append(el("div", { class: "stack tight" }, rows));
  }
  box.append(vCard.box);
  return box;
}

/* ------------------------------ التجميع والتحديث ------------------------------ */

function renderPanel() {
  clear(panel);
  const tab = ({
    status: renderStatus, server: renderServer, models: renderModels,
    settings: renderSettings, session: renderSession, devices: renderDevices,
    logs: renderLogs, verify: renderVerify,
  })[state.activeTab] || renderStatus;
  panel.append(tab());
}

let fastPollTimer = null;

function scheduleFastPoll() {
  clearTimeout(fastPollTimer);
  if (ACTIVE_STATES.has(state.unit?.state)) {
    fastPollTimer = setTimeout(async () => {
      await refreshUnit();
      scheduleFastPoll();
    }, FAST_POLL_MS);
  }
}

async function refreshUnit() {
  const wasRunning = isForgeRunning(state.unit);
  try {
    state.unit = await get("/vcforge/status");
    renderStrip();
    const nowRunning = isForgeRunning(state.unit);
    if (!wasRunning && nowRunning) {
      await loadForgeData();
      renderPanel();
    } else if (state.activeTab === "status" || state.activeTab === "server") {
      renderPanel();
    }
    if (ACTIVE_STATES.has(state.unit?.state)) scheduleFastPoll();
  } catch {
    state.unit = null;
    renderStrip();
  }
}

async function loadForgeData() {
  if (!isForgeRunning(state.unit)) return;
  await Promise.all([
    loadModels(), loadSettings(), loadSession(), loadDevices(), loadLogs(),
  ]).catch(() => { /* بعض النداءات قد تفشل — تُعرض الحالة الفارغة */ });
}

async function loadModels() {
  try { state.models = await get(`${PROXY}/api/models`); } catch { state.models = []; }
}

async function loadSettings() {
  try {
    const res = await proxyFetch("/api/settings");
    state.settings = await res.json();
    state.etag = res.headers.get("etag");
  } catch { state.settings = null; }
}

async function loadSession() {
  try { state.session = await get(`${PROXY}/api/session`); } catch { state.session = null; }
}

async function loadDevices() {
  const [a, c] = await Promise.all([
    get(`${PROXY}/api/devices/audio`).catch(() => null),
    get(`${PROXY}/api/devices/compute`).catch(() => null),
  ]);
  state.devices = { audio: a, compute: c };
}

async function loadLogs() {
  try { state.logs = await proxyFetch("/api/logs").then((r) => r.text()); } catch { state.logs = ""; }
}

function renderStrip() {
  const u = state.unit;
  clear(stripCard.body);
  if (!u) {
    stripCard.body.append(el("div", { class: "notice danger" }, [
      icon("alert", 16), S("تعذّر جلب حالة الوحدة.", "Could not load unit status."),
    ]));
    return;
  }
  const m = u.model || {}, pw = u.pipewire || {};
  const running = isForgeRunning(u);
  stripCard.body.append(
    el("div", { class: "chip-row" }, [
      stateBadge(u.state),
      badge(running, S("خادم: يعمل", "server: UP"), S("خادم: متوقف", "server: down")),
      badge(m.imported, S("نموذج: مُدمج", "model: imported"), S("نموذج: —", "model: —")),
      badge(pw.daemon_running, S("PipeWire: نشِط", "PipeWire: active"), S("PipeWire: متوقف", "PipeWire: down")),
    ]),
    progressBarNode(u, { compact: true }),
    u.error ? el("div", { class: "notice danger", style: "margin-top:8px" }, [icon("alert", 16), u.error]) : null,
    el("div", { class: "row tight", style: "gap:10px;margin-top:6px" }, [
      el("span", { class: "kpi-sub" }, [S("آخر تحديث: ", "updated: "), fmtTime(Date.now())]),
    ]),
  );
}

/* استقصاء دوري لحالة الوحدة — يحدّث الشريط والتبويب النشط */
const stopUnit = liveData("vcforge.unit", null, refreshUnit, POLL_MS);

/* الإقلاع */
(async () => {
  await refreshUnit();
  renderStrip();
  renderPanel();
  if (isForgeRunning(state.unit)) await loadForgeData().then(renderPanel);
})();

window.addEventListener("pagehide", () => {
  clearTimeout(fastPollTimer);
  stopUnit();
}, { once: true });
