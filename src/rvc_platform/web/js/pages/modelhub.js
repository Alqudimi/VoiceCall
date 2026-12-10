/* ============================================================
   modelhub.js — متجر وتنزيل ودمج النماذج الصوتية (MPA)
   ------------------------------------------------------------
   - تنزيل نماذج من مستودعات الحساب (HuggingFace / GitHub)
   - البحث والتصفح في المستودعات العامة (HuggingFace / GitHub) أو أي رابط مباشر
   - الكشف التلقائي عن حزم (.pth / .zip / .onnx + .index) داخل المستودع
   - شريط تقدم حي بالتفاصيل (بايت/سرعة/مرحلة) عبر SSE + استقصاء فوري
   - التركيب والتسجيل والدمج المباشر مع النظام والبث اللحظي (/realtime)
     ومع وحدة VCClient Forge وبث Forge اللحظي (/forgestream)
   ============================================================ */

import { S } from "../core/i18n.js";
import { initShell } from "../core/shell.js";
import { bus, get, post, liveData } from "../core/api.js";
import {
  el, clear, icon, fmtNum, fmtMB, fmtTime, setBusy, loadLocal, saveLocal,
} from "../core/dom.js";
import { toast } from "../core/ui.js";

const root = initShell();

const ACTIVE_JOB_STATES = new Set([
  "queued", "downloading", "extracting", "validating", "assets", "system_integrate", "forge_integrate",
]);

const PHASE_LABELS = {
  queued: () => S("في قائمة الانتظار", "Queued"),
  downloading: () => S("جارٍ التنزيل", "Downloading"),
  extracting: () => S("فك ضغط الأرشيف", "Extracting archive"),
  validating: () => S("فحص وتسجيل النموذج", "Validating & registering"),
  assets: () => S("فحص الأصول المساعدة", "Checking inference assets"),
  system_integrate: () => S("الدمج في النظام والبث اللحظي", "Integrating in System & Realtime"),
  forge_integrate: () => S("الدمج في VCClient Forge (ONNX)", "Integrating in VCClient Forge (ONNX)"),
  done: () => S("اكتمل التركيب والدمج ✓", "Installed & integrated ✓"),
  error: () => S("توقف عند خطأ", "Failed"),
};

const state = {
  status: null,
  accounts: null,
  localModels: [],
  activeTab: loadLocal("ivs_mh_tab", "account") || "account",
  accountProvider: loadLocal("ivs_mh_acc_prov", "huggingface") || "huggingface",
  publicProvider: loadLocal("ivs_mh_pub_prov", "huggingface") || "huggingface",
  accountQuery: "",
  publicQuery: "rvc",
  repos: [],
  reposError: "",
  reposLoading: false,
  inspected: null,
  inspectLoading: false,
  inspectError: "",
  activeJob: null,
  jobs: [],
  showTokenBox: false,
  hfToken: "",
  ghToken: "",
  opts: {
    activate_system: true,
    integrate_forge: true,
    activate_forge: true,
  },
  pollTimer: null,
};

/* ------------------------------ مساعدات العرض ------------------------------ */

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

function loadingLine(txt) {
  return el("div", { class: "loading-line" }, [el("span", { class: "spin" }), txt]);
}

function fmtBytes(bytes) {
  const b = Number(bytes || 0);
  if (!Number.isFinite(b) || b <= 0) return "0 MB";
  if (b < 1024 * 1024) return `${(b / 1024).toFixed(0)} KB`;
  if (b < 1024 ** 3) return `${(b / 1048576).toFixed(1)} MB`;
  return `${(b / (1024 ** 3)).toFixed(2)} GB`;
}

function kvRow(k, v) {
  return el("div", { class: "kv-row" }, [
    el("span", { class: "k" }, [k]),
    el("span", { class: "v" }, [v]),
  ]);
}

/* ------------------------------ رأس الصفحة ------------------------------ */

const refreshAllBtn = el("button", { class: "btn ghost sm", type: "button" }, [
  icon("refresh", 14), S("تحديث الحالة", "Refresh status"),
]);
refreshAllBtn.addEventListener("click", () => refreshAll(true));

root.append(
  el("div", { class: "page-head" }, [
    el("div", { class: "page-head-text" }, [
      el("div", { class: "page-title" }, [
        el("span", { class: "title-ico" }, [icon("download", 22)]),
        S("متجر وتنزيل النماذج", "Model Hub & Installer"),
      ]),
      el("div", { class: "page-sub" }, [
        S(
          "تنزيل نماذج صوتية أخرى من مستودعات حسابك أو المستودعات العامة أو أي رابط مباشر، مع تركيبها ودمجها تلقائيًا في النظام، البث اللحظي، وبث Forge اللحظي مع متابعة حية للتقدم.",
          "Download additional voice models from your account repositories, public repositories, or direct URLs, and install/integrate them cleanly across the System, Realtime Stream, and Forge Stream with live progress.",
        ),
      ]),
    ]),
    el("div", { class: "page-actions" }, [
      refreshAllBtn,
      el("a", { class: "btn ghost sm", href: "/models" }, [icon("layers", 14), S("النماذج المحلية", "Local models")]),
      el("a", { class: "btn ghost sm", href: "/realtime" }, [icon("bolt", 14), S("البث اللحظي", "Realtime")]),
      el("a", { class: "btn ghost sm", href: "/forgestream" }, [icon("flame", 14), S("بث Forge", "Forge Stream")]),
    ]),
  ]),
);

/* ------------------------------ بطاقة حالة الحسابات والتكامل ------------------------------ */

const tokenToggleBtn = el("button", { class: "btn ghost sm", type: "button" }, [
  icon("key", 14), S("توكنات الوصول (اختياري)", "Access tokens (optional)"),
]);
tokenToggleBtn.addEventListener("click", () => {
  state.showTokenBox = !state.showTokenBox;
  renderStatusCard();
});

const statusCard = card("cloud", S("حالة الحسابات والتكامل", "Accounts & Integration Status"), "", tokenToggleBtn);
root.append(statusCard.box);

function renderStatusCard() {
  const b = statusCard.body;
  clear(b);
  const st = state.status;
  const acc = state.accounts;
  if (!st) {
    b.append(loadingLine(S("جارٍ فحص حالة الحسابات والنظام…", "Checking accounts & system status…")));
    return;
  }

  const hfAcc = acc?.huggingface;
  const ghAcc = acc?.github;

  const hfBadge = hfAcc?.authenticated
    ? el("span", { class: "badge ok" }, [`HF: @${hfAcc.username}`])
    : st.hf_token_configured
      ? el("span", { class: "badge info" }, [S("HF: التوكن مضبوط", "HF: token set")])
      : el("span", { class: "badge warn" }, [S("HF: تصفح عام فقط", "HF: public browse only")]);

  const ghBadge = ghAcc?.authenticated
    ? el("span", { class: "badge ok" }, [`GitHub: @${ghAcc.username}`])
    : (ghAcc?.username || st.default_github_user)
      ? el("span", { class: "badge info" }, [`GitHub: @${ghAcc?.username || st.default_github_user}`])
      : el("span", { class: "badge idle" }, [S("GitHub: عام فقط", "GitHub: public only")]);

  const sysBadge = st.system_loaded_model
    ? el("span", { class: "badge ok latin" }, [`${S("النظام/البث", "System/RT")}: ${st.system_loaded_model}`])
    : el("span", { class: "badge idle" }, [S("النظام/البث: بدون نموذج محمّل", "System/RT: none loaded")]);

  const forgeBadge = st.forge_running
    ? el("span", { class: "badge ok" }, [`Forge: ${S("يعمل ✓", "UP ✓")} (${st.forge_models?.length || 0})`])
    : el("span", { class: "badge warn" }, [S("Forge: متوقف (سيُسجّل محليًا)", "Forge: stopped (local install)")]);

  b.append(el("div", { class: "row", style: "flex-wrap:wrap;gap:8px" }, [
    hfBadge, ghBadge, sysBadge, forgeBadge,
  ]));

  if (!st.forge_running) {
    b.append(el("div", { class: "notice info", style: "padding:8px 12px" }, [
      icon("info", 16),
      el("span", { class: "small" }, [
        S("ملاحظة: خادم VCClient Forge متوقف حاليًا. يمكنك تنزيل النماذج وتركيبتها الآن ثم دمجها في Forge بضغطة واحدة من تبويب «النماذج المثبتة» بعد تشغيل Forge.",
          "Note: VCClient Forge server is currently stopped. You can still download & install models now, then integrate into Forge in 1 click after starting Forge."),
      ]),
    ]));
  }

  if (state.showTokenBox) {
    const hfIn = el("input", {
      class: "input ltr", type: "password", dir: "ltr", autocomplete: "off",
      placeholder: S("hf_... (يُستخدم للجلسة الحالية فقط ولا يُحفظ)", "hf_... (session only, never stored)"),
      value: state.hfToken,
    });
    const ghIn = el("input", {
      class: "input ltr", type: "password", dir: "ltr", autocomplete: "off",
      placeholder: S("ghp_... / github_pat_... (للجلسة الحالية فقط)", "ghp_... / github_pat_... (session only)"),
      value: state.ghToken,
    });
    const verifyBtn = el("button", { class: "btn primary sm", type: "button" }, [
      icon("check", 14), S("تطبيق وفحص الحسابات", "Apply & verify"),
    ]);
    verifyBtn.addEventListener("click", async () => {
      state.hfToken = hfIn.value.trim();
      state.ghToken = ghIn.value.trim();
      setBusy(verifyBtn, true, S("جارٍ الفحص…", "Checking…"));
      try {
        state.accounts = await post("/model-hub/accounts", {
          hf_token: state.hfToken || null,
          github_token: state.ghToken || null,
        });
        toast(S("تم فحص الحسابات بنجاح.", "Account verification updated."), "ok");
        renderStatusCard();
        if (state.activeTab === "account") await loadRepos();
      } catch (err) {
        toast(err.message, "error");
      } finally {
        setBusy(verifyBtn, false);
      }
    });

    b.append(
      el("div", { class: "card nested", style: "padding:14px" }, [
        el("div", { class: "form-grid" }, [
          el("div", { class: "field" }, [
            el("label", {}, [S("توكن HuggingFace للجلسة", "Session HuggingFace token")]),
            hfIn,
          ]),
          el("div", { class: "field" }, [
            el("label", {}, [S("توكن GitHub للجلسة", "Session GitHub token")]),
            ghIn,
          ]),
        ]),
        el("div", { class: "row", style: "margin-top:10px" }, [
          verifyBtn,
          el("span", { class: "small muted" }, [
            S("تُستخدم التوكنات المخزنة في متغيرات البيئة تلقائيًا إن وُجدت؛ الحقول هنا فقط إذا أردت إضافة توكن مؤقت.",
              "Environment tokens are used automatically when configured; use these fields only for temporary overrides."),
          ]),
        ]),
      ]),
    );
  }
}

/* ------------------------------ بطاقة التقدم الحي ------------------------------ */

const progressHost = el("div", { class: "stack" });
root.append(progressHost);

const STEPS_ORDER = [
  { key: "downloading", ar: "١. التنزيل", en: "1. Download" },
  { key: "validating", ar: "٢. الفحص والتسجيل", en: "2. Validate & Register" },
  { key: "system_integrate", ar: "٣. النظام والبث اللحظي", en: "3. System & Realtime" },
  { key: "forge_integrate", ar: "٤. دمج Forge", en: "4. Forge (ONNX)" },
];

function stepReached(jobState, targetKey) {
  const rank = {
    queued: 0, downloading: 1, extracting: 1.5, validating: 2, assets: 2.5,
    system_integrate: 3, forge_integrate: 4, done: 5, error: -1,
  };
  const r = rank[jobState] ?? 0;
  const tr = rank[targetKey] ?? 0;
  return r >= tr;
}

function renderProgressCard() {
  clear(progressHost);
  const job = state.activeJob;
  if (!job) return;

  const isRunning = ACTIVE_JOB_STATES.has(job.state);
  const pct = Math.max(0, Math.min(100, Number(job.percent ?? Math.round((job.progress || 0) * 100))));
  const fillCls = job.state === "done" ? "ok" : job.state === "error" ? "warn" : "";
  const phaseTitle = PHASE_LABELS[job.state]?.() || job.state;

  const box = card(
    isRunning ? "bolt" : job.state === "done" ? "check" : "alert",
    S(`التقدم الحي: ${job.model_name}`, `Live Progress: ${job.model_name}`),
    phaseTitle,
    el("span", { class: `badge ${job.state === "done" ? "ok" : job.state === "error" ? "bad" : "info dot"} latin` }, [
      `${pct}%`,
    ]),
  );

  const bytesLine = job.total_bytes > 0 && job.state === "downloading"
    ? `${fmtBytes(job.received_bytes)} / ${fmtBytes(job.total_bytes)}${job.speed_bps > 0 ? ` · ${fmtBytes(job.speed_bps)}/s` : ""}`
    : job.current_file || "";

  box.body.append(
    el("div", { class: "progress-label" }, [
      el("span", {}, [job.phase || phaseTitle]),
      el("span", { class: "latin" }, [`${pct}%${bytesLine ? ` · ${bytesLine}` : ""}`]),
    ]),
    el("div", { class: "progress", style: "height:10px" }, [
      el("div", { class: `fill ${fillCls}`, style: `width:${pct}%` }),
    ]),
    el("div", { class: "row", style: "flex-wrap:wrap;gap:6px;margin-top:4px" }, STEPS_ORDER.map((s) => {
      const done = job.state === "done" || stepReached(job.state, s.key);
      const current = job.state === s.key || (s.key === "downloading" && job.state === "extracting") || (s.key === "validating" && job.state === "assets");
      const cls = current && isRunning ? "info dot" : done ? "ok" : "idle";
      return el("span", { class: `badge ${cls}` }, [S(s.ar, s.en)]);
    })),
  );

  if (job.state === "error" && job.error) {
    box.body.append(el("div", { class: "notice danger" }, [
      icon("alert", 16), el("span", { class: "small" }, [job.error]),
    ]));
  }

  if (job.state === "done" && job.result) {
    const r = job.result;
    const f = r.forge || {};
    const details = [];
    if (r.registered) details.push(S("سُجّل في المشروع ✓", "Registered in project ✓"));
    if (r.system_loaded) details.push(S("فُعّل في النظام والبث اللحظي ✓", "Loaded in System & Realtime ✓"));
    if (f.imported) details.push(S(`دُمج في Forge (${f.model_id}) ✓`, `Imported in Forge (${f.model_id}) ✓`));
    else if (f.message) details.push(f.message);

    box.body.append(
      el("div", { class: "notice ok" }, [
        icon("check", 16),
        el("div", { class: "stack tight" }, [
          el("div", { class: "small bold" }, [details.join(" · ") || S("اكتملت العملية بنجاح", "Completed successfully")]),
          el("div", { class: "row tight", style: "flex-wrap:wrap" }, [
            el("a", { class: "btn primary sm", href: "/realtime" }, [icon("bolt", 14), S("تشغيل بالبث اللحظي", "Open Realtime")]),
            el("a", { class: "btn primary sm", href: "/forgestream" }, [icon("flame", 14), S("تشغيل ببث Forge اللحظي", "Open Forge Stream")]),
            el("a", { class: "btn ghost sm", href: "/convert" }, [icon("wave", 14), S("تحويل ملف", "Convert audio")]),
            el("a", { class: "btn ghost sm", href: "/models" }, [icon("layers", 14), S("إدارة النماذج", "Manage models")]),
          ]),
        ]),
      ]),
    );
  }

  progressHost.append(box.box);
}

/* ------------------------------ شريط التبويبات ------------------------------ */

const TABS = [
  { id: "account", ico: "key", label: () => S("مستودعات حسابي", "My Account Repos") },
  { id: "public", ico: "globe", label: () => S("المستودعات العامة", "Public Repos") },
  { id: "url", ico: "download", label: () => S("رابط مباشر", "Direct URL") },
  { id: "installed", ico: "layers", label: () => S("النماذج المثبتة والدمج", "Installed & Integration") },
];

const tabRow = el("div", { class: "tabs-strip", role: "tablist" });
for (const tab of TABS) {
  const btn = el("button", {
    class: `tab-btn${tab.id === state.activeTab ? " on" : ""}`,
    type: "button",
    role: "tab",
    dataset: { tab: tab.id },
  }, [icon(tab.ico, 15), " ", tab.label()]);
  btn.addEventListener("click", async () => {
    state.activeTab = tab.id;
    saveLocal("ivs_mh_tab", tab.id);
    updateTabStrip();
    renderPanel();
    if (tab.id === "account" || tab.id === "public") {
      await loadRepos();
    } else if (tab.id === "installed") {
      await refreshLocalAndForge();
    }
  });
  tabRow.append(btn);
}
root.append(tabRow);

function updateTabStrip() {
  for (const b of Array.from(tabRow.children)) {
    b.classList.toggle("on", b.dataset.tab === state.activeTab);
  }
}

const panel = el("div", { class: "stack" });
root.append(panel);

const jobsCardHost = el("div", { class: "stack" });
root.append(jobsCardHost);

/* ------------------------------ منطق التصفح والفحص والتثبيت ------------------------------ */

async function loadRepos() {
  const isAccount = state.activeTab === "account";
  const prov = isAccount ? state.accountProvider : state.publicProvider;
  const source = `${prov === "github" ? "github" : "hf"}_${isAccount ? "account" : "public"}`;
  const query = isAccount ? state.accountQuery : state.publicQuery;

  state.reposLoading = true;
  state.reposError = "";
  renderPanel();
  try {
    const res = await post("/model-hub/repos", {
      source,
      query,
      limit: 25,
      hf_token: state.hfToken || null,
      github_token: state.ghToken || null,
    });
    if (res.ok === false) {
      state.repos = [];
      state.reposError = res.error || S("تعذّر جلب المستودعات.", "Failed to load repositories.");
    } else {
      state.repos = Array.isArray(res.repos) ? res.repos : [];
    }
  } catch (err) {
    state.repos = [];
    state.reposError = err.message;
  } finally {
    state.reposLoading = false;
    renderPanel();
  }
}

async function inspectRepository(provider, repoId, repoType = "model") {
  state.inspectLoading = true;
  state.inspectError = "";
  state.inspected = null;
  renderPanel();
  try {
    const res = await post("/model-hub/inspect", {
      provider,
      repo_id: repoId,
      repo_type: repoType,
      hf_token: state.hfToken || null,
      github_token: state.ghToken || null,
    });
    if (res.ok === false) {
      state.inspectError = res.error || S("تعذّر فحص المستودع.", "Failed to inspect repo.");
    } else {
      state.inspected = res;
    }
  } catch (err) {
    state.inspectError = err.message;
  } finally {
    state.inspectLoading = false;
    renderPanel();
  }
}

async function launchInstall(payload, btn = null) {
  if (btn) setBusy(btn, true, S("جارٍ البدء…", "Starting…"));
  try {
    const res = await post("/model-hub/install", payload);
    if (!res.started) {
      toast(res.message || S("توجد مهمة نشطة بالفعل.", "A job is already running."), "warn");
      if (res.active_job) {
        state.activeJob = res.active_job;
        renderProgressCard();
        ensurePolling();
      }
      return;
    }
    state.activeJob = res.job;
    renderProgressCard();
    ensurePolling();
    toast(S(`بدأ تنزيل ودمج "${res.job.model_name}" — تابع التقدم الحي بالأسفل.`, `Started installing "${res.job.model_name}" — live progress updated below.`), "ok");
  } catch (err) {
    toast(err.message, "error", 9000);
  } finally {
    if (btn) setBusy(btn, false);
  }
}

async function launchIntegrateExisting(modelName, btn = null) {
  if (btn) setBusy(btn, true, S("جارٍ الدمج…", "Integrating…"));
  try {
    const res = await post("/model-hub/integrate", {
      model_name: modelName,
      activate_system: state.opts.activate_system,
      integrate_forge: state.opts.integrate_forge,
      activate_forge: state.opts.activate_forge,
    });
    if (!res.started) {
      toast(res.message || S("توجد مهمة نشطة بالفعل.", "A job is already running."), "warn");
      return;
    }
    state.activeJob = res.job;
    renderProgressCard();
    ensurePolling();
    toast(S(`بدأ دمج "${modelName}" مع النظام و Forge.`, `Started integrating "${modelName}" with System & Forge.`), "ok");
  } catch (err) {
    toast(err.message, "error");
  } finally {
    if (btn) setBusy(btn, false);
  }
}

/* ------------------------------ بناء خيارات التكامل ------------------------------ */

function integrationOptionsNode() {
  const mkChk = (key, label) => {
    const inp = el("input", { type: "checkbox", checked: state.opts[key] });
    inp.addEventListener("change", () => {
      state.opts[key] = inp.checked;
      if (key === "integrate_forge" && !inp.checked) state.opts.activate_forge = false;
    });
    return el("label", { class: "check" }, [inp, " ", label]);
  };

  return el("div", { class: "row", style: "flex-wrap:wrap;gap:14px" }, [
    mkChk("activate_system", S("تفعيل في النظام والبث اللحظي (/realtime)", "Activate in System & Realtime (/realtime)")),
    mkChk("integrate_forge", S("دمج في VCClient Forge (تحويل ONNX)", "Import into VCClient Forge (ONNX)")),
    mkChk("activate_forge", S("تعيين كافتراضي في بث Forge اللحظي (/forgestream)", "Set default in Forge Stream (/forgestream)")),
  ]);
}

/* ------------------------------ لوحة المستودع المفحوص ------------------------------ */

function renderInspectedCard() {
  if (state.inspectLoading) {
    const box = card("search", S("فحص محتويات المستودع", "Inspecting Repository"));
    box.body.append(loadingLine(S("جارٍ قراءة الملفات والإصدارات داخل المستودع…", "Reading files & releases inside repository…")));
    return box.box;
  }
  if (state.inspectError) {
    return el("div", { class: "notice danger" }, [icon("alert", 16), state.inspectError]);
  }
  const insp = state.inspected;
  if (!insp) return null;

  const box = card(
    "box",
    S(`محتويات المستودع: ${insp.repo_id}`, `Repository Contents: ${insp.repo_id}`),
    insp.provider === "huggingface" ? "HuggingFace" : "GitHub",
    el("button", {
      class: "btn ghost sm", type: "button",
      onclick: () => { state.inspected = null; renderPanel(); },
    }, [icon("x", 13), S("إغلاق", "Close")]),
  );

  box.body.append(integrationOptionsNode());

  const bundles = insp.bundles || [];
  if (!bundles.length) {
    box.body.append(el("div", { class: "notice warn" }, [
      icon("alert", 16),
      S("لم يُعثر على ملفات .pth أو .zip أو .onnx داخل هذا المستودع (أو قد تكون داخل إصدارات أخرى أو مستودع فرعي).",
        "No .pth, .zip, or .onnx model files were found in this repository."),
    ]));
    return box.box;
  }

  for (const b of bundles) {
    const nameIn = el("input", {
      class: "input sm ltr", type: "text", dir: "ltr",
      value: b.suggested_name,
      style: "max-width:220px",
      "aria-label": S("اسم النموذج المحلي", "Local model name"),
    });

    const installBtn = el("button", { class: "btn primary sm", type: "button" }, [
      icon("download", 14), S("تنزيل وتركيب ودمج", "Download, install & integrate"),
    ]);
    installBtn.addEventListener("click", () => {
      launchInstall({
        model_url: b.model_url,
        index_url: b.index_url || null,
        model_name: nameIn.value.trim() || b.suggested_name,
        provider: insp.provider,
        repo_id: insp.repo_id,
        token: (insp.provider === "huggingface" ? state.hfToken : state.ghToken) || null,
        activate_system: state.opts.activate_system,
        integrate_forge: state.opts.integrate_forge,
        activate_forge: state.opts.activate_forge,
      }, installBtn);
    });

    const badges = [
      el("span", { class: "badge info latin" }, [b.kind === "archive" ? "ZIP" : b.kind === "onnx" ? "ONNX" : ".PTH"]),
      b.model_size_bytes ? el("span", { class: "badge idle latin" }, [fmtBytes(b.model_size_bytes)]) : null,
      b.index_name
        ? el("span", { class: "badge ok" }, [S(`+ فهرس (${b.index_name})`, `+ index (${b.index_name})`)])
        : b.kind === "archive"
          ? el("span", { class: "badge info" }, [S("يفك الضغط تلقائيًا", "Auto-extracts .index")])
          : el("span", { class: "badge idle" }, [S("بدون ملف فهرس", "No .index paired")]),
      b.is_training_ckpt ? el("span", { class: "badge warn" }, [S("نقطة تدريب", "Training ckpt")]) : null,
    ].filter(Boolean);

    box.body.append(el("div", { class: "card nested", style: "padding:12px 14px" }, [
      el("div", { class: "row between", style: "flex-wrap:wrap;gap:10px" }, [
        el("div", { class: "stack tight", style: "min-width:200px;flex:1" }, [
          el("div", { class: "latin bold", style: "word-break:break-all" }, [b.model_path]),
          el("div", { class: "row tight", style: "flex-wrap:wrap" }, badges),
        ]),
        el("div", { class: "row tight", style: "flex-wrap:wrap" }, [
          nameIn,
          installBtn,
        ]),
      ]),
    ]));
  }

  /* اختيار يدوي لأي ملف .pth/.zip/.onnx + .index داخل المستودع */
  const modelCandidates = (insp.files || []).filter((f) => ["model", "archive", "onnx"].includes(f.kind));
  const indexCandidates = (insp.files || []).filter((f) => f.kind === "index");
  if (modelCandidates.length > 1 || indexCandidates.length > 1) {
    const modSel = el("select", { class: "select" }, modelCandidates.map((f) =>
      el("option", { value: f.url }, [`${f.path}${f.size_bytes ? ` (${fmtBytes(f.size_bytes)})` : ""}`])));
    const idxSel = el("select", { class: "select" }, [
      el("option", { value: "" }, [S("— بدون فهرس —", "— No index —")]),
      ...indexCandidates.map((f) => el("option", { value: f.url }, [`${f.path}${f.size_bytes ? ` (${fmtBytes(f.size_bytes)})` : ""}`])),
    ]);
    const manualName = el("input", {
      class: "input ltr", type: "text", dir: "ltr",
      placeholder: S("اسم النموذج المحلي", "Local model name"),
      value: bundles[0]?.suggested_name || "",
    });
    const manualBtn = el("button", { class: "btn outline sm", type: "button" }, [
      icon("download", 14), S("تثبيت الاختيار اليدوي", "Install manual selection"),
    ]);
    manualBtn.addEventListener("click", () => {
      launchInstall({
        model_url: modSel.value,
        index_url: idxSel.value || null,
        model_name: manualName.value.trim(),
        provider: insp.provider,
        repo_id: insp.repo_id,
        token: (insp.provider === "huggingface" ? state.hfToken : state.ghToken) || null,
        activate_system: state.opts.activate_system,
        integrate_forge: state.opts.integrate_forge,
        activate_forge: state.opts.activate_forge,
      }, manualBtn);
    });

    const details = el("details", {}, [
      el("summary", { class: "small bold", style: "cursor:pointer" }, [
        S("اختيار يدوي مخصص للملفات (.pth + .index)", "Manual file & index pairing"),
      ]),
      el("div", { class: "form-grid", style: "margin-top:10px" }, [
        el("div", { class: "field" }, [el("label", {}, [S("ملف النموذج / الأرشيف", "Model / archive file")]), modSel]),
        el("div", { class: "field" }, [el("label", {}, [S("ملف الفهرس (.index)", "Index file (.index)")]), idxSel]),
        el("div", { class: "field" }, [el("label", {}, [S("الاسم المحلي", "Local name")]), manualName]),
      ]),
      el("div", { class: "row", style: "margin-top:10px" }, [manualBtn]),
    ]);
    box.body.append(details);
  }

  return box.box;
}

/* ------------------------------ تبويب: مستودعات الحساب أو العامة ------------------------------ */

function renderRepoBrowser(isAccount) {
  const box = el("div", { class: "stack" });
  const currentProv = isAccount ? state.accountProvider : state.publicProvider;

  const hfSwitch = el("button", {
    class: `btn sm ${currentProv === "huggingface" ? "primary" : "outline"}`, type: "button",
    onclick: async () => {
      if (isAccount) { state.accountProvider = "huggingface"; saveLocal("ivs_mh_acc_prov", "huggingface"); }
      else { state.publicProvider = "huggingface"; saveLocal("ivs_mh_pub_prov", "huggingface"); }
      state.inspected = null;
      await loadRepos();
    },
  }, [icon("cloud", 14), "HuggingFace"]);

  const ghSwitch = el("button", {
    class: `btn sm ${currentProv === "github" ? "primary" : "outline"}`, type: "button",
    onclick: async () => {
      if (isAccount) { state.accountProvider = "github"; saveLocal("ivs_mh_acc_prov", "github"); }
      else { state.publicProvider = "github"; saveLocal("ivs_mh_pub_prov", "github"); }
      state.inspected = null;
      await loadRepos();
    },
  }, [icon("code", 14), "GitHub"]);

  const searchIn = el("input", {
    class: "input",
    type: "text",
    value: isAccount ? state.accountQuery : state.publicQuery,
    placeholder: isAccount
      ? S("تصفية مستودعات حسابي…", "Filter my repositories…")
      : S("ابحث عن نماذج أو مستودعات (مثال: rvc arabic, singer)...", "Search public repos (e.g. rvc arabic, v2)…"),
    style: "flex:1;min-width:200px",
  });
  searchIn.addEventListener("input", () => {
    if (isAccount) state.accountQuery = searchIn.value;
    else state.publicQuery = searchIn.value;
  });
  searchIn.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") loadRepos();
  });

  const searchBtn = el("button", { class: "btn primary sm", type: "button" }, [
    icon("search", 14), isAccount ? S("تحديث القائمة", "Refresh list") : S("بحث", "Search"),
  ]);
  searchBtn.addEventListener("click", () => loadRepos());

  const browserCard = card(
    isAccount ? "key" : "globe",
    isAccount ? S("مستودعات حسابي", "My Account Repositories") : S("المستودعات العامة", "Public Repositories"),
    currentProv === "huggingface" ? "HuggingFace" : "GitHub",
    el("div", { class: "row tight" }, [hfSwitch, ghSwitch]),
  );

  browserCard.body.append(el("div", { class: "row", style: "flex-wrap:wrap;gap:8px" }, [searchIn, searchBtn]));

  if (!isAccount && Array.isArray(state.status?.shortcuts)) {
    const chips = state.status.shortcuts.map((sc) => {
      const btn = el("button", {
        class: "btn ghost xs", type: "button",
        onclick: async () => {
          state.publicProvider = sc.provider;
          state.publicQuery = sc.query;
          saveLocal("ivs_mh_pub_prov", sc.provider);
          await loadRepos();
        },
      }, [S(sc.label_ar, sc.label_en)]);
      return btn;
    });
    browserCard.body.append(el("div", { class: "row tight", style: "flex-wrap:wrap;gap:6px" }, chips));
  }

  /* فتح مستودع محدد مباشرة owner/repo أو رابط */
  const directRepoIn = el("input", {
    class: "input ltr", type: "text", dir: "ltr",
    placeholder: currentProv === "huggingface"
      ? "owner/repo أو https://huggingface.co/owner/repo"
      : "owner/repo أو https://github.com/owner/repo",
    value: !isAccount && currentProv === "huggingface" ? (state.status?.default_hf_repo || "") : "",
    style: "flex:1;min-width:220px",
  });
  const inspectDirectBtn = el("button", { class: "btn outline sm", type: "button" }, [
    icon("eye", 14), S("فحص المستودع وعرض النماذج", "Inspect repo & show models"),
  ]);
  inspectDirectBtn.addEventListener("click", () => {
    const val = directRepoIn.value.trim();
    if (!val) {
      toast(S("أدخل معرّف المستودع بصيغة owner/repo أو رابط المستودع.", "Enter owner/repo or repository URL."), "warn");
      return;
    }
    inspectRepository(currentProv, val);
  });
  browserCard.body.append(el("div", { class: "row", style: "flex-wrap:wrap;gap:8px" }, [directRepoIn, inspectDirectBtn]));

  /* عرض قائمة المستودعات */
  if (state.reposLoading) {
    browserCard.body.append(loadingLine(S("جارٍ جلب قائمة المستودعات…", "Fetching repositories…")));
  } else if (state.reposError) {
    browserCard.body.append(el("div", { class: "notice warn" }, [icon("alert", 16), state.reposError]));
  } else if (!state.repos.length) {
    browserCard.body.append(el("div", { class: "empty-state", style: "padding:18px" }, [
      icon("cloud", 26),
      el("div", { class: "es-title" }, [S("لا توجد مستودعات مطابقة", "No matching repositories")]),
      el("div", { class: "es-hint" }, [
        isAccount
          ? S("تأكد من ضبط التوكن أو غيّر بين HuggingFace و GitHub من الزر أعلاه.", "Verify your token or switch between HuggingFace and GitHub above.")
          : S("جرّب كلمة بحث أخرى أو أدخل معرّف مستودع مباشرة.", "Try a different search query or inspect an owner/repo directly."),
      ]),
    ]));
  } else {
    const grid = el("div", { class: "form-grid" });
    for (const r of state.repos) {
      const openBtn = el("button", { class: "btn primary sm", type: "button" }, [
        icon("eye", 14), S("عرض النماذج", "Browse models"),
      ]);
      openBtn.addEventListener("click", () => inspectRepository(r.provider, r.id));

      const metaBadges = [
        r.private ? el("span", { class: "badge warn" }, [S("خاص", "Private")]) : el("span", { class: "badge ok" }, [S("عام", "Public")]),
        r.downloads ? el("span", { class: "badge idle latin" }, [`↓ ${fmtNum(r.downloads, 0)}`]) : null,
        r.stars ? el("span", { class: "badge idle latin" }, [`★ ${fmtNum(r.stars, 0)}`]) : null,
      ].filter(Boolean);

      grid.append(el("div", { class: "card nested", style: "padding:12px" }, [
        el("div", { class: "row between", style: "align-items:flex-start;gap:8px" }, [
          el("div", { class: "stack tight", style: "min-width:0;flex:1" }, [
            el("a", {
              href: r.url, target: "_blank", rel: "noopener",
              class: "latin bold", style: "word-break:break-all;color:var(--primary)",
            }, [r.id]),
            r.description ? el("div", { class: "small muted" }, [r.description]) : null,
            el("div", { class: "row tight", style: "flex-wrap:wrap" }, metaBadges),
          ]),
          openBtn,
        ]),
      ]));
    }
    browserCard.body.append(grid);
  }

  box.append(browserCard.box);
  const inspCard = renderInspectedCard();
  if (inspCard) box.append(inspCard);
  return box;
}

/* ------------------------------ تبويب: رابط مباشر ------------------------------ */

function renderDirectUrl() {
  const c = card("download", S("تثبيت من رابط مباشر (.pth / .zip / .onnx)", "Install from Direct URL (.pth / .zip / .onnx)"));

  const urlIn = el("input", {
    class: "input ltr", type: "url", dir: "ltr",
    placeholder: "https://huggingface.co/.../resolve/main/model.pth (or .zip / .onnx)",
  });
  const idxIn = el("input", {
    class: "input ltr", type: "url", dir: "ltr",
    placeholder: "https://.../added.index (اختياري — إذا كان ملف .zip يُستخرج تلقائيًا)",
  });
  const nameIn = el("input", {
    class: "input ltr", type: "text", dir: "ltr",
    placeholder: "my_voice_model",
  });
  const tokIn = el("input", {
    class: "input ltr", type: "password", dir: "ltr", autocomplete: "off",
    placeholder: S("توكن اختياري للروابط الخاصة فقط", "Optional bearer token for private links"),
  });

  const goBtn = el("button", { class: "btn primary", type: "button" }, [
    icon("download", 15), S("تنزيل وتركيب ودمج النموذج", "Download, install & integrate model"),
  ]);
  goBtn.addEventListener("click", () => {
    const modelUrl = urlIn.value.trim();
    if (!modelUrl) {
      toast(S("أدخل رابط النموذج أولًا.", "Enter model URL first."), "warn");
      return;
    }
    launchInstall({
      model_url: modelUrl,
      index_url: idxIn.value.trim() || null,
      model_name: nameIn.value.trim(),
      provider: "url",
      token: tokIn.value.trim() || null,
      activate_system: state.opts.activate_system,
      integrate_forge: state.opts.integrate_forge,
      activate_forge: state.opts.activate_forge,
    }, goBtn);
  });

  c.body.append(
    el("div", { class: "form-grid" }, [
      el("div", { class: "field" }, [el("label", {}, [S("رابط النموذج (.pth أو .zip أو .onnx)", "Model / ZIP URL")]), urlIn]),
      el("div", { class: "field" }, [el("label", {}, [S("رابط الفهرس (.index — اختياري)", "Index URL (.index — optional)")]), idxIn]),
      el("div", { class: "field" }, [el("label", {}, [S("اسم النموذج المحلي", "Local model name")]), nameIn]),
      el("div", { class: "field" }, [el("label", {}, [S("توكن وصول (اختياري)", "Access token (optional)")]), tokIn]),
    ]),
    integrationOptionsNode(),
    el("div", { class: "row" }, [goBtn]),
  );
  return c.box;
}

/* ------------------------------ تبويب: النماذج المثبتة والدمج ------------------------------ */

function renderInstalledTab() {
  const c = card("layers", S("النماذج المثبتة وحالة الدمج", "Installed Models & Cross-Engine Integration"));
  c.body.append(integrationOptionsNode());

  const models = state.localModels || [];
  const forgeModels = state.status?.forge_models || [];
  const sysLoaded = state.status?.system_loaded_model;
  const forgeDefaultId = state.status?.forge_default_model_id;

  if (!models.length) {
    c.body.append(el("div", { class: "empty-state" }, [
      icon("layers", 26),
      el("div", { class: "es-title" }, [S("لا توجد نماذج محلية بعد", "No local models yet")]),
      el("div", { class: "es-hint" }, [S("نزّل نموذجًا من مستودعات حسابك أو المستودعات العامة أعلاه.", "Download a model from your account or public repos above.")]),
    ]));
    return c.box;
  }

  const tbody = el("tbody", {}, models.map((m) => {
    const inForge = forgeModels.find((fm) => fm.name === m.name);
    const isSysActive = sysLoaded === m.name;
    const isForgeActive = inForge && inForge.id === forgeDefaultId;

    const integrateBtn = el("button", { class: "btn primary xs", type: "button" }, [
      icon("bolt", 13), S("تفعيل ودمج في النظام و Forge", "Activate & Integrate (System + Forge)"),
    ]);
    integrateBtn.addEventListener("click", () => launchIntegrateExisting(m.name, integrateBtn));

    return el("tr", {}, [
      el("td", { class: "latin bold" }, [m.name]),
      el("td", { class: "num" }, [`${fmtNum((m.sample_rate || 0) / 1000, 1)} kHz · ${m.version || "—"}`]),
      el("td", {}, [
        m.index_path ? el("span", { class: "badge ok" }, [S("مرفق", "Attached")]) : el("span", { class: "badge idle" }, [S("بدون", "None")]),
      ]),
      el("td", {}, [
        isSysActive
          ? el("span", { class: "badge ok" }, [S("نشط في النظام/البث ✓", "Active System/RT ✓")])
          : el("span", { class: "badge idle" }, [S("جاهز للتحميل", "Ready")]),
      ]),
      el("td", {}, [
        isForgeActive
          ? el("span", { class: "badge ok" }, [S("افتراضي في Forge ✓", "Forge Default ✓")])
          : inForge
            ? el("span", { class: "badge info" }, [S("مدمج في Forge", "In Forge")])
            : el("span", { class: "badge warn" }, [S("غير مدمج في Forge", "Not in Forge")]),
      ]),
      el("td", {}, [integrateBtn]),
    ]);
  }));

  c.body.append(el("div", { class: "table-wrap" }, [
    el("table", { class: "tbl" }, [
      el("thead", {}, [el("tr", {}, [
        el("th", {}, [S("النموذج", "Model")]),
        el("th", {}, [S("المواصفات", "Specs")]),
        el("th", {}, [S("الفهرس", "Index")]),
        el("th", {}, [S("النظام والبث اللحظي", "System & Realtime")]),
        el("th", {}, [S("VCClient Forge", "VCClient Forge")]),
        el("th", {}, [S("إجراء", "Action")]),
      ])]),
      tbody,
    ]),
  ]));

  return c.box;
}

/* ------------------------------ سجل المهام الأخيرة ------------------------------ */

function renderJobsHistory() {
  clear(jobsCardHost);
  const jobs = state.jobs || [];
  if (!jobs.length) return;

  const c = card("history", S("سجل عمليات التنزيل والدمج", "Recent Download & Integration Jobs"));
  const tbody = el("tbody", {}, jobs.slice(0, 8).map((j) => el("tr", {}, [
    el("td", { class: "latin" }, [j.model_name]),
    el("td", { class: "latin small" }, [j.repo_id || j.provider || "—"]),
    el("td", {}, [
      el("span", { class: `badge ${j.state === "done" ? "ok" : j.state === "error" ? "bad" : "info"}` }, [
        PHASE_LABELS[j.state]?.() || j.state,
      ]),
    ]),
    el("td", { class: "latin num" }, [`${j.percent ?? 0}%`]),
    el("td", { class: "small muted" }, [j.created_at ? fmtTime(j.created_at) : "—"]),
  ])));
  c.body.append(el("div", { class: "table-wrap" }, [
    el("table", { class: "tbl" }, [
      el("thead", {}, [el("tr", {}, [
        el("th", {}, [S("النموذج", "Model")]),
        el("th", {}, [S("المصدر", "Source")]),
        el("th", {}, [S("الحالة", "State")]),
        el("th", {}, [S("التقدم", "Progress")]),
        el("th", {}, [S("الوقت", "Time")]),
      ])]),
      tbody,
    ]),
  ]));
  jobsCardHost.append(c.box);
}

/* ------------------------------ العرض الرئيسي والاستقصاء الحي ------------------------------ */

function renderPanel() {
  clear(panel);
  if (state.activeTab === "account") panel.append(renderRepoBrowser(true));
  else if (state.activeTab === "public") panel.append(renderRepoBrowser(false));
  else if (state.activeTab === "url") panel.append(renderDirectUrl());
  else panel.append(renderInstalledTab());
}

function ensurePolling() {
  const running = state.activeJob && ACTIVE_JOB_STATES.has(state.activeJob.state);
  if (running && !state.pollTimer) {
    state.pollTimer = setInterval(async () => {
      try {
        const res = await get("/model-hub/jobs");
        state.jobs = res.jobs || [];
        if (res.active_job) {
          state.activeJob = res.active_job;
        } else if (state.activeJob) {
          const updated = state.jobs.find((j) => j.id === state.activeJob.id);
          if (updated) state.activeJob = updated;
        }
        renderProgressCard();
        renderJobsHistory();
        if (!state.activeJob || !ACTIVE_JOB_STATES.has(state.activeJob.state)) {
          clearInterval(state.pollTimer);
          state.pollTimer = null;
          await refreshAll(false);
        }
      } catch { /* retry next tick */ }
    }, 650);
  } else if (!running && state.pollTimer) {
    clearInterval(state.pollTimer);
    state.pollTimer = null;
  }
}

async function refreshLocalAndForge() {
  const [stRes, modRes] = await Promise.allSettled([
    get("/model-hub/status"),
    get("/models"),
  ]);
  if (stRes.status === "fulfilled" && stRes.value) {
    state.status = stRes.value;
    state.jobs = stRes.value.jobs || [];
    if (stRes.value.active_job) state.activeJob = stRes.value.active_job;
  }
  if (modRes.status === "fulfilled" && Array.isArray(modRes.value)) {
    state.localModels = modRes.value;
  }
  renderStatusCard();
  renderProgressCard();
  renderJobsHistory();
  if (state.activeTab === "installed") renderPanel();
}

async function refreshAll(reloadRepos = false) {
  const [stRes, accRes, modRes] = await Promise.allSettled([
    get("/model-hub/status"),
    post("/model-hub/accounts", {
      hf_token: state.hfToken || null,
      github_token: state.ghToken || null,
    }),
    get("/models"),
  ]);
  if (stRes.status === "fulfilled" && stRes.value) {
    state.status = stRes.value;
    state.jobs = stRes.value.jobs || [];
    if (stRes.value.active_job) state.activeJob = stRes.value.active_job;
    else if (!state.activeJob && state.jobs.length && (Date.now() / 1000 - state.jobs[0].created_at) < 300) {
      state.activeJob = state.jobs[0];
    }
  }
  if (accRes.status === "fulfilled" && accRes.value) {
    state.accounts = accRes.value;
  }
  if (modRes.status === "fulfilled" && Array.isArray(modRes.value)) {
    state.localModels = modRes.value;
  }
  renderStatusCard();
  renderProgressCard();
  renderJobsHistory();
  renderPanel();
  ensurePolling();
  if (reloadRepos && (state.activeTab === "account" || state.activeTab === "public")) {
    await loadRepos();
  }
}

/* بث حي عبر SSE */
const stopHubStream = liveData("modelhub.job", (job) => {
  if (!job || !job.id) return;
  state.activeJob = job;
  const idx = state.jobs.findIndex((x) => x.id === job.id);
  if (idx >= 0) state.jobs[idx] = job;
  else state.jobs.unshift(job);
  renderProgressCard();
  renderJobsHistory();
  if (!ACTIVE_JOB_STATES.has(job.state)) {
    ensurePolling();
    refreshLocalAndForge();
  }
}, null, 3000);

const offModelsUpdated = bus.on("models.updated", () => {
  refreshLocalAndForge();
});

window.addEventListener("pagehide", () => {
  stopHubStream();
  offModelsUpdated();
  if (state.pollTimer) { clearInterval(state.pollTimer); state.pollTimer = null; }
}, { once: true });

await refreshAll(true);
