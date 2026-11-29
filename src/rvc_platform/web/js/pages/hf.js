/* ============================================================
   hf.js — صفحة وحدة HuggingFace (MPA)
   ------------------------------------------------------------
   - جرد الأصول القابلة للنشر (نماذج/بيانات/توثيق/أمثلة/إعدادات)
   - رفع ذرّي إلى HuggingFace مع محاكاة مسبقة (dry-run)
   - مزامنة عكسية (سحب) مع تسجيل النماذج وفك البيانات
   - توليد بطاقات النماذج والبيانات وبطاقة المشروع
   - أدلة البيئات الخمس (Colab/Kaggle/Ubuntu/Windows/macOS)
   - سجل مهام حي عبر SSE (hf.unit.job) مع استقصاء احتياطي
   ============================================================ */

import { S } from "../core/i18n.js";
import { initShell } from "../core/shell.js";
import { get, post, liveData } from "../core/api.js";
import {
  el, clear, icon, fmtMB, fmtTime, copyText, setBusy,
} from "../core/dom.js";
import { toast, confirmDialog } from "../core/ui.js";

const root = initShell();

/* ------------------------------ ثوابت ------------------------------ */

const CATS = ["models", "datasets", "docs", "examples", "configs"];
const CAT_LABELS = () => ({
  models: S("النماذج", "Models"),
  datasets: S("مجموعات البيانات", "Datasets"),
  docs: S("التوثيقات", "Docs"),
  examples: S("الأمثلة", "Examples"),
  configs: S("الإعدادات", "Configs"),
});
const CAT_ICONS = { models: "layers", datasets: "db", docs: "book", examples: "play", configs: "settings" };

const REPO_RE = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;

const state = {
  status: null,
  scan: null,
  adapters: [],
  guideCache: {},
  activeTab: "assets",
  targets: new Set(CATS),
  pushRepo: "",
  pushOpts: { private: true, sep: true, sha: false },
  pullRepo: "",
  pullEnv: "",
  pullDest: "",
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

function codeBlock(text, copyLabel) {
  const btn = el("button", { class: "btn ghost sm", type: "button" }, [icon("copy", 13), S("نسخ", "Copy")]);
  btn.addEventListener("click", async () => {
    try {
      await copyText(text);
      toast(copyLabel || S("نُسخ", "Copied"), "ok");
    } catch {
      toast(S("تعذّر النسخ — انسخ يدويًا من الصندوق.", "Copy failed — copy manually from the box."), "warn");
    }
  });
  return el("div", { class: "stack tight" }, [
    el("div", { class: "row end" }, [btn]),
    el("pre", { class: "log-viewer", style: "max-height:240px" }, [text || "—"]),
  ]);
}

function kvRow(k, v) {
  return el("div", { class: "kv-row" }, [
    el("span", { class: "k" }, [k]),
    el("span", { class: "v" }, [v]),
  ]);
}

function envLabel(id) {
  const found = state.adapters.find((a) => a.id === id);
  return found ? (found.label_ar || found.label || id) : id;
}

/* ------------------------------ رأس الصفحة ------------------------------ */

root.append(
  el("div", { class: "page-head" }, [
    el("div", { class: "page-head-text" }, [
      el("div", { class: "page-title" }, [
        el("span", { class: "title-ico" }, [icon("cloud", 22)]),
        S("وحدة HuggingFace", "HuggingFace Unit"),
      ]),
      el("div", { class: "page-sub" }, [
        S(
          "إعداد كل ما يخص المشروع على HuggingFace: جرد النماذج والبيانات والتوثيقات، توليد البطاقات المعيارية، رفع ذرّي واحد، ثم مزامنة إلى كولاب وكاغل وأوبونتو وويندوز وماك بأوامر جاهزة.",
          "Everything HuggingFace for this project: inventory models, datasets and docs, generate standard cards, push atomically once, then sync to Colab, Kaggle, Ubuntu, Windows and macOS with ready-made commands.",
        ),
      ]),
    ]),
    el("div", { class: "page-actions" }, [
      el("a", { class: "btn ghost sm", href: "/guide" }, [icon("book", 14), S("دليل الوحدة", "Unit guide")]),
    ]),
  ]),
);

/* ------------------------------ شريط الحالة ------------------------------ */

const verifyBtn = el("button", { class: "btn ghost sm", type: "button" }, [icon("key", 14), S("فحص التوكن", "Verify token")]);
verifyBtn.addEventListener("click", async () => {
  setBusy(verifyBtn, true, S("جارٍ الفحص…", "Verifying…"));
  try {
    const res = await post("/hf/unit/verify", {});
    if (res.ok) {
      toast(
        S(`الحساب: ${res.username} — صلاحية ${res.token_role || S("غير معروفة", "unknown")}`,
          `Account: ${res.username} — role ${res.token_role || "unknown"}`),
        "ok",
      );
    } else {
      toast(res.reason || S("فشل فحص التوكن.", "Token verification failed."), "error");
    }
  } catch (err) {
    toast(err.message, "error");
  } finally {
    setBusy(verifyBtn, false);
  }
});

const stripCard = card("puzzle", S("حالة الوحدة", "Unit status"), "", verifyBtn);
const stripBody = stripCard.body;
root.append(stripCard.box);

/* ------------------------------ شريط التبويبات ------------------------------ */

const TABS = [
  { id: "assets", ico: "box", label: () => S("الأصول المحلية", "Local assets") },
  { id: "push", ico: "upload", label: () => S("الرفع", "Push") },
  { id: "pull", ico: "download", label: () => S("المزامنة", "Sync") },
  { id: "cards", ico: "book", label: () => S("البطاقات", "Cards") },
  { id: "envs", ico: "server", label: () => S("أدلة البيئات", "Env guides") },
];

const tabRow = el("div", { class: "tabs-strip", role: "tablist", "aria-label": S("أقسام وحدة HuggingFace", "HuggingFace unit sections") });
for (const tab of TABS) {
  const btn = el("button", {
    class: "tab-btn", type: "button", role: "tab",
    "aria-selected": String(tab.id === state.activeTab),
    dataset: { tab: tab.id },
  }, [icon(tab.ico, 15), tab.label()]);
  btn.addEventListener("click", () => {
    state.activeTab = tab.id;
    updateTabStrip();
    renderPanel();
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

/* ------------------------------ تبويب: الأصول ------------------------------ */

function itemDetails(cat, item) {
  const details = [];
  if (cat === "models") {
    if (item.kind === "index" || item.unpaired) {
      details.push(S("فهرس مستقل", "Standalone index"));
    } else {
      details.push(item.has_index ? S("فهرس FAISS مقترن ✓", "Paired FAISS index ✓") : S("بدون فهرس", "No index"));
      if (item.version) details.push(item.version);
      if (item.sample_rate) details.push(`${item.sample_rate / 1000}kHz`);
      if (item.f0) details.push("f0");
      if (item.is_default) details.push(S("النموذج الافتراضي", "Default model"));
    }
  }
  if (cat === "datasets") {
    details.push(S(`${item.files} ملف`, `${item.files} files`));
    details.push(S(`${item.audio_files} صوتي`, `${item.audio_files} audio`));
    if (item.extensions?.length) details.push(item.extensions.join(" "));
  }
  if (cat === "examples") details.push(item.kind === "notebook" ? S("دفتر تشغيل", "Notebook") : S("عينة صوتية", "Audio sample"));
  if (cat === "configs") details.push(item.kind === "recipe" ? S("وصفة مضبوطة", "Tuned recipe") : S("إعداد", "Config"));
  return details.join(" · ") || "—";
}

const EMPTY_HINTS = {
  models: () => S("لا توجد نماذج في مجلد النماذج بعد — درّب نموذجًا أو نزّل النموذج الافتراضي أولًا.", "No models in the models folder yet — train a model or download the default one first."),
  datasets: () => S("لا توجد مجموعات بيانات — أضف مجلدًا داخل data/raw باسم المتحدث.", "No datasets — add a folder under data/raw named after the speaker."),
  docs: () => S("لا توجد ملفات توثيق في جذر المشروع.", "No documentation files in the project root."),
  examples: () => S("لا توجد أمثلة صوتية أو دفاتر — تُجمع تلقائيًا من reports/ و notebooks/.", "No audio samples or notebooks — collected automatically from reports/ and notebooks/."),
  configs: () => S("لا توجد إعدادات — تُجمع من configs/ ووصفات best_settings.", "No configs — collected from configs/ and best_settings recipes."),
};

function renderAssets() {
  const box = el("div", { class: "stack" });
  const scan = state.scan;
  if (!scan) {
    box.append(loading(S("جارٍ جرد الأصول…", "Scanning assets…")));
    return box;
  }
  const catLabels = CAT_LABELS();

  const rescanBtn = el("button", { class: "btn ghost sm", type: "button" }, [icon("refresh", 14), S("إعادة الفحص", "Rescan")]);
  rescanBtn.addEventListener("click", async () => {
    setBusy(rescanBtn, true, S("جارٍ الفحص…", "Scanning…"));
    try {
      state.scan = await post("/hf/unit/assets/scan", {});
      toast(S("اكتمل جرد الأصول.", "Asset scan complete."), "ok");
      renderPanel();
    } catch (err) {
      toast(err.message, "error");
    } finally {
      setBusy(rescanBtn, false);
    }
  });

  box.append(el("div", { class: "card" }, [
    el("div", { class: "card-head" }, [
      el("div", { class: "card-title" }, [
        el("span", { class: "card-ico" }, [icon("db", 17)]),
        S("جرد الأصول القابلة للنشر", "Publishable asset inventory"),
      ]),
      el("div", { class: "card-tools" }, [
        rescanBtn,
        el("span", { class: "badge info latin" }, [fmtMB((scan.total_size_bytes || 0) / 1048576)]),
      ]),
    ]),
    el("div", { class: "hint" }, [
      S("الإجمالي المُحتسب لكل الأصناف المشمولة — فعّل أو استثنِ صنفًا من زر التضمين في كل بطاقة.",
        "Total across all categories — toggle a category with the include button on each card."),
    ]),
  ]));

  for (const cat of CATS) {
    const data = scan.categories?.[cat] || { items: [] };
    const total = scan.totals?.[cat] || { count: 0, size_bytes: 0 };
    const on = state.targets.has(cat);
    const toggle = el("button", {
      class: `btn sm ${on ? "primary" : "ghost"}`, type: "button",
      title: S("تضمين هذا الصنف في الرفع أو استثناؤه", "Include or exclude this category from pushes"),
    }, [on ? S("مشمول في الرفع ✓", "Included ✓") : S("مستثنى", "Excluded")]);
    toggle.addEventListener("click", () => {
      if (state.targets.has(cat)) state.targets.delete(cat);
      else state.targets.add(cat);
      renderPanel();
    });

    const catCard = el("div", { class: "card hf-cat-card" }, [
      el("div", { class: "hf-cat-head" }, [
        el("div", { class: "card-title", style: "font-size:var(--fs-md)" }, [
          el("span", { class: "card-ico" }, [icon(CAT_ICONS[cat], 15)]),
          `${catLabels[cat]} — ${S(`${total.count} عنصر`, `${total.count} item${total.count === 1 ? "" : "s"}`)} · ${fmtMB(total.size_bytes / 1048576)}`,
        ]),
        toggle,
      ]),
    ]);

    if (!total.count) {
      catCard.append(el("div", { class: "hint" }, [EMPTY_HINTS[cat]()]));
    } else {
      const tb = el("tbody");
      for (const item of (data.items || []).slice(0, 12)) {
        tb.append(el("tr", {}, [
          el("td", { class: "latin" }, [item.name]),
          el("td", { class: "latin" }, [item.size_bytes != null ? fmtMB(item.size_bytes / 1048576) : "—"]),
          el("td", {}, [itemDetails(cat, item)]),
        ]));
      }
      catCard.append(el("div", { class: "table-wrap" }, [
        el("table", { class: "tbl" }, [
          el("thead", {}, [el("tr", {}, [
            el("th", {}, [S("الاسم", "Name")]),
            el("th", {}, [S("الحجم", "Size")]),
            el("th", {}, [S("التفاصيل", "Details")]),
          ])]),
          tb,
        ]),
      ]));
      if ((data.items || []).length > 12) {
        catCard.append(el("div", { class: "hint" }, [
          S(`…و${data.items.length - 12} عنصر آخر يُرفع كاملًا`, `…and ${data.items.length - 12} more items, all included in the push`),
        ]));
      }
    }
    box.append(catCard);
  }
  return box;
}

/* ------------------------------ تبويب: الرفع ------------------------------ */

function makeTargetChips() {
  const catLabels = CAT_LABELS();
  const chips = el("div", { class: "row tight" });
  for (const cat of CATS) {
    const on = state.targets.has(cat);
    const chip = el("button", {
      class: `btn sm ${on ? "primary" : "ghost"}`, type: "button",
      title: S("تضمين أو استثناء", "Include or exclude"),
    }, [`${catLabels[cat]} ${on ? "✓" : ""}`]);
    chip.addEventListener("click", () => {
      if (state.targets.has(cat)) state.targets.delete(cat);
      else state.targets.add(cat);
      renderPanel();
    });
    chips.append(chip);
  }
  return chips;
}

function renderPush() {
  const box = el("div", { class: "stack" });

  const repoInput = el("input", {
    class: "input ltr", type: "text", placeholder: "myuser/VoiceCall-assets", dir: "ltr",
    value: state.pushRepo, "aria-label": S("معرّف المستودع", "Repository id"),
  });
  repoInput.addEventListener("input", () => { state.pushRepo = repoInput.value; });

  const privateChk = el("input", { type: "checkbox", checked: state.pushOpts.private, id: "hf-push-private" });
  privateChk.addEventListener("change", () => { state.pushOpts.private = privateChk.checked; });
  const sepChk = el("input", { type: "checkbox", checked: state.pushOpts.sep, id: "hf-push-sep" });
  sepChk.addEventListener("change", () => { state.pushOpts.sep = sepChk.checked; });
  const shaChk = el("input", { type: "checkbox", checked: state.pushOpts.sha, id: "hf-push-sha" });
  shaChk.addEventListener("change", () => { state.pushOpts.sha = shaChk.checked; });

  const dryBtn = el("button", { class: "btn ghost", type: "button" }, [icon("search", 15), S("محاكاة الرفع (بدون شبكة)", "Dry-run (no network)")]);
  const pushBtn = el("button", { class: "btn primary", type: "button" }, [icon("upload", 15), S("رفع الآن", "Push now")]);
  const planArea = el("div", { class: "stack" });

  function collectPayload() {
    const repo = repoInput.value.trim();
    if (!REPO_RE.test(repo)) {
      toast(S("أدخل معرّف المستودع بصيغة user/repo", "Enter the repository id as user/repo"), "warn");
      repoInput.focus();
      return null;
    }
    if (!state.targets.size) {
      toast(S("اختر هدفًا واحدًا على الأقل", "Select at least one target"), "warn");
      return null;
    }
    return {
      repo_id: repo,
      targets: [...state.targets],
      private: privateChk.checked,
      checksums: shaChk.checked,
      separate_dataset_repo: sepChk.checked,
    };
  }

  dryBtn.addEventListener("click", async () => {
    const payload = collectPayload();
    if (!payload) return;
    setBusy(dryBtn, true, S("جارٍ بناء الخطة…", "Building plan…"));
    try {
      const res = await post("/hf/unit/push", { ...payload, dry_run: true });
      const job = res.job || {};
      const plan = job.result?.plan_preview || [];
      clear(planArea);
      const planCard = el("div", { class: "card", style: "padding:var(--sp-4)" }, [
        el("div", { class: "card-title", style: "font-size:var(--fs-md)" }, [
          el("span", { class: "card-ico" }, [icon("list", 15)]),
          S(`خطة الرفع — ${job.total_files || plan.length} ملف · ${fmtMB((job.total_bytes || 0) / 1048576)}`,
            `Push plan — ${job.total_files || plan.length} files · ${fmtMB((job.total_bytes || 0) / 1048576)}`),
        ]),
      ]);
      const repos = job.result?.repos || [];
      if (repos.length) {
        planCard.append(el("div", { class: "hint" }, [
          `${S("المستودعات", "Repositories")}: ${repos.map((r) =>
            `${r.repo_id} (${r.repo_type === "dataset" ? S("بيانات", "dataset") : S("نماذج", "model")} — ${r.files} ${S("ملف", "files")})`).join(" · ")}`,
        ]));
      }
      const tb = el("tbody");
      for (const f of plan) {
        tb.append(el("tr", {}, [
          el("td", { class: "latin" }, [f.path_in_repo]),
          el("td", { class: "latin" }, [fmtMB((f.size_bytes || 0) / 1048576)]),
        ]));
      }
      planCard.append(el("div", { class: "table-wrap" }, [
        el("table", { class: "tbl" }, [
          el("thead", {}, [el("tr", {}, [
            el("th", {}, [S("المسار في المستودع", "Path in repo")]),
            el("th", {}, [S("الحجم", "Size")]),
          ])]),
          tb,
        ]),
      ]));
      planArea.append(planCard);
      planArea.scrollIntoView({ behavior: "smooth", block: "nearest" });
      toast(S(`المحاكاة جاهزة — ${job.total_files || plan.length} ملف`, `Dry-run ready — ${job.total_files || plan.length} files`), "ok");
    } catch (err) {
      toast(err.message, "error");
    } finally {
      setBusy(dryBtn, false);
    }
  });

  pushBtn.addEventListener("click", async () => {
    const payload = collectPayload();
    if (!payload) return;
    if (!state.status?.token_configured) {
      toast(
        S("التوكن غير مضبوط على الخادم — اضبط RVC_HF_TOKEN أولًا (راجع تبويب أدلة البيئات).",
          "Token not configured on the server — set RVC_HF_TOKEN first (see the Env guides tab)."),
        "error",
      );
      return;
    }
    const ok = await confirmDialog({
      title: S("تأكيد الرفع إلى HuggingFace", "Confirm HuggingFace push"),
      message: S(
        `سيُرفع ما اختير من الأصول إلى «${payload.repo_id}» كعملية ذرّية واحدة${payload.separate_dataset_repo ? " (والبيانات إلى مستودع -data منفصل)" : ""}. المتصفح لن ينتظر النهاية — تابع التقدم من سجل المهام بالأسفل.`,
        `The selected assets will be pushed to “${payload.repo_id}” as one atomic operation${payload.separate_dataset_repo ? " (datasets go to a separate -data repo)" : ""}. The browser will not wait — follow progress in the jobs log below.`,
      ),
      confirmText: S("ابدأ الرفع", "Start push"),
    });
    if (!ok) return;
    setBusy(pushBtn, true, S("جارٍ البدء…", "Starting…"));
    try {
      const res = await post("/hf/unit/push", { ...payload, dry_run: false });
      if (!res.started) {
        toast(res.message || S("تعذّر بدء الرفع.", "Could not start the push."), "warn");
        return;
      }
      toast(
        S(`بدأت مهمة الرفع (${res.job.id.slice(0, 6)}…) — التقدم الحي بالأسفل`,
          `Push job started (${res.job.id.slice(0, 6)}…) — live progress below`),
        "ok",
      );
      focusJob(res.job.id);
    } catch (err) {
      toast(err.message, "error");
    } finally {
      setBusy(pushBtn, false);
    }
  });

  box.append(el("div", { class: "card" }, [
    el("div", { class: "card-head" }, [
      el("div", { class: "card-title" }, [
        el("span", { class: "card-ico" }, [icon("upload", 17)]),
        S("رفع الأصول إلى مستودعك", "Push assets to your repo"),
      ]),
    ]),
    el("div", { class: "field" }, [
      el("label", { for: "hf-push-repo" }, [S("معرّف المستودع (user/repo)", "Repository id (user/repo)")]),
      repoInput,
      el("span", { class: "hint" }, [
        S("يُنشأ المستودع تلقائيًا إن لم يوجد — الافتراضي خاص. إن كتبت اسمًا بدون مستخدم فسيُستكمل باسم حسابك.",
          "The repo is created automatically if missing — private by default. A name without an owner is completed with your account name."),
      ]),
    ]),
    el("div", { class: "field" }, [
      el("label", {}, [S("الأهداف المشمولة", "Included targets")]),
      makeTargetChips(),
    ]),
    el("div", { class: "row" }, [
      el("label", { class: "check", for: "hf-push-private" }, [privateChk, el("span", {}, [S("مستودع خاص (موصى به)", "Private repo (recommended)")])]),
      el("label", { class: "check", for: "hf-push-sep" }, [sepChk, el("span", {}, [S("مستودع بيانات منفصل ‎-data", "Separate ‎-data dataset repo")])]),
      el("label", { class: "check", for: "hf-push-sha" }, [shaChk, el("span", {}, [S("بصمات sha256 (أبطأ)", "sha256 checksums (slower)")])]),
    ]),
    el("div", { class: "row" }, [dryBtn, pushBtn]),
    planArea,
  ]));
  return box;
}

/* ------------------------------ تبويب: المزامنة (السحب) ------------------------------ */

function renderPull() {
  const box = el("div", { class: "stack" });

  const repoInput = el("input", {
    class: "input ltr", type: "text", placeholder: "myuser/VoiceCall-assets", dir: "ltr",
    value: state.pullRepo, "aria-label": S("معرّف المستودع للمزامنة", "Repository id to sync"),
  });
  repoInput.addEventListener("input", () => { state.pullRepo = repoInput.value; });

  const envSel = el("select", { class: "select", "aria-label": S("البيئة", "Environment") });
  for (const a of state.adapters) {
    envSel.append(el("option", { value: a.id, selected: a.id === state.pullEnv }, [
      `${a.label_ar || a.label || a.id}${a.detected ? ` (${S("الحالية", "current")})` : ""}`,
    ]));
  }

  const destInput = el("input", {
    class: "input ltr", type: "text", dir: "ltr",
    placeholder: S("افتراضي: جذر المشروع", "Default: project root"),
    value: state.pullDest, "aria-label": S("مجلد الوجهة", "Destination folder"),
  });
  destInput.addEventListener("input", () => { state.pullDest = destInput.value; });

  const pullBtn = el("button", { class: "btn primary", type: "button" }, [icon("download", 15), S("مزامنة الآن", "Sync now")]);
  pullBtn.addEventListener("click", async () => {
    const repo = repoInput.value.trim();
    if (!REPO_RE.test(repo)) {
      toast(S("أدخل معرّف المستودع بصيغة user/repo", "Enter the repository id as user/repo"), "warn");
      repoInput.focus();
      return;
    }
    if (!state.targets.size) {
      toast(S("اختر هدفًا واحدًا على الأقل", "Select at least one target"), "warn");
      return;
    }
    setBusy(pullBtn, true, S("جارٍ البدء…", "Starting…"));
    try {
      const res = await post("/hf/unit/pull", {
        repo_id: repo,
        targets: [...state.targets],
        env: envSel.value || null,
        dest: destInput.value.trim() || null,
      });
      if (!res.started) {
        toast(res.message || S("تعذّر بدء المزامنة.", "Could not start the sync."), "warn");
        return;
      }
      toast(
        S(`بدأت المزامنة (${res.job.id.slice(0, 6)}…) — التقدم الحي بالأسفل`,
          `Sync started (${res.job.id.slice(0, 6)}…) — live progress below`),
        "ok",
      );
      focusJob(res.job.id);
    } catch (err) {
      toast(err.message, "error");
    } finally {
      setBusy(pullBtn, false);
    }
  });

  box.append(el("div", { class: "card" }, [
    el("div", { class: "card-head" }, [
      el("div", { class: "card-title" }, [
        el("span", { class: "card-ico" }, [icon("download", 17)]),
        S("سحب الأصول من مستودع إلى هذه البيئة", "Pull assets from a repo into this environment"),
      ]),
    ]),
    el("div", { class: "field" }, [
      el("label", {}, [S("معرّف المستودع (user/repo)", "Repository id (user/repo)")]),
      repoInput,
    ]),
    el("div", { class: "grid cols-2" }, [
      el("div", { class: "field" }, [el("label", {}, [S("البيئة", "Environment")]), envSel]),
      el("div", { class: "field" }, [el("label", {}, [S("مجلد الوجهة (اختياري)", "Destination folder (optional)")]), destInput]),
    ]),
    el("div", { class: "field" }, [
      el("label", {}, [S("الأهداف", "Targets")]),
      makeTargetChips(),
    ]),
    el("div", { class: "hint" }, [
      S("المزامنة تنزّل الأصناف المطلوبة ثم: تُسجَّل النماذج المسحوبة في سجل المنصة تلقائيًا، وتُفكّ مجموعات البيانات إلى data/raw — لتشغيلها فورًا في التحويل والتدريب.",
        "Sync downloads the selected targets, then: pulled models are auto-registered in the platform registry and datasets are unpacked into data/raw — ready immediately for conversion and training."),
    ]),
    el("div", { class: "row" }, [pullBtn]),
  ]));
  return box;
}

/* ------------------------------ تبويب: البطاقات ------------------------------ */

function renderCards() {
  const box = el("div", { class: "stack" });

  const kindSel = el("select", { class: "select", "aria-label": S("نوع البطاقة", "Card kind") }, [
    el("option", { value: "model" }, [S("بطاقة نموذج", "Model card")]),
    el("option", { value: "dataset" }, [S("بطاقة مجموعة بيانات", "Dataset card")]),
    el("option", { value: "repo" }, [S("بطاقة المشروع (README.md)", "Project card (README.md)")]),
  ]);
  const nameSel = el("select", { class: "select", "aria-label": S("الاسم", "Name") });
  const genBtn = el("button", { class: "btn primary sm", type: "button" }, [icon("book", 14), S("توليد البطاقة", "Generate card")]);
  const copyBtn = el("button", { class: "btn ghost sm", type: "button" }, [icon("copy", 14), S("نسخ", "Copy")]);
  const pre = el("pre", { class: "log-viewer", style: "max-height:460px" }, [
    S("اختر نموذجًا أو مجموعة بيانات ثم اضغط «توليد البطاقة» — البطاقة تُرفع تلقائيًا مع كل رفع.",
      "Pick a model or dataset then press “Generate card” — the card is uploaded automatically with every push."),
  ]);
  let currentText = "";

  function refreshNames() {
    clear(nameSel);
    const kind = kindSel.value;
    if (kind === "repo") {
      nameSel.append(el("option", { value: "README.md" }, ["README.md"]));
      nameSel.disabled = true;
      return;
    }
    nameSel.disabled = false;
    const items = kind === "model"
      ? (state.scan?.categories?.models?.items || []).filter((i) => i.kind !== "index" && !i.unpaired)
      : state.scan?.categories?.datasets?.items || [];
    if (!items.length) {
      nameSel.append(el("option", { value: "" }, [
        kind === "model" ? S("لا توجد نماذج", "No models") : S("لا توجد بيانات", "No datasets"),
      ]));
      return;
    }
    for (const item of items) {
      nameSel.append(el("option", { value: item.name }, [item.name]));
    }
  }
  kindSel.addEventListener("change", refreshNames);
  refreshNames();

  genBtn.addEventListener("click", async () => {
    const name = nameSel.value;
    if (kindSel.value !== "repo" && !name) {
      toast(S("لا يوجد عنصر لتوليد بطاقته.", "No item to generate a card for."), "warn");
      return;
    }
    setBusy(genBtn, true, S("جارٍ التوليد…", "Generating…"));
    try {
      const res = await post("/hf/unit/cards", { kind: kindSel.value, name });
      currentText = res.text || "";
      pre.textContent = currentText;
      pre.scrollTop = 0;
      toast(S("وُلّدت البطاقة.", "Card generated."), "ok");
    } catch (err) {
      toast(err.message, "error");
    } finally {
      setBusy(genBtn, false);
    }
  });

  copyBtn.addEventListener("click", async () => {
    if (!currentText) {
      toast(S("ولّد بطاقة أولًا.", "Generate a card first."), "warn");
      return;
    }
    try {
      await copyText(currentText);
      toast(S("نُسخت البطاقة.", "Card copied."), "ok");
    } catch {
      toast(S("تعذّر النسخ — انسخ يدويًا من الصندوق.", "Copy failed — copy manually from the box."), "warn");
    }
  });

  box.append(el("div", { class: "card" }, [
    el("div", { class: "card-head" }, [
      el("div", { class: "card-title" }, [
        el("span", { class: "card-ico" }, [icon("book", 17)]),
        S("بطاقات HuggingFace المعيارية", "Standard HuggingFace cards"),
      ]),
    ]),
    el("div", { class: "row" }, [kindSel, nameSel, genBtn, copyBtn]),
    el("div", { class: "hint" }, [
      S("كل بطاقة بصيغة YAML frontmatter الرسمية (language/license/tags/pipeline_tag) مع توثيق عربي كامل: نظرة عامة، الاستخدام، المعاملات الموصى بها، والقيود الأخلاقية والترخيص.",
        "Every card uses the official YAML frontmatter format (language/license/tags/pipeline_tag) with full Arabic documentation: overview, usage, recommended parameters, ethics and license."),
    ]),
    pre,
  ]));
  return box;
}

/* ------------------------------ تبويب: أدلة البيئات ------------------------------ */

let guideSeq = 0;

function renderEnvs() {
  const box = el("div", { class: "stack" });
  const row = el("div", { class: "row tight" });
  const guideBox = el("div", { class: "stack" });
  box.append(row, guideBox);

  async function showGuide(envId) {
    const seq = ++guideSeq;

    clear(row);
    for (const a of state.adapters) {
      const btn = el("button", {
        class: `env-btn${a.id === envId ? " active" : ""}`, type: "button",
      }, [`${a.label_ar || a.label || a.id}${a.detected ? " ✓" : ""}`]);
      btn.addEventListener("click", () => showGuide(a.id));
      row.append(btn);
    }

    clear(guideBox);
    guideBox.append(loading(S("جارٍ تحميل الدليل…", "Loading guide…")));

    let guide = state.guideCache[envId];
    if (!guide) {
      try {
        const repo = state.pushRepo?.trim() || state.status?.default_repo || "";
        guide = await get(`/hf/unit/adapters/${encodeURIComponent(envId)}${repo ? `?repo_id=${encodeURIComponent(repo)}` : ""}`);
        state.guideCache[envId] = guide;
      } catch (err) {
        if (seq !== guideSeq) return;
        clear(guideBox);
        guideBox.append(el("div", { class: "notice danger" }, [icon("alert", 16), err.message]));
        return;
      }
    }
    if (seq !== guideSeq) return;
    renderGuide(guideBox, guide, envId);
  }

  showGuide(state.status?.detected_env || state.adapters[0]?.id || "colab");
  return box;
}

function renderGuide(guideBox, guide, envId) {
  const adapter = state.adapters.find((a) => a.id === envId);
  const title = adapter?.label_ar || guide.label_ar || envId;
  const interp = (cmd) => {
    const repo = guide.repo_id || state.status?.default_repo || "user/iraqi-voice";
    return String(cmd || "").split("user/iraqi-voice").join(repo);
  };

  const steps = el("ol", { class: "steps", style: "margin:0;padding:0;list-style:none" });
  for (const step of (guide.token_setup || [])) {
    steps.append(el("li", { class: "step" }, [
      el("div", { class: "step-body" }, [el("div", { class: "step-text" }, [step])]),
    ]));
  }

  const notes = el("ul", { style: "margin:0;padding:0;list-style:none;display:flex;flex-direction:column;gap:6px" });
  for (const note of (guide.notes || [])) {
    notes.append(el("li", { class: "small muted" }, ["· " + note]));
  }

  clear(guideBox);
  guideBox.append(
    el("div", { class: "card" }, [
      el("div", { class: "card-head" }, [
        el("div", { class: "card-title" }, [
          el("span", { class: "card-ico" }, [icon("server", 17)]),
          title,
        ]),
        guide.id === state.status?.detected_env
          ? el("span", { class: "badge ok" }, [S("بيئتك الحالية", "Your current env")])
          : null,
      ]),
      el("div", { class: "kv" }, [
        kvRow(S("مسار المشروع", "Project root"), el("span", { class: "latin" }, [guide.project_root || "—"])),
        kvRow(S("التخزين الدائم", "Persistent storage"), el("span", { class: "latin" }, [guide.persistent_root || "—"])),
        kvRow(S("الصدفة", "Shell"), el("span", { class: "latin" }, [guide.shell || "—"])),
        kvRow(S("المعالج الرسومي", "GPU"), guide.gpu_note || "—"),
      ]),
      el("div", { class: "hint" }, [guide.persistence_hint || ""]),
    ]),
    el("div", { class: "card" }, [
      el("div", { class: "card-head" }, [
        el("div", { class: "card-title" }, [
          el("span", { class: "card-ico" }, [icon("key", 17)]),
          S("إعداد توكن HuggingFace", "HuggingFace token setup"),
        ]),
      ]),
      steps,
      codeBlock(guide.token_snippet, S("نُسخ إعداد التوكن", "Token setup copied")),
    ]),
    el("div", { class: "card" }, [
      el("div", { class: "card-head" }, [
        el("div", { class: "card-title" }, [
          el("span", { class: "card-ico" }, [icon("puzzle", 17)]),
          S("تثبيت المنصة وتحديثها", "Install & update"),
        ]),
      ]),
      codeBlock(guide.install_cmd, S("نُسخ أمر التثبيت", "Install command copied")),
      codeBlock(guide.update_cmd, S("نُسخ أمر التحديث", "Update command copied")),
    ]),
    el("div", { class: "card" }, [
      el("div", { class: "card-head" }, [
        el("div", { class: "card-title" }, [
          el("span", { class: "card-ico" }, [icon("download", 17)]),
          S("المزامنة من HuggingFace", "Sync from HuggingFace"),
        ]),
      ]),
      codeBlock(interp(guide.pull_snippet), S("نُسخ أمر المزامنة", "Sync command copied")),
      el("div", { class: "hint" }, [S("بديل بدون استنساخ المشروع — عبر huggingface_hub مباشرة:", "Alternative without cloning the project — via huggingface_hub directly:")]),
      codeBlock(interp(guide.pull_snippet_hub), S("نُسخ بديل المكتبة", "Library alternative copied")),
      el("div", { class: "hint" }, [S("التحقق بعد المزامنة:", "Verify after syncing:")]),
      codeBlock(interp(guide.verify_snippet), S("نُسخ أمر التحقق", "Verify command copied")),
    ]),
    el("div", { class: "card" }, [
      el("div", { class: "card-head" }, [
        el("div", { class: "card-title" }, [
          el("span", { class: "card-ico" }, [icon("info", 17)]),
          S("ملاحظات خاصة بالبيئة", "Environment notes"),
        ]),
      ]),
      notes,
    ]),
  );
}

/* ------------------------------ سجل المهام (حي) ------------------------------ */

const jobsCard = card("clock", S("سجل المهام", "Jobs log"), S("تحديث حي", "Live updates"), el("span", { class: "badge ok dot" }, [S("مباشر", "Live")]));
const jobsTable = el("table", { class: "tbl" });
jobsCard.body.append(el("div", { class: "table-wrap" }, [jobsTable]));
root.append(jobsCard.box);

let jobs = [];

function jobStateBadge(job) {
  const cls = job.state === "done" ? "ok"
    : job.state === "error" ? "bad"
    : job.state === "running" ? "info dot loading"
    : "idle dot loading";
  const text = {
    done: S("اكتملت", "Done"),
    error: S("فشلت", "Failed"),
    running: S("تعمل", "Running"),
    queued: S("بالانتظار", "Queued"),
  }[job.state] || job.state || "—";
  return el("span", { class: `badge ${cls}` }, [text]);
}

function renderJobs() {
  clear(jobsTable);
  jobsTable.append(el("thead", {}, [el("tr", {}, [
    el("th", {}, [S("النوع", "Kind")]),
    el("th", {}, [S("المستودع", "Repository")]),
    el("th", {}, [S("الحالة", "State")]),
    el("th", {}, [S("التقدم", "Progress")]),
    el("th", {}, [S("المرحلة", "Phase")]),
    el("th", {}, [S("الوقت", "Time")]),
  ])]));
  const tb = el("tbody");
  if (!jobs.length) {
    tb.append(el("tr", {}, [
      el("td", { colspan: "6", class: "muted" }, [
        S("لا مهام بعد — ابدأ رفعًا أو مزامنة وسيظهر تقدمها هنا لحظيًا.",
          "No jobs yet — start a push or sync and its progress will appear here live."),
      ]),
    ]));
  }
  for (const job of jobs.slice(0, 12)) {
    const pct = Math.round((job.progress || 0) * 100);
    tb.append(el("tr", { dataset: { job: job.id } }, [
      el("td", {}, [job.kind === "push" ? S("رفع ↑", "Push ↑") : S("مزامنة ↓", "Sync ↓")]),
      el("td", { class: "latin" }, [job.repo_id || "—"]),
      el("td", {}, [jobStateBadge(job)]),
      el("td", { class: "latin" }, [
        job.state === "done" ? "100%" : `${pct}%${job.total_files ? ` · ${job.total_files} ${S("ملف", "files")}` : ""}`,
      ]),
      el("td", {}, [
        job.error
          ? el("span", { style: "color:var(--bad)" }, [String(job.error).slice(0, 80)])
          : (job.phase || "—"),
      ]),
      el("td", { class: "latin" }, [fmtTime(job.created_at)]),
    ]));
  }
  jobsTable.append(tb);
}

function applyJobs(list) {
  jobs = Array.isArray(list) ? list : [];
  renderJobs();
}

function focusJob(jobId) {
  const rowEl = root.querySelector(`tr[data-job="${jobId}"]`);
  if (rowEl) rowEl.scrollIntoView({ behavior: "smooth", block: "center" });
  else jobsCard.box.scrollIntoView({ behavior: "smooth", block: "center" });
}

const stopJobs = liveData(
  "hf.unit.job",
  (data) => {
    if (Array.isArray(data)) {
      applyJobs(data);
      return;
    }
    if (!data?.id) return;
    const idx = jobs.findIndex((j) => j.id === data.id);
    if (idx >= 0) jobs[idx] = data;
    else jobs.unshift(data);
    renderJobs();
  },
  () => get("/hf/unit/jobs").then((r) => r.jobs),
  4000,
);

/* ------------------------------ موجّه اللوحات ------------------------------ */

function renderPanel() {
  clear(panel);
  if (state.activeTab === "assets") panel.append(renderAssets());
  else if (state.activeTab === "push") panel.append(renderPush());
  else if (state.activeTab === "pull") panel.append(renderPull());
  else if (state.activeTab === "cards") panel.append(renderCards());
  else if (state.activeTab === "envs") panel.append(renderEnvs());
  updateTabStrip();
}

/* ------------------------------ شريط الحالة (تصيير) ------------------------------ */

function renderStrip() {
  clear(stripBody);
  const s = state.status;
  if (!s) {
    stripBody.append(loading(S("جارٍ تحميل حالة الوحدة…", "Loading unit status…")));
    return;
  }
  stripBody.append(
    el("div", { class: "row tight" }, [
      el("span", {
        class: `badge ${s.token_configured ? "ok" : "warn"} dot`,
        title: "RVC_HF_TOKEN / HF_TOKEN",
      }, [s.token_configured ? S("التوكن: مضبوط", "Token: set") : S("التوكن: غير مضبوط", "Token: not set")]),
      el("span", { class: `badge ${s.hub_library_available ? "ok" : "bad"}` }, [
        s.hub_library_available ? S("مكتبة hub: جاهزة", "hub library: ready") : S("مكتبة hub: مفقودة", "hub library: missing"),
      ]),
      el("span", { class: "badge info" }, [S(`البيئة: ${envLabel(s.detected_env)}`, `Environment: ${envLabel(s.detected_env)}`)]),
      el("span", { class: "badge latin" }, [s.default_repo || "—"]),
    ]),
    el("div", { class: "hint" }, [
      `${S("مجلد النماذج", "Models dir")}: `,
      el("span", { class: "latin" }, [s.models_dir || "—"]),
      ` · ${S("مجلد البيانات", "Datasets dir")}: `,
      el("span", { class: "latin" }, [s.datasets_dir || "—"]),
      ` — ${S("التوكن لا يُخزَّن في الواجهة أبدًا؛ يُقرأ من متغيرات البيئة على الخادم.",
        "The token is never stored in this UI; it is read from server environment variables.")}`,
    ]),
  );
}

/* ------------------------------ الإقلاع ------------------------------ */

renderStrip();
renderPanel();
renderJobs();

(async () => {
  try {
    const [status, scan, adapters] = await Promise.all([
      get("/hf/unit/status"),
      get("/hf/unit/assets"),
      get("/hf/unit/adapters"),
    ]);
    state.status = status;
    state.scan = scan;
    state.adapters = adapters.adapters || [];
    renderStrip();
    renderPanel();
  } catch (err) {
    toast(err.message, "error");
    clear(stripBody);
    stripBody.append(el("div", { class: "notice danger" }, [icon("alert", 16), err.message]));
  }
})();

window.addEventListener("pagehide", () => {
  stopJobs();
}, { once: true });
