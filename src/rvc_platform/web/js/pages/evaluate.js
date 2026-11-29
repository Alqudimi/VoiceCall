/* ============================================================
   evaluate.js — صفحة تقييم النماذج (بطاقة جودة لكل نموذج)
   ------------------------------------------------------------
   - فحص checkpoint (/models/{name}): بنية، SR، إصدار، فهرس FAISS
   - إعدادات المحسّن المطبّقة + درجاتها (/optimizer/models/{n}/applied)
   - أفضل معاملات معروفة من ذاكرة التجارب (/optimizer/memory/best)
   - البصمات المرجعية وموثوقيتها (/optimizer/profiles)
   - جدول مقارنة: الافتراضي × المطبّق × الأفضل المعروف
   ============================================================ */

import { S } from "../core/i18n.js";
import { initShell } from "../core/shell.js";
import { get } from "../core/api.js";
import { toast } from "../core/ui.js";
import {
  el, clear, icon, fmtNum, fmtMB, fmtTime, setBusy,
} from "../core/dom.js";

const root = initShell();

/* ------------------------------ رأس الصفحة ------------------------------ */

root.append(
  el("div", { class: "page-head" }, [
    el("div", { class: "page-head-text" }, [
      el("div", { class: "page-title" }, [
        el("span", { class: "title-ico" }, [icon("target", 22)]),
        S("تقييم النماذج", "Model Evaluation"),
      ]),
      el("div", { class: "page-sub" }, [
        S("بطاقة جودة موحّدة لكل نموذج: بنية checkpoint، اقتران فهرس FAISS، إعدادات المحسّن المطبّقة، أفضل المعاملات المعروفة من ذاكرة التجارب، وموثوقية البصمة المرجعية.",
          "A unified quality report per model: checkpoint structure, FAISS index pairing, applied optimizer settings, best-known parameters from experiment memory, and reference fingerprint reliability."),
      ]),
    ]),
    el("div", { class: "page-actions" }, [
      el("a", { class: "btn ghost sm", href: "/optimizer" }, [icon("brain", 14), S("تشغيل جلسة تحسين", "Run optimizer")]),
    ]),
  ]),
);

/* ------------------------------ اختيار النموذج ------------------------------ */

const select = el("select", {
  class: "select", id: "ev-model", style: "flex:1;min-width:220px",
  "aria-label": S("اختيار النموذج", "Model selector"),
});
const buildBtn = el("button", { class: "btn primary", type: "button", id: "ev-load" }, [
  icon("target", 15), S("توليد التقرير", "Build report"),
]);

root.append(el("section", { class: "card", id: "ev-select-card" }, [
  el("div", { class: "card-head" }, [
    el("div", { class: "card-title" }, [
      el("span", { class: "card-ico" }, [icon("layers", 17)]),
      S("اختر نموذجًا", "Pick a model"),
    ]),
  ]),
  el("div", { class: "card-body" }, [
    el("div", { class: "row" }, [select, buildBtn]),
    el("div", { class: "hint" }, [
      S("إذا كان هناك نموذج محمّل في المحرك فسيُبنى تقريره تلقائيًا عند فتح الصفحة.",
        "If a model is loaded in the engine, its report is built automatically when the page opens."),
    ]),
  ]),
]));

const report = el("div", { id: "ev-report", class: "stack" });
root.append(report);

let models = [];

async function loadModels(preselect) {
  try {
    models = await get("/models");
  } catch (err) {
    toast(err.message, "error");
    models = [];
  }
  clear(select);
  if (!models.length) {
    select.append(el("option", { value: "" }, [S("لا توجد نماذج مسجّلة", "No registered models")]));
    select.disabled = true;
    return;
  }
  select.disabled = false;
  for (const m of models) {
    select.append(el("option", { value: m.name }, [
      `${m.name} — ${m.sample_rate / 1000}kHz ${m.version}${m.f0 ? " · f0" : ""}`,
    ]));
  }
  if (preselect && models.some((m) => m.name === preselect)) select.value = preselect;
}

/* ------------------------------ أدوات مساعدة ------------------------------ */

function kvRow(k, v, good = null) {
  const value = el("span", { class: "v" }, [v]);
  if (good === true) value.style.color = "var(--ok)";
  if (good === false) value.style.color = "var(--bad)";
  return el("div", { class: "kv-row" }, [
    el("span", { class: "k" }, [k]),
    value,
  ]);
}

function paramChips(params) {
  return el("div", { class: "chip-row" }, Object.entries(params).map(([k, v]) =>
    el("span", { class: "pchip" }, [`${k}=${v}`])));
}

function reportCard(ico, title, parent, { hint = null } = {}) {
  const body = el("div", { class: "card-body" });
  parent.append(el("div", { class: "card" }, [
    el("div", { class: "card-head" }, [
      el("div", { class: "card-title" }, [
        el("span", { class: "card-ico" }, [icon(ico, 16)]),
        el("span", { class: "small", style: "font-size:var(--fs-md)" }, [title]),
      ]),
    ]),
    body,
  ]));
  if (hint) body.append(el("div", { class: "hint" }, [hint]));
  return body;
}

function reliabilityBadge(level) {
  const v = String(level || "").toLowerCase();
  const cls = ["high", "ok", "good", "strong"].includes(v) ? "ok"
    : ["medium", "mid"].includes(v) ? "info"
      : ["low", "weak", "poor"].includes(v) ? "warn" : "idle";
  return el("span", { class: `badge ${cls}` }, [level || "—"]);
}

/* ------------------------------ بناء التقرير ------------------------------ */

async function buildReport(name) {
  clear(report);
  report.append(el("div", { class: "loading-line" }, [
    el("span", { class: "spin" }), S("جارٍ تجميع التقرير…", "Assembling report…"),
  ]));

  const [infoR, appliedR, bestR, profilesR, defaultsR] = await Promise.allSettled([
    get(`/models/${encodeURIComponent(name)}`),
    get(`/optimizer/models/${encodeURIComponent(name)}/applied`),
    get(`/optimizer/memory/best?model_name=${encodeURIComponent(name)}`),
    get(`/optimizer/profiles?model_name=${encodeURIComponent(name)}`),
    get("/convert/settings"),
  ]);
  const val = (r) => (r.status === "fulfilled" ? r.value : null);

  const info = val(infoR);
  const applied = val(appliedR);
  const best = val(bestR);
  const profiles = val(profilesR);
  const defaults = (val(defaultsR) || {}).defaults || {};

  clear(report);

  /* ---- بطاقة رأسية: فحص checkpoint ---- */
  const headCard = el("section", { class: "card" }, [
    el("div", { class: "card-head" }, [
      el("div", { class: "card-title" }, [
        el("span", { class: "card-ico" }, [icon("target", 17)]),
        el("span", { class: "latin" }, [name]),
      ]),
      el("div", { class: "card-tools" }, [
        el("span", { class: "badge brand" }, [S("بطاقة الجودة", "Quality report")]),
      ]),
    ]),
    el("div", { class: "card-body", id: "ev-ckpt-body" }),
  ]);
  report.append(headCard);
  const ckptBody = headCard.querySelector("#ev-ckpt-body");

  if (!info) {
    ckptBody.append(el("div", { class: "notice danger" }, [
      icon("alert", 16),
      S("تعذّر فحص هذا النموذج — قد يكون الملف تالفًا أو محذوفًا.", "Could not inspect this model — the file may be corrupted or deleted."),
    ]));
    return;
  }

  const sr = info.sample_rate || info.sr || 0;
  const hasIndex = Boolean(info.index);
  ckptBody.append(el("div", { class: "kv-grid" }, [
    kvRow(S("معدل العينة", "Sample rate"), el("span", { class: "latin" }, [`${fmtNum(sr / 1000, 1)} kHz`])),
    kvRow(S("إصدار البنية", "Architecture version"), el("span", { class: "latin" }, [info.version || "—"])),
    kvRow(S("دعم النغمة (f0)", "Pitch support (f0)"),
      info.f0 ? el("span", { class: "badge ok" }, [S("نعم", "Yes")]) : el("span", { class: "badge idle" }, [S("لا", "No")]),
      info.f0 ? true : false),
    kvRow(S("حجم الملف", "File size"), el("span", { class: "latin" }, [fmtMB(info.size_mb)])),
    info.layers ? kvRow(S("عدد الطبقات (Synthesizer)", "Synthesizer layers"), el("span", { class: "latin" }, [String(info.layers)])) : null,
    info.hidden_channels ? kvRow(S("القنوات المخفية", "Hidden channels"), el("span", { class: "latin" }, [String(info.hidden_channels)])) : null,
    kvRow(S("فهرس FAISS مقترن", "FAISS index paired"),
      hasIndex
        ? el("span", {}, [S("مقترن ✓ — استرجاع الهوية أقوى", "Paired ✓ — stronger identity retrieval")])
        : el("span", {}, [S("غير مقترن — ارفع ملف .index من صفحة النماذج", "Not paired — upload an .index file from the Models page")]),
      hasIndex ? true : false),
  ]));

  /* ---- شبكة بطاقات الدرجات ---- */
  const grid = el("div", { class: "grid cols-3 side", id: "ev-scores" });
  report.append(grid);

  /* (1) إعدادات المحسّن المطبّقة */
  const appliedBox = reportCard("brain", S("إعدادات المحسّن المطبّقة", "Applied Optimizer Settings"), grid);
  const ap = applied?.applied;
  if (ap && ap.settings) {
    appliedBox.prepend(paramChips(ap.settings));
    if (ap.applied_at) {
      appliedBox.append(el("div", { class: "hint" }, [
        `${S("طُبّقت", "Applied at")}: `, el("span", { class: "latin" }, [fmtTime(ap.applied_at)]),
      ]));
    }
    if (ap.scores) {
      appliedBox.append(el("div", { class: "hint" }, [
        `${S("درجات وقت التطبيق — المركّب", "Scores at apply time — composite")}: `,
        el("span", { class: "latin", style: "color:var(--ok);font-weight:700" }, [fmtNum(ap.scores.composite ?? 0, 4)]),
      ]));
    }
    if (ap.previous) {
      appliedBox.append(el("div", { class: "hint" }, [
        S("توجد إعدادات سابقة قابلة للاسترجاع من ", "Previous settings can be restored from the "),
        el("a", { href: "/convert", style: "color:var(--brand-1);font-weight:700" }, [S("صفحة التحويل", "Convert page")]),
        S(" (زر الاستعادة).", " (restore button)."),
      ]));
    }
  } else {
    appliedBox.append(el("div", { class: "hint" }, [
      S("لم تُطبّق إعدادات محسّن على هذا النموذج بعد — شغّل جلسة تحسين من ", "No optimizer settings applied to this model yet — run a session from the "),
      el("a", { href: "/optimizer", style: "color:var(--brand-1);font-weight:700" }, [S("التحسين الذكي", "AI Optimizer")]),
      S(" ثم اضغط «تطبيق الأفضل».", " then press “Apply best”."),
    ]));
  }

  /* (2) أفضل معاملات معروفة */
  const bestBox = reportCard("db", S("أفضل معاملات معروفة (الذاكرة)", "Best-Known Params (Memory)"), grid);
  const bk = best?.best_known;
  if (bk && bk.params) {
    bestBox.prepend(paramChips(bk.params));
    if (bk.composite != null) {
      bestBox.append(el("div", { class: "hint" }, [
        `${S("أفضل مركّب مُقاس عبر كل الجلسات", "Best composite measured across all sessions")}: `,
        el("span", { class: "latin", style: "color:var(--ok);font-weight:700" }, [fmtNum(bk.composite, 4)]),
        S(" — يُستخدم كنقطة بدء دافئة تلقائيًا.", " — used automatically as a warm start."),
      ]));
    }
  } else {
    bestBox.append(el("div", { class: "hint" }, [
      S("لا توجد تجارب محفوظة لهذا النموذج في ذاكرة المحسّن بعد.", "No saved experiments for this model in optimizer memory yet."),
    ]));
  }

  /* (3) البصمات المرجعية */
  const profilesBox = reportCard("ear", S("البصمات المرجعية", "Reference Fingerprints"), grid);
  const profilesList = profiles?.profiles || [];
  if (profilesList.length) {
    const tbody = el("tbody");
    for (const p of profilesList) {
      const rel = p.reliability || {};
      tbody.append(el("tr", {}, [
        el("td", { class: "latin" }, [p.name || "default"]),
        el("td", {}, [reliabilityBadge(rel.level || rel.grade)]),
        el("td", { class: "num" }, [String(p.n_samples ?? rel.n_samples ?? "—")]),
      ]));
    }
    profilesBox.append(
      el("div", { class: "table-wrap", style: "max-height:230px;overflow-y:auto" }, [
        el("table", { class: "tbl" }, [
          el("thead", {}, [el("tr", {}, [
            el("th", {}, [S("البروفايل", "Profile")]),
            el("th", {}, [S("الموثوقية", "Reliability")]),
            el("th", {}, [S("عدد العينات", "Samples")]),
          ])]),
          tbody,
        ]),
      ]),
      el("div", { class: "hint" }, [
        S("الموثوقية العالية تعني بصمة متحدث أقوى ← درجات تشابه أدق في المحسّن.",
          "High reliability means a stronger speaker fingerprint → more accurate similarity scores in the optimizer."),
      ]),
    );
  } else {
    profilesBox.append(el("div", { class: "hint" }, [
      S("لا توجد بصمات مرجعية — ارفع عينات مرجعية من صفحة ", "No reference fingerprints — upload reference samples from the "),
      el("a", { href: "/optimizer", style: "color:var(--brand-1);font-weight:700" }, [S("التحسين الذكي", "AI Optimizer")]),
      S(" لتحسين دقة التقييم.", " to improve evaluation accuracy."),
    ]));
  }

  /* ---- جدول المقارنة ---- */
  const compCard = el("section", { class: "card" }, [
    el("div", { class: "card-head" }, [
      el("div", { class: "card-title" }, [
        el("span", { class: "card-ico" }, [icon("chart", 17)]),
        S("مقارنة سريعة: الافتراضي × المحسّن × الأفضل المعروف", "Quick comparison: default × optimizer × best-known"),
      ]),
    ]),
  ]);
  report.append(compCard);

  const fmt = (v) => (v === undefined || v === null ? "—" : String(v));
  const rows = [
    ["f0_method", defaults.f0_method, ap?.settings?.f0_method, bk?.params?.f0_method],
    ["index_rate", defaults.index_rate, ap?.settings?.index_rate, bk?.params?.index_rate],
    ["rms_mix_rate", defaults.rms_mix_rate, ap?.settings?.rms_mix_rate, bk?.params?.rms_mix_rate],
    ["protect", defaults.protect, ap?.settings?.protect, bk?.params?.protect],
    ["filter_radius", defaults.filter_radius, ap?.settings?.filter_radius, bk?.params?.filter_radius],
    ["pitch_shift", defaults.pitch_shift, ap?.settings?.pitch_shift, bk?.params?.pitch_shift],
  ];
  const cbody = el("tbody");
  for (const [label, d, a, b] of rows) {
    const defCell = el("td", { class: "latin num" }, [fmt(d)]);
    const appCell = el("td", { class: "latin num" }, [fmt(a)]);
    const bestCell = el("td", { class: "latin num" }, [fmt(b)]);
    /* تعتيم الافتراضي عندما يختلف المطبّق عنه، وتلوين الأفضل بالكهرماني عند اختلافه */
    if (a !== undefined && String(a) !== String(d)) defCell.classList.add("dim");
    if (b !== undefined && String(b) !== String(d)) {
      bestCell.style.color = "var(--warn)";
      bestCell.style.fontWeight = "700";
    }
    cbody.append(el("tr", {}, [
      el("td", { class: "latin" }, [label]),
      defCell, appCell, bestCell,
    ]));
  }
  compCard.append(el("div", { class: "table-wrap" }, [
    el("table", { class: "tbl" }, [
      el("thead", {}, [el("tr", {}, [
        el("th", {}, [S("المعامل", "Parameter")]),
        el("th", {}, [S("افتراضي الخادم", "Server default")]),
        el("th", {}, [S("المطبّق (المحسّن)", "Applied (optimizer)")]),
        el("th", {}, [S("الأفضل المعروف", "Best known")]),
      ])]),
      cbody,
    ]),
  ]));
}

buildBtn.addEventListener("click", () => {
  const name = select.value;
  if (!name) { toast(S("اختر نموذجًا أولًا.", "Pick a model first."), "warn"); return; }
  setBusy(buildBtn, true, S("جارٍ التجميع…", "Assembling…"));
  buildReport(name)
    .catch((err) => toast(err.message, "error"))
    .finally(() => setBusy(buildBtn, false));
});

/* ------------------------------ الإقلاع ------------------------------ */

await loadModels();

try {
  const system = await get("/system");
  const loaded = system?.loaded_model?.name;
  if (loaded && models.some((m) => m.name === loaded)) {
    select.value = loaded;
    buildReport(loaded).catch(() => { /* التقرير يعرض أخطاءه بنفسه */ });
  }
} catch { /* شرائط الحالة تعكس مشاكل الاتصال */ }
