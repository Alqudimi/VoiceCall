/* ============================================================
   optimizer.js — صفحة التحسين الذكي (AI VOICE OPTIMIZER)
   ------------------------------------------------------------
   حلقة تحسين مغلقة كاملة:
   1) بناء ملف المتحدث المرجعي (رفع عينات + تحليل + بصمة)
   2) إعداد البحث (نمط / ميزانية / أوزان / سياسة النغمة)
   3) لوحة بث حية للتجارب مع الموارد وأفضل نتيجة لحظية
   4) نتائج متعددة المعايير + 4 استراتيجيات + تحقق واستقرارية
   5) ذكاء المعاملات والتشخيص التلقائي المبني على الأدلة
   6) مقارنة A/B + اختبار أعمى + تطبيق الإعدادات + تقرير JSON
   ============================================================ */

import { S } from "../core/i18n.js";
import { initShell } from "../core/shell.js";
import {
  bus, get, post, postForm, del, audioUrl, ENGINE_LABELS, setUnloadGuard,
} from "../core/api.js";
import {
  el, icon, qsa, clear, fmtNum, fmtMB, fmtTime, clamp, setBusy,
} from "../core/dom.js";
import { toast, confirmDialog, openModal } from "../core/ui.js";
import { chartShell, lineChart } from "../core/charts.js";

/* ------------------------------ ثوابت ------------------------------ */

const AUDIO_ACCEPT = ".wav,.mp3,.flac,.ogg,.m4a,.aac,.opus,.webm,audio/*";

/* معايير التقييم التسعة (تسميات + شروحات ثنائية اللغة) */
const AXIS_LABELS = {
  speaker_similarity: S("تشابه الهوية", "Identity similarity"),
  timbre_similarity: S("تشابه الطابع", "Timbre similarity"),
  pitch_consistency: S("ثبات النغمة", "Pitch consistency"),
  naturalness: S("الطبيعية", "Naturalness"),
  clarity: S("الوضوح", "Clarity"),
  artifact_score: S("الخلو من العيوب", "Artifact-free"),
  prosody_preservation: S("حفظ الإيقاع", "Prosody preservation"),
  content_preservation: S("حفظ المحتوى", "Content preservation"),
  audio_quality: S("جودة الصوت", "Audio quality"),
};

const AXIS_HINTS = {
  speaker_similarity: S(
    "تشابه كونيّ بين بصمات التحقق من المتحدث — ليس نسبة تطابق",
    "Cosine similarity between speaker-verification embeddings — not a match percentage",
  ),
  timbre_similarity: S(
    "تقارب اللون الطيفي (MFCC/الفورمانت) مع المرجع",
    "Spectral color (MFCC/formant) closeness to the reference",
  ),
  pitch_consistency: S(
    "قرب الطبقة والمدى النغمي من مرجع المتحدث",
    "How close pitch and pitch range are to the speaker reference",
  ),
  naturalness: S(
    "قرب الخصائص الصوتية (HNR/اهتزاز) من طبيعية المتحدث",
    "Closeness of voice characteristics (HNR/jitter) to the speaker's naturalness",
  ),
  clarity: S(
    "احتفاظ التفاصيل الطيفية والنطقية بالمدخل",
    "Retention of the input's spectral and phonetic detail",
  ),
  artifact_score: S(
    "١٥ كاشفًا حقيقيًا للتشوهات (معدني/روبوتي/طنين/تشويش/غيرها)",
    "15 real artifact detectors (metallic/robotic/buzz/noise/etc.)",
  ),
  prosody_preservation: S(
    "حفظ الإيقاع والديناميكية وخط الطبقة مقابل المدخل (ارتباطات حقيقية)",
    "Preservation of rhythm, dynamics and pitch contour vs the input (real correlations)",
  ),
  content_preservation: S(
    "بقاء الكلام نفسه (المدة، البنية، معدل الكلام، البصمات الصوتية)",
    "The same speech remains (duration, structure, speech rate, acoustic fingerprints)",
  ),
  audio_quality: S(
    "نسبة الإشارة للتشويش والمدى الديناميكي",
    "Signal-to-noise ratio and dynamic range",
  ),
};

/* أنماط البحث */
const MODES = {
  quick: {
    label: S("تحسين سريع", "Quick"),
    desc: S(
      "بحث مركّز على الإعدادات الأهم (~12 تجربة) — دقائق قليلة.",
      "Focused search on the most important settings (~12 trials) — a few minutes.",
    ),
    trials: 12,
  },
  advanced: {
    label: S("تحسين متقدم", "Advanced"),
    desc: S(
      "بحث واسع بخوارزمية TPE التكيفية + تحقق على مقاطع منفصلة (~24 تجربة).",
      "Wide search with adaptive TPE + validation on held-out segments (~24 trials).",
    ),
    trials: 24,
  },
  deep: {
    label: S("تحسين عميق", "Deep"),
    desc: S(
      "بحث متعدد المراحل بنطاقات أوسع وتحقق موسّع (~48 تجربة).",
      "Multi-stage search with wider ranges and extended validation (~48 trials).",
    ),
    trials: 48,
  },
};

/* مراحل الجلسة */
const PHASE_LABELS = {
  idle: S("خامل", "Idle"),
  baseline: S("خط الأساس", "Baseline"),
  exploration: S("استكشاف", "Exploration"),
  optimization: S("تحسين", "Optimization"),
  fine_tuning: S("ضبط دقيق", "Fine-tuning"),
  validation: S("تحقق", "Validation"),
  robustness: S("استقرارية", "Robustness"),
  final_selection: S("اختيار نهائي", "Final selection"),
  completed: S("اكتملت", "Completed"),
  stopped: S("أُوقفت", "Stopped"),
  failed: S("فشلت", "Failed"),
  paused: S("متوقفة مؤقتًا", "Paused"),
};
const PHASE_BADGE = { completed: "ok", failed: "bad", stopped: "warn", paused: "warn" };
const END_PHASES = ["completed", "stopped", "failed"];

/* استراتيجيات الاختيار النهائي */
const STRATEGY_LABELS = {
  balanced: {
    label: S("متوازن", "Balanced"),
    hint: S("أعلى نتيجة مركّبة موزونة (بعد التحقق والاستقرارية)", "Highest weighted composite (after validation & robustness)"),
  },
  identity: {
    label: S("الهوية", "Identity"),
    hint: S("أعلى تشابه لهوية المتحدث", "Highest speaker-identity similarity"),
  },
  naturalness: {
    label: S("الطبيعية", "Naturalness"),
    hint: S("أقرب صوت لطبيعية المتحدث الأصلي", "Closest to the original speaker's naturalness"),
  },
  clarity: {
    label: S("الوضوح", "Clarity"),
    hint: S("أوضح نطقًا وأقل فقدًا للتفاصيل", "Clearest articulation with least detail loss"),
  },
};
const STRATEGY_KEYS = ["balanced", "identity", "naturalness", "clarity"];

/* أنواع مقاطع الاستقرارية */
const PROBE_LABELS = {
  normal: S("عادي", "normal"),
  short: S("قصير", "short"),
  long: S("طويل", "long"),
  quiet: S("هادئ", "quiet"),
  loud: S("مرتفع", "loud"),
  voiced_heavy: S("غني بالأصوات", "voiced-heavy"),
  unvoiced_heavy: S("غير منطوق", "unvoiced-heavy"),
};

/* أصناف التشخيص */
const DIAG_CLASS_LABELS = {
  inference_parameters: S("معاملات الاستدلال", "Inference parameters"),
  reference_data: S("بيانات مرجعية", "Reference data"),
  input_audio: S("صوت الدخل", "Input audio"),
  model_quality: S("جودة النموذج", "Model quality"),
  evaluation_models: S("نماذج التقييم", "Evaluation models"),
};

/* ألوان سلاسل الرسم */
const CHART_COLORS = {
  composite: "#5aa2e8",
  speaker: "#8fd48f",
  clarity: "#e0a13c",
  naturalness: "#c792ea",
  artifact: "#e05c5c",
};

const BLIND_NAMES = [
  S("النسخة أ", "Version A"), S("النسخة ب", "Version B"), S("النسخة ج", "Version C"),
  S("النسخة د", "Version D"), S("النسخة هـ", "Version E"), S("النسخة و", "Version F"),
];

/* ------------------------------ الحالة ------------------------------ */

const state = {
  models: [],
  loadedModel: null,
  profiles: [],
  samples: [],
  samplesFromDataset: false,
  datasetDir: null,
  showAllSamples: false,
  autoAnalyzedModels: new Set(),
  inputAudios: [],        // [{file, path, duration}]
  settings: null,         // /convert/settings
  capabilities: null,
  mode: "advanced",
  weights: null,
  results: null,
  strategy: "balanced",   // استراتيجية التطبيق المختارة
  blindMode: false,
  lastSessionId: null,
  activeSessionId: null,
  endedSessionId: null,
  wasActive: false,
  lastProfileAnalysis: null,
  blindPair: null,
  blindReveal: null,
};

const ui = {};
const objectUrls = [];    // روابط blob لإلغاؤها عند المغادرة
let chartHandle = null;
let pollTimer = null;
let statusTimer = null;
let statusBusy = false;

/* ------------------------------ أدوات بناء صغيرة ------------------------------ */

function buildCard(ico, title, { id = "", cls = "", hidden = false, tools = [] } = {}) {
  const body = el("div", { class: "card-body" });
  const box = el("div", { class: `card${cls ? ` ${cls}` : ""}${hidden ? " hidden" : ""}`, id: id || null }, [
    el("div", { class: "card-head" }, [
      el("div", { class: "card-title" }, [
        el("span", { class: "card-ico" }, [icon(ico, 17)]),
        title,
      ]),
      el("div", { class: "card-tools" }, tools),
    ]),
    body,
  ]);
  return { box, body };
}

function sectionTitle(text) {
  return el("h3", { class: "small muted", style: "margin:14px 0 0" }, [text]);
}

function badge(text, cls = "") {
  return el("span", { class: `badge ${cls}`.trim() }, [text]);
}

function notice(kind, icoName, children) {
  return el("div", { class: `notice ${kind}` }, [
    icon(icoName, 17),
    el("div", { class: "stack tight", style: "gap:4px;min-width:0" }, children),
  ]);
}

function bullets(items, cls = "small muted") {
  return el("ul", {
    class: cls,
    style: "margin:0;padding-inline-start:22px;display:flex;flex-direction:column;gap:3px",
  }, (items || []).map((t) => el("li", {}, [t])));
}

function enc(v) {
  return encodeURIComponent(String(v ?? ""));
}

/* ------------------------------ بناء الصفحة ------------------------------ */

const root = initShell();

root.append(
  /* ترويسة الصفحة + إخلاء المسؤولية الإلزامي */
  el("div", { class: "page-head" }, [
    el("div", { class: "page-head-text" }, [
      el("div", { class: "page-title" }, [
        el("span", { class: "title-ico" }, [icon("brain", 22)]),
        S("التحسين الذكي", "AI Optimizer"),
      ]),
      el("div", { class: "page-sub" }, [
        S(
          "حلقة تحسين مغلقة: بصمة متحدث مرجعية، بحث تلقائي متعدد المعايير، تحقق مستقل على مقاطع منفصلة، ثم تطبيق آمن للإعدادات على محرك RVC v2.",
          "A closed optimization loop: reference speaker fingerprint, automated multi-criteria search, independent held-out validation, then safe settings application to the RVC v2 engine.",
        ),
      ]),
    ]),
    el("div", { class: "page-actions" }, [
      el("span", { class: "badge brand" }, ["RVC v2"]),
      el("a", { class: "btn ghost sm", href: "/convert" }, [icon("wave", 14), S("التحويل", "Convert")]),
    ]),
  ]),

  notice("info", "info", [
    el("div", {}, [
      S(
        "كل الدرجات مقاييس نسبية داخل نطاق البحث الحالي وليست نسبة تطابق حقيقية. تشابه الهوية هو تشابه كوني (cosine) بين بصمات التحقق من المتحدث — وليس نسبة مئوية. راجع «ملاحظات الموثوقية» في النتائج.",
        "All scores are relative measures within the current search space — not true match percentages. Identity similarity is the cosine similarity between speaker-verification embeddings — not a percentage. See the reliability notes in the results.",
      ),
    ]),
  ]),
);

/* ---- بطاقة المحرك ---- */
const engineTools = [
  el("a", { class: "btn ghost sm", href: "/models" }, [icon("layers", 14), S("النماذج", "Models")]),
];
const engineCard = buildCard("bolt", S("المحرك والنموذج", "Engine & Model"), { id: "opt-engine", tools: engineTools });
ui.engine = engineCard.box;
ui.engineBody = engineCard.body;

/* ---- بطاقتا المدخلات والإعداد ---- */
const inputsCard = buildCard("upload", S("المدخلات والملف المرجعي", "Inputs & Reference"), { id: "opt-inputs" });
const configCard = buildCard("puzzle", S("إعداد التحسين", "Optimization Setup"), { id: "opt-config" });
ui.inputs = inputsCard.box;
ui.config = configCard.box;

/* ---- بطاقة البث الحية ---- */
const liveSessionBadge = el("span", { class: "badge idle latin", id: "opt-live-session" }, ["—"]);
const liveCard = buildCard("brain", S("لوحة البث الحية", "Live Optimization"), {
  id: "opt-live", hidden: true, tools: [liveSessionBadge],
});
ui.live = liveCard.box;

/* ---- بطاقة النتائج ---- */
const resultsTools = el("div", { class: "row tight", id: "opt-results-tools" }, []);
const resultsCard = buildCard("chart", S("نتائج التحسين", "Optimization Results"), {
  id: "opt-results", cls: "opt-results", hidden: true, tools: [resultsTools],
});
ui.results = resultsCard.box;
ui.resultsTools = resultsTools;

/* ---- بطاقة A/B ---- */
const abCard = buildCard("wave", S("مقارنة استماعية A/B", "A/B Listening Comparison"), { id: "opt-ab", hidden: true });
ui.ab = abCard.box;

/* ---- بطاقة الاختبار الأعمى ---- */
const blindCard = buildCard("heart", S("اختبار A/B أعمى وتفضيلاتك", "Blind A/B Preference Test"), { id: "opt-blind", hidden: true });
ui.blind = blindCard.box;

root.append(
  engineCard.box,
  el("div", { class: "grid cols-2 side" }, [inputsCard.box, configCard.box]),
  liveCard.box,
  resultsCard.box,
  abCard.box,
  blindCard.box,
);

/* ============================================================
   بطاقة المحرك — النموذج المحمّل + المعاملات الحالية + المطبّق
   ============================================================ */

function renderEngineBody() {
  clear(ui.engineBody);
  const settings = state.settings;
  if (!settings) {
    ui.engineBody.append(notice("danger", "alert", [
      el("div", {}, [S("تعذّر جلب حالة المحرك — تحقق من تشغيل الخادم.", "Could not fetch engine status — check the server.")]),
    ]));
    return;
  }
  const engine = settings.engine || {};
  const lm = engine.loaded_model;
  const ready = engine.status === "ready" && lm;

  ui.engineBody.append(
    el("div", { class: "row" }, [
      el("span", { class: `badge ${ready ? "ok" : "warn"} dot` }, [
        ready ? (ENGINE_LABELS[engine.status] || S("جاهز", "Ready")) : S("غير محمّل", "Not loaded"),
      ]),
      lm
        ? el("span", { class: "dim small" }, [
            S("النموذج المحمّل:", "Loaded model:"),
            " ",
            el("span", { class: "latin" }, [`${lm.name} (${(lm.sample_rate || 0) / 1000}kHz)`]),
          ])
        : el("span", { class: "dim small" }, [S("لم يُحمَّل أي نموذج بعد", "No model loaded yet")]),
    ]),
  );

  if (engine.message) {
    ui.engineBody.append(el("div", { class: "small muted latin ltr" }, [engine.message]));
  }

  ui.engineBody.append(renderCurrentParams(settings));
}

function renderCurrentParams(settings) {
  const d = settings.defaults || {};
  const applied = settings.optimizer_applied || null;

  const chips = el("div", { class: "chip-row" }, [
    el("span", { class: "pchip" }, [`pitch: ${d.pitch_shift}`]),
    el("span", { class: "pchip" }, [`f0: ${d.f0_method}`]),
    el("span", { class: "pchip" }, [`index_rate: ${fmtNum(d.index_rate, 2)}`]),
    el("span", { class: "pchip" }, [`filter_radius: ${d.filter_radius}`]),
    el("span", { class: "pchip" }, [`rms_mix: ${fmtNum(d.rms_mix_rate, 2)}`]),
    el("span", { class: "pchip" }, [`protect: ${fmtNum(d.protect, 2)}`]),
  ]);
  if (!applied) return chips;

  const scores = applied.scores || {};
  const stratLabel = STRATEGY_LABELS[applied.strategy]?.label || applied.strategy || "—";
  return el("div", { class: "stack tight" }, [
    chips,
    notice("ok", "check", [
      el("div", {}, [
        S(
          "لهذا النموذج إعدادات محسّنة مطبّقة من المحسّن الذكي",
          "This model has optimizer-applied settings from the AI optimizer",
        ),
        ` — ${S("نقطة مركّبة", "composite")} ${fmtNum(scores.composite ?? 0, 3)}`,
        scores.validated_composite != null
          ? ` · ${S("محقّقة", "validated")} ${fmtNum(scores.validated_composite, 3)}`
          : "",
        `. ${S("الاستراتيجية:", "Strategy:")} ${stratLabel}.`,
      ]),
    ]),
  ]);
}

async function refreshEngineCard() {
  try {
    state.settings = await get("/convert/settings");
    const lm = state.settings.engine?.loaded_model;
    state.loadedModel = lm ? lm.name : null;
    if (lm && ui.model && [...ui.model.options].some((o) => o.value === lm.name)) {
      ui.model.value = lm.name;
    }
  } catch (err) {
    toast(err.message, "error");
    return;
  }
  renderEngineBody();
  updateStartButton();
}

/* ============================================================
   بطاقة المدخلات — النموذج / الملف المرجعي / العينات / الدخل
   ============================================================ */

function buildInputsBody() {
  const body = inputsCard.body;

  /* النموذج */
  ui.model = el("select", { class: "select grow", id: "opt-model" });
  ui.loadModel = el("button", { class: "btn", type: "button", id: "opt-load-model" }, [
    icon("cpu", 14), S("تحميل", "Load"),
  ]);
  body.append(el("div", { class: "field" }, [
    el("label", { for: "opt-model" }, [S("نموذج RVC v2", "RVC v2 model")]),
    el("div", { class: "row", style: "flex-wrap:wrap" }, [ui.model, ui.loadModel]),
    el("span", { class: "hint" }, [
      S(
        "يُحمَّل النموذج (PTH + فهرس INDEX) في المحرك نفسه المستخدم للتحويل والتحسين.",
        "The model (PTH + INDEX) loads into the very engine used for conversion and optimization.",
      ),
    ]),
  ]));

  /* الملف المرجعي */
  ui.profile = el("select", { class: "select grow", id: "opt-profile" });
  ui.profileNew = el("input", {
    type: "text", class: "input grow", id: "opt-profile-new",
    placeholder: S("اسم ملف جديد…", "new profile name…"),
    style: "max-width:180px",
  });
  ui.profileDelete = el("button", {
    class: "btn ghost", type: "button", id: "opt-profile-delete",
    title: S("حذف الملف المرجعي المحدد وعيناته", "Delete the selected profile and its samples"),
  }, [icon("trash", 14)]);
  body.append(el("div", { class: "field" }, [
    el("label", { for: "opt-profile" }, [
      S("الملف المرجعي للمتحدث — ", "Reference speaker profile — "),
      el("span", { class: "latin" }, ["Reference profile"]),
    ]),
    el("div", { class: "row", style: "flex-wrap:nowrap" }, [ui.profile, ui.profileNew, ui.profileDelete]),
    el("span", { class: "hint" }, [
      S(
        "يمكن إنشاء أكثر من ملف مرجعي للنموذج نفسه — كل ملف يُحفظ مستقلًا ولا يُستخدم مع نموذج آخر.",
        "Multiple reference profiles can exist per model — each is stored independently and never used with another model.",
      ),
    ]),
  ]));

  /* العينات المرجعية */
  ui.refUpload = el("button", { class: "btn block", type: "button", id: "opt-ref-upload" }, [
    icon("upload", 15), " ", S("إضافة عينات (يفضل 2-5 عينات متنوعة، ≥ 3 ثوانٍ لكل عينة)", "Add samples (2-5 varied ones recommended, ≥ 3s each)"),
  ]);
  ui.refFiles = el("input", { type: "file", accept: AUDIO_ACCEPT, multiple: true, id: "opt-ref-files", class: "hidden" });
  ui.refList = el("div", { class: "stack tight", id: "opt-ref-list" });
  ui.analyze = el("button", { class: "btn primary", type: "button", id: "opt-analyze" }, [
    icon("wave", 15), " ", S("تحليل العينات وبناء بصمة المتحدث", "Analyze samples & build speaker fingerprint"),
  ]);
  ui.profileStatus = el("div", { id: "opt-profile-status" });
  body.append(el("div", { class: "field" }, [
    el("label", {}, [S("عينات مرجعية نظيفة من صوت المتحدث الأصلي", "Clean reference samples of the original speaker")]),
    ui.refUpload, ui.refFiles, ui.refList,
    el("div", { class: "row mt-2" }, [ui.analyze]),
    ui.profileStatus,
  ]));

  /* الصوت المراد تحويله */
  ui.inputUpload = el("button", { class: "btn grow", type: "button", id: "opt-input-upload" }, [
    icon("upload", 15), " ", S("اختيار ملف/ملفات صوتية للتحسين", "Choose audio file(s) to optimize"),
  ]);
  ui.inputRecord = el("button", { class: "btn grow", type: "button", id: "opt-input-record" }, [
    icon("mic", 15), " ", S("التسجيل المباشر", "Direct recording"),
  ]);
  ui.inputFile = el("input", { type: "file", accept: AUDIO_ACCEPT, multiple: true, id: "opt-input-file", class: "hidden" });
  ui.inputInfo = el("div", { id: "opt-input-info", class: "stack tight" });
  body.append(el("div", { class: "field" }, [
    el("label", {}, [
      S("الصوت المراد تحويله (رفع ملفات أو تسجيل مباشر — يُفضّل 3+)", "Audio to convert (upload files or direct mic record)"),
    ]),
    el("div", { class: "row", style: "gap:8px;flex-wrap:wrap" }, [ui.inputUpload, ui.inputRecord]),
    ui.inputFile, ui.inputInfo,
    el("span", { class: "hint" }, [
      S(
        "تسجيلات متعددة ⇒ تقسيم ملف-بملف للأدوار (بحث/تحقق/اختبار نهائي) — أقوى ضد التخصيص الزائد على تسجيل واحد.",
        "Multiple recordings ⇒ per-file role split (search/validation/final test) — stronger protection against overfitting to a single recording.",
      ),
    ]),
  ]));
}

/* ============================================================
   بطاقة الإعداد — النمط / الميزانية / الأوزان / البدء
   ============================================================ */

function buildConfigBody() {
  const body = configCard.body;

  /* بطاقات النمط */
  const modeGrid = el("div", {
    class: "grid",
    style: "gap:10px;grid-template-columns:repeat(auto-fit,minmax(132px,1fr))",
  },
    Object.entries(MODES).map(([id, m]) => el("div", {
      class: `opt-mode-card${id === state.mode ? " active" : ""}`,
      dataset: { mode: id },
      role: "button", tabindex: "0",
    }, [
      el("div", { class: "om-title" }, [m.label]),
      el("div", { class: "om-sub" }, [m.desc]),
    ])));
  ui.modeCards = modeGrid;
  body.append(el("div", { class: "field" }, [
    el("label", {}, [S("نمط البحث", "Search mode")]),
    modeGrid,
  ]));

  /* الميزانية والزمن */
  ui.trials = el("input", { type: "number", min: "4", max: "400", step: "1", value: "24", class: "input", id: "opt-trials" });
  ui.timeBudget = el("input", { type: "number", min: "0", max: "1440", step: "1", value: "0", class: "input", id: "opt-timebudget" });
  body.append(el("div", { class: "row" }, [
    el("div", { class: "field grow" }, [
      el("label", { for: "opt-trials" }, [S("عدد التجارب (الميزانية)", "Trials (budget)")]),
      ui.trials,
    ]),
    el("div", { class: "field grow" }, [
      el("label", { for: "opt-timebudget" }, [S("حد زمني بالدقائق (0 = بلا حد)", "Time budget in minutes (0 = unlimited)")]),
      ui.timeBudget,
    ]),
  ]));

  /* الخوارزمية والمُضمِّر */
  ui.strategy = el("select", { class: "select", id: "opt-strategy" }, [
    el("option", { value: "auto", selected: true }, [
      S("تلقائي — Optuna TPE عند توفره، وإلا البحث التكيفي المدمج", "Auto — Optuna TPE when available, else built-in adaptive search"),
    ]),
    el("option", { value: "optuna" }, ["Optuna TPE / Bayesian"]),
    el("option", { value: "builtin" }, [S("البحث التكيفي المدمج (coarse-to-fine)", "Built-in adaptive search (coarse-to-fine)")]),
  ]);
  ui.embedder = el("select", { class: "select", id: "opt-embedder" }, [
    el("option", { value: "auto", selected: true }, [S("تلقائي — WavLM + ECAPA معًا عند الإمكان", "Auto — WavLM + ECAPA together when possible")]),
    el("option", { value: "wavlm" }, ["WavLM x-vector"]),
    el("option", { value: "ecapa" }, ["ECAPA-TDNN"]),
    el("option", { value: "both" }, [S("كلاهما (أدق موثوقية)", "Both (most reliable)")]),
  ]);
  body.append(el("div", { class: "row" }, [
    el("div", { class: "field grow" }, [
      el("label", { for: "opt-strategy" }, [S("خوارزمية البحث", "Search algorithm")]),
      ui.strategy,
    ]),
    el("div", { class: "field grow" }, [
      el("label", { for: "opt-embedder" }, [S("نموذج بصمة المتحدث", "Speaker embedding model")]),
      ui.embedder,
    ]),
  ]));

  /* سياسة النغمة */
  ui.pitch = el("select", { class: "select", id: "opt-pitch" }, [
    el("option", { value: "preserve", selected: true }, [S("المحافظة على طبقة الصوت الأصلية (بدون انزياح)", "Preserve original pitch (no shift)")]),
    el("option", { value: "auto" }, [S("تلقائي — محاذاة الطبقة لوسيط مرجع المتحدث", "Auto — align pitch to the reference median")]),
    el("option", { value: "range" }, [S("بحث ضمن نطاق آمن محدد", "Search within a specified safe range")]),
  ]);
  ui.pitchMin = el("input", { type: "number", min: "-24", max: "0", step: "1", value: "-6", class: "input", id: "opt-pitch-min" });
  ui.pitchMax = el("input", { type: "number", min: "0", max: "24", step: "1", value: "6", class: "input", id: "opt-pitch-max" });
  ui.pitchRangeRow = el("div", { class: "row hidden", id: "opt-pitch-range-row" }, [
    el("div", { class: "field grow" }, [
      el("label", { for: "opt-pitch-min" }, [S("أدنى نصف نغمة", "Min semitone")]),
      ui.pitchMin,
    ]),
    el("div", { class: "field grow" }, [
      el("label", { for: "opt-pitch-max" }, [S("أقصى نصف نغمة", "Max semitone")]),
      ui.pitchMax,
    ]),
  ]);
  body.append(
    el("div", { class: "field" }, [
      el("label", { for: "opt-pitch" }, [S("سياسة طبقة الصوت (Pitch)", "Pitch policy")]),
      ui.pitch,
    ]),
    ui.pitchRangeRow,
  );

  /* طرق f0 */
  ui.f0Methods = el("div", { class: "row tight", id: "opt-f0-methods" });
  body.append(el("div", { class: "field" }, [
    el("label", {}, [S("طرق استخراج الطبقة المشمولة بالبحث", "Pitch extraction methods included in the search")]),
    ui.f0Methods,
    el("span", { class: "hint" }, [S("تُعرض فقط الطرق المتاحة فعليًا في هذا المحرك.", "Only methods actually available on this engine are shown.")]),
  ]));

  /* الأوزان */
  ui.weightsReset = el("button", { class: "btn ghost sm", type: "button", id: "opt-weights-reset" }, [
    S("استعادة الافتراضي", "Reset defaults"),
  ]);
  ui.weightsList = el("div", { class: "stack tight", id: "opt-weights-list" });
  body.append(el("div", { class: "stack tight" }, [
    el("div", { class: "row between" }, [
      el("label", { class: "bold" }, [S("أوزان معايير التقييم", "Evaluation axis weights")]),
      ui.weightsReset,
    ]),
    ui.weightsList,
    el("span", { class: "hint" }, [
      S(
        "هوية المتحدث لها الوزن الأكبر افتراضيًا. الأوزان تُطبَّع تلقائيًا؛ صفر يعني تجاهل المعيار.",
        "Identity carries the largest weight by default. Weights are normalized automatically; zero ignores the axis.",
      ),
    ]),
  ]));

  /* خيارات المعالجة */
  ui.normalize = el("input", { type: "checkbox", id: "opt-normalize", checked: true });
  ui.denoise = el("input", { type: "checkbox", id: "opt-denoise" });
  body.append(el("div", { class: "row" }, [
    el("label", { class: "check" }, [ui.normalize, el("span", {}, [S("توحيد مستوى الخرج", "Normalize output level")])]),
    el("label", { class: "check" }, [ui.denoise, el("span", {}, [S("إزالة ضجيج مسبقة (يفضّل إبقاؤها موحدة بين التجارب)", "Pre-denoise (best kept constant across trials)")])]),
  ]));

  /* زر البدء */
  ui.start = el("button", { class: "btn primary block", type: "button", id: "opt-start", disabled: true }, [
    icon("play", 16), " ", S("بدء التحسين الذكي", "Start AI optimization"),
  ]);
  body.append(ui.start);
}

/* ============================================================
   بطاقة البث الحية
   ============================================================ */

function buildLiveBody() {
  const body = liveCard.body;

  ui.phase = el("span", { class: "badge idle dot", id: "opt-phase" }, ["—"]);
  ui.progressNum = el("span", { class: "latin", id: "opt-progress-num" }, ["0%"]);
  ui.trialsCount = el("span", { class: "latin", id: "opt-live-trials" }, ["0 / 0"]);
  ui.progressBar = el("span", { class: "bar", id: "opt-progress-bar", style: "width:0%" });
  ui.elapsed = el("span", { class: "small muted nowrap", id: "opt-elapsed" }, ["—"]);

  body.append(
    el("div", { class: "row", style: "flex-wrap:nowrap" }, [
      ui.phase,
      el("div", { class: "grow" }, [
        el("div", { class: "bar-label" }, [
          el("span", { class: "row tight", style: "gap:10px" }, [S("التقدم", "Progress"), ui.trialsCount]),
          ui.progressNum,
        ]),
        el("div", { class: "progress" }, [ui.progressBar]),
      ]),
      ui.elapsed,
    ]),
  );

  ui.message = el("p", { class: "small muted", id: "opt-message", style: "margin:2px 0" }, ["…"]);
  body.append(ui.message);

  ui.currentTrial = el("div", { class: "chip-row", id: "opt-current-trial" }, ["—"]);
  body.append(el("div", { class: "stack tight" }, [
    el("div", { class: "small muted" }, [S("التجربة الحالية", "Current trial")]),
    ui.currentTrial,
  ]));

  ui.liveBest = el("div", { class: "axis-grid", id: "opt-live-best" });
  body.append(el("div", { class: "stack tight" }, [
    el("div", { class: "small muted" }, [S("أفضل نتيجة حتى الآن", "Best result so far")]),
    ui.liveBest,
  ]));

  ui.resources = el("div", { class: "tiles", id: "opt-resources" });
  body.append(ui.resources);

  ui.pause = el("button", { class: "btn", type: "button", id: "opt-pause" }, [icon("pause", 14), " ", S("إيقاف مؤقت", "Pause")]);
  ui.resume = el("button", { class: "btn hidden", type: "button", id: "opt-resume" }, [icon("play", 14), " ", S("استكمال", "Resume")]);
  ui.cancel = el("button", { class: "btn danger", type: "button", id: "opt-cancel" }, [icon("stop", 14), " ", S("إلغاء", "Cancel")]);
  body.append(el("div", { class: "row" }, [
    ui.pause,
    ui.resume,
    ui.cancel,
    el("span", { class: "hint" }, [
      S(
        "الحالة تُحفظ بعد كل تجربة — الإيقاف أو إعادة التشغيل لا يضيّع النتائج.",
        "State is saved after every trial — pausing or restarting loses no results.",
      ),
    ]),
  ]));
}

/* ============================================================
   بطاقة النتائج + A/B + الاختبار الأعمى (هياكل)
   ============================================================ */

function buildResultsBody() {
  ui.resultsBody = el("div", { class: "stack", id: "opt-results-body" });
  resultsCard.body.append(ui.resultsBody);
}

function buildABBody() {
  ui.abPlay = el("button", { class: "btn sm", type: "button", id: "opt-ab-play" }, [icon("play", 14), " ", S("تشغيل متزامن", "Play all synced")]);
  ui.abStop = el("button", { class: "btn sm", type: "button", id: "opt-ab-stop" }, [icon("stop", 14), " ", S("إيقاف الكل", "Stop all")]);
  ui.abLoop = el("input", { type: "checkbox", id: "opt-ab-loop" });
  ui.abBlind = el("input", { type: "checkbox", id: "opt-ab-blind" });
  ui.abReveal = el("button", { class: "btn ghost sm hidden", type: "button", id: "opt-ab-reveal" }, [
    icon("eye", 14), " ", S("كشف التسميات", "Reveal labels"),
  ]);
  ui.abGrid = el("div", { class: "grid side", id: "opt-ab-grid" });

  abCard.body.append(
    el("div", { class: "row" }, [
      ui.abPlay, ui.abStop,
      el("label", { class: "check" }, [ui.abLoop, el("span", {}, [S("تكرار تلقائي", "Auto-repeat")])]),
      el("label", { class: "check" }, [ui.abBlind, el("span", {}, [S("وضع Blind A/B (إخفاء التسميات)", "Blind A/B mode (hide labels)")])]),
      ui.abReveal,
    ]),
    ui.abGrid,
  );
}

function buildBlindBody() {
  ui.blindNew = el("button", { class: "btn primary", type: "button", id: "opt-blind-new" }, [
    icon("heart", 15), " ", S("إنشاء زوج مقارنة أعمى جديد", "Create a new blind pair"),
  ]);
  ui.blindBody = el("div", { class: "stack", id: "opt-blind-body" });

  blindCard.body.append(
    el("p", { class: "small muted", style: "margin:0" }, [
      S(
        "المقاييس الحسابية ليست بديلًا كاملًا عن الاستماع. اختر — دون رؤية الإعدادات — النسخة الأقرب لصوت المتحدث المرجعي، وسيُحفظ تفضيلك ويربَط بالإعدادات، ويُستخدم (بشكل معلن ومحدود) في التوصية المدمجة. المقاييس الموضوعية لا تُعدّل أبدًا.",
        "Computational metrics are not a full substitute for listening. Choose — without seeing the settings — the version closest to the reference speaker; your preference is saved, linked to the settings, and used (openly and limited) in the combined recommendation. Objective metrics are never modified.",
      ),
    ]),
    el("div", { class: "row" }, [ui.blindNew]),
    ui.blindBody,
  );
}

/* بناء كل الأجسام */
buildInputsBody();
buildConfigBody();
buildLiveBody();
buildResultsBody();
buildABBody();
buildBlindBody();

/* ============================================================
   عناصر مشتركة: شرائح المعاملات / بلاطات المحاور / الموارد
   ============================================================ */

function paramChips(params, number) {
  const chips = [];
  if (number !== undefined && number !== null) {
    chips.push(badge(S(`تجربة ${number}`, `Trial ${number}`), "brand"));
  }
  chips.push(
    el("span", { class: "pchip" }, [`f0: ${params.f0_method}`]),
    el("span", { class: "pchip" }, [`index: ${fmtNum(params.index_rate, 2)}`]),
    el("span", { class: "pchip" }, [`filter: ${params.filter_radius}`]),
    el("span", { class: "pchip" }, [`rms: ${fmtNum(params.rms_mix_rate, 2)}`]),
    el("span", { class: "pchip" }, [`protect: ${fmtNum(params.protect, 2)}`]),
  );
  if (params.pitch_shift) {
    chips.push(el("span", { class: "pchip" }, [`pitch: ${params.pitch_shift}`]));
  }
  return chips;
}

function axisTile(label, value, key, hero = false) {
  const v = Number(value);
  const lvl = v >= 0.75 ? "ok" : v >= 0.5 ? "mid" : "low";
  const pct = Math.round(clamp(v, 0, 1) * 100);
  return el("div", {
    class: `axis-tile ${lvl}${hero ? " hero" : ""}`,
    title: AXIS_HINTS[key] || label,
  }, [
    el("div", { class: "ax-label" }, [label]),
    el("div", { class: "ax-value" }, [fmtNum(v, 3)]),
    el("div", { class: "ax-bar" }, [el("span", { style: `width:${pct}%` })]),
  ]);
}

function renderAxisTiles(container, axes, composite) {
  clear(container);
  if (composite !== undefined && composite !== null) {
    container.append(axisTile(S("النتيجة المركّبة", "Composite"), composite, "composite", true));
  }
  for (const [key, label] of Object.entries(AXIS_LABELS)) {
    const v = axes?.[key];
    if (v === undefined || v === null) continue;
    container.append(axisTile(label, v, key));
  }
}

function renderResources(container, r) {
  clear(container);
  const rows = [];
  if (r.cpu_percent !== undefined && r.cpu_percent !== null) {
    rows.push(["CPU", `${fmtNum(r.cpu_percent, 0)}%`]);
  }
  if (r.ram_used_mb) {
    rows.push([S("الذاكرة", "RAM"), `${fmtMB(r.ram_used_mb)} / ${fmtMB(r.ram_total_mb)}`]);
  }
  if (r.vram_used_mb !== undefined) {
    rows.push(["VRAM", r.vram_used_mb !== null ? `${fmtMB(r.vram_used_mb)} / ${fmtMB(r.vram_total_mb)}` : "—"]);
  }
  for (const [k, v] of rows) {
    container.append(el("div", { class: "tile" }, [
      el("span", { class: "t-label" }, [k]),
      el("span", { class: "t-value", style: "font-size:15px" }, [v]),
    ]));
  }
  if (!rows.length) {
    container.append(el("span", { class: "hint", style: "grid-column:1/-1" }, [
      S("لا تتوفر قراءات موارد.", "No resource readings available."),
    ]));
  }
}

/* ============================================================
   تحميل البيانات الأولية
   ============================================================ */

async function loadModels() {
  try {
    state.models = await get("/models");
  } catch (err) {
    state.models = [];
    toast(err.message, "error");
  }
  clear(ui.model);
  if (!state.models.length) {
    ui.model.append(el("option", { value: "" }, [
      S("لا توجد نماذج — أضف نموذجًا من صفحة النماذج", "No models — add one from the Models page"),
    ]));
    ui.model.disabled = true;
    return;
  }
  ui.model.disabled = false;
  for (const m of state.models) {
    const opt = el("option", { value: m.name }, [
      `${m.name} · ${(m.sample_rate || 0) / 1000}kHz · ${m.version || "v2"}${m.index_path ? ` · ${S("فهرس", "index")}` : ""}`,
    ]);
    if (m.name === state.loadedModel) opt.selected = true;
    ui.model.append(opt);
  }
}

async function loadCapabilities() {
  try {
    state.capabilities = await get("/optimizer/capabilities");
  } catch {
    state.capabilities = null;
    return;
  }
  /* خانات طرق f0 */
  clear(ui.f0Methods);
  const methods = state.capabilities.f0_methods || ["rmvpe", "fcpe", "pm"];
  for (const m of methods) {
    ui.f0Methods.append(el("label", { class: "check" }, [
      el("input", { type: "checkbox", value: m, checked: true }),
      el("span", { class: "latin" }, [m]),
    ]));
  }
  /* موثوقية المُضمِّرات */
  const emb = state.capabilities.embedders || {};
  if (emb.reliability === "low") {
    toast(
      S(
        "تنبيه: لا يتوفر أي نموذج بصمة عصبي (WavLM/ECAPA) — تقييم الهوية سيعمل بموثوقية منخفضة.",
        "Warning: no neural embedding model available (WavLM/ECAPA) — identity evaluation will run at low reliability.",
      ),
      "warn", 8000,
    );
  }
  /* أوزان افتراضية */
  if (!state.weights) state.weights = { ...(state.capabilities.weights || {}) };
  renderWeights();
}

function renderWeights() {
  clear(ui.weightsList);
  for (const [key, label] of Object.entries(AXIS_LABELS)) {
    const val = state.weights?.[key] ?? 0;
    const input = el("input", { type: "range", min: "0", max: "0.5", step: "0.01", value: String(val) });
    const num = el("span", { class: "slider-val" }, [fmtNum(val, 2)]);
    input.addEventListener("input", () => {
      state.weights[key] = Number(input.value);
      num.textContent = fmtNum(input.value, 2);
    });
    ui.weightsList.append(el("div", { class: "slider-row", title: AXIS_HINTS[key] || label }, [
      el("label", {}, [label]),
      num,
      input,
    ]));
    input.style.gridColumn = "1 / -1";
  }
}

/* ============================================================
   الملفات المرجعية والعينات
   ============================================================ */

async function refreshProfiles() {
  const model = ui.model.value;
  state.profiles = [];
  clear(ui.profile);
  if (!model) {
    ui.profile.append(el("option", { value: "default" }, ["default"]));
    await refreshSamples();
    updateStartButton();
    return;
  }
  try {
    const data = await get(`/optimizer/profiles?model_name=${enc(model)}`);
    state.profiles = data.profiles || [];
  } catch {
    state.profiles = [];
  }
  const names = new Set(state.profiles.map((p) => p.name));
  names.add("default");
  for (const name of names) {
    ui.profile.append(el("option", { value: name }, [name]));
  }
  await refreshSamples();
  updateStartButton();
}

async function refreshSamples() {
  const model = ui.model.value;
  const profile = ui.profile.value || "default";
  clear(ui.refList);
  state.samples = [];
  state.samplesFromDataset = false;
  state.datasetDir = null;
  if (!model) return;
  try {
    const data = await get(
      `/optimizer/reference-samples?model_name=${enc(model)}&profile_name=${enc(profile)}`);
    state.samples = data.samples || [];
    state.samplesFromDataset = Boolean(data.from_dataset);
    state.datasetDir = data.dataset_dir || null;
  } catch { /* قائمة فارغة مقبولة */ }
  if (!state.samples.length) {
    ui.refList.append(el("span", { class: "hint" }, [
      S("لا عينات محفوظة بعد لهذا الملف المرجعي.", "No samples stored for this reference profile yet."),
    ]));
    return;
  }
  if (state.samplesFromDataset) {
    ui.refList.append(notice("ok", "wave", [
      el("div", { class: "small" }, [
        S(
          `صوت المتحدث الأصلي الافتراضي: جميع أصوات قسم البيانات (${state.samples.length} ملف)`,
          `Default original speaker: all training dataset audio (${state.samples.length} files)`,
        ),
      ]),
      state.datasetDir
        ? el("div", { class: "small muted latin ltr" }, [state.datasetDir])
        : null,
    ]));
  }
  const limit = state.showAllSamples ? state.samples.length : 12;
  const visible = state.samples.slice(0, limit);
  for (const s of visible) {
    ui.refList.append(sampleRow(s, model, profile));
  }
  if (state.samples.length > 12) {
    const toggleBtn = el("button", { class: "btn ghost sm", type: "button" }, [
      state.showAllSamples
        ? S("طي القائمة", "Show fewer")
        : S(`عرض كل العينات (${state.samples.length})`, `Show all ${state.samples.length} samples`),
    ]);
    toggleBtn.addEventListener("click", () => {
      state.showAllSamples = !state.showAllSamples;
      refreshSamples();
    });
    ui.refList.append(toggleBtn);
  }
  const hasAnalyzedProfile = state.profiles.some((p) => p.name === profile && p.n_samples > 0);
  if (state.samplesFromDataset && profile === "default" && !hasAnalyzedProfile && !state.autoAnalyzedModels.has(model)) {
    state.autoAnalyzedModels.add(model);
    await analyzeReference({ silent: true });
  }
}

function sampleRow(s, model, profile) {
  const isDataset = s.source === "dataset";
  const audioEl = el("audio", {
    controls: true, preload: "metadata", class: "hidden", style: "width:100%",
    src: audioUrl(
      `/optimizer/reference-samples/audio?model_name=${enc(model)}&profile_name=${enc(profile)}&sample_id=${enc(s.id)}`),
  });
  const playBtn = el("button", { class: "btn ghost sm", type: "button", title: S("استماع", "Listen") }, [icon("play", 14)]);
  playBtn.addEventListener("click", () => {
    const wasOpen = !audioEl.classList.contains("hidden");
    for (const a of qsa("audio", ui.refList)) { a.classList.add("hidden"); a.pause(); }
    if (wasOpen) return;
    audioEl.classList.remove("hidden");
    audioEl.play().catch(() => {});
  });
  const delBtn = isDataset
    ? badge(S("بيانات التدريب", "dataset"), "brand")
    : el("button", {
        class: "btn ghost sm", type: "button", title: S("حذف العينة", "Delete sample"),
      }, [icon("trash", 13)]);
  if (!isDataset) {
    delBtn.addEventListener("click", async () => {
      setBusy(delBtn, true);
      try {
        await del(
          `/optimizer/reference-samples/${enc(s.id)}?model_name=${enc(model)}&profile_name=${enc(profile)}`);
        await refreshSamples();
        updateStartButton();
        toast(S("حُذفت العينة.", "Sample deleted."), "ok");
      } catch (err) {
        toast(err.message, "error");
      } finally {
        setBusy(delBtn, false);
      }
    });
  }
  return el("div", { class: "audio-row" }, [
    el("div", { class: "audio-label" }, [
      el("span", { class: "row tight", style: "gap:6px;min-width:0" }, [
        playBtn,
        el("span", {
          class: "small", title: s.file,
          style: "overflow:hidden;text-overflow:ellipsis;white-space:nowrap",
        }, [s.file]),
      ]),
      el("span", { class: "row tight", style: "gap:6px" }, [
        el("span", { class: "small muted latin", title: fmtTime(s.created_at) }, [fmtMB(s.size_mb)]),
        delBtn,
      ]),
    ]),
    audioEl,
  ]);
}

function profileSelection() {
  const sel = ui.profile.value;
  const fresh = (ui.profileNew.value || "").trim();
  return (fresh && fresh !== sel) ? fresh.replace(/\s+/g, "_") : sel;
}

async function uploadReferenceSamples(files) {
  const model = ui.model.value;
  if (!model) { toast(S("اختر نموذجًا أولًا.", "Choose a model first."), "warn"); return; }
  const profile = profileSelection();
  let ok = 0;
  for (const f of files) {
    const form = new FormData();
    form.append("file", f, f.name);
    form.append("model_name", model);
    form.append("profile_name", profile);
    try {
      await postForm("/optimizer/reference-samples", form);
      ok += 1;
    } catch (err) {
      toast(`${f.name}: ${err.message}`, "error");
    }
  }
  if (ok) {
    toast(S(`تم حفظ ${ok} عينة مرجعية في الملف «${profile}».`, `Stored ${ok} reference sample(s) in profile "${profile}".`), "ok");
  }
  await refreshSamples();
  updateStartButton();
}

async function analyzeReference({ silent = false } = {}) {
  const model = ui.model.value;
  const profile = profileSelection();
  if (!model) { if (!silent) toast(S("اختر نموذجًا أولًا.", "Choose a model first."), "warn"); return; }
  if (!state.samples.length) {
    if (!silent) toast(S("أضف عينة مرجعية واحدة على الأقل.", "Add at least one reference sample."), "warn");
    return;
  }
  setBusy(ui.analyze, true, S("جارٍ تحليل جميع الأصوات…", "Analyzing all voices…"));
  try {
    const result = await post(
      `/optimizer/analyze-reference?model_name=${enc(model)}&profile_name=${enc(profile)}`);
    renderProfileStatus(result);
    ui.profileNew.value = "";
    /* الملف صار موجودًا لدى الخادم — حدّث القائمتين (زر البدء يشترط ملفًا محلّلًا) */
    await refreshProfiles();
    ui.profile.value = profile;
    updateStartButton();
    if (!silent) {
      toast(S("اكتمل تحليل العينات وبناء بصمة المتحدث.", "Sample analysis and speaker fingerprint completed."), "ok");
    }
  } catch (err) {
    if (!silent) toast(err.message, "error", 9000);
  } finally {
    setBusy(ui.analyze, false);
  }
}

function renderProfileStatus(result) {
  clear(ui.profileStatus);
  const rel = result.reliability || {};
  const levelClass = rel.level === "ok" ? "ok" : rel.level === "low" ? "warn" : rel.level === "empty" ? "bad" : "warn";
  const levelText = {
    ok: S("جيدة", "good"),
    low: S("منخفضة", "low"),
    warn: S("تحتاج مراجعة", "needs review"),
    empty: S("فارغة", "empty"),
  }[rel.level] || rel.level || "—";
  ui.profileStatus.append(notice(rel.level === "low" ? "warn" : "ok", "info", [
    el("div", { class: "row tight" }, [
      el("span", {}, [
        S("بصمة المتحدث جاهزة:", "Speaker fingerprint ready:"),
        " ",
        el("b", {}, [String(result.n_samples ?? 0)]),
        ` ${S("عينة", "samples")} · ${S("الموثوقية:", "reliability:")}`,
      ]),
      badge(levelText, levelClass),
    ]),
    (rel.notes || []).length ? bullets(rel.notes) : null,
  ]));
  state.lastProfileAnalysis = result;
}

/* ============================================================
   اختيار صوت الدخل + فحص المدد
   ============================================================ */

function encodeWavFile(chunks, sampleRate, filename) {
  let totalLen = 0;
  for (const c of chunks) totalLen += c.length;
  const buffer = new ArrayBuffer(44 + totalLen * 2);
  const view = new DataView(buffer);
  const writeStr = (off, str) => {
    for (let i = 0; i < str.length; i += 1) view.setUint8(off + i, str.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + totalLen * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, totalLen * 2, true);
  let offset = 44;
  for (const chunk of chunks) {
    for (let i = 0; i < chunk.length; i += 1) {
      const s = clamp(chunk[i], -1, 1);
      view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      offset += 2;
    }
  }
  const blob = new Blob([buffer], { type: "audio/wav" });
  return new File([blob], filename, { type: "audio/wav" });
}

function openDirectRecordModal() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    toast(
      S(
        "يتطلب التسجيل المباشر صلاحية الميكروفون (متاح على HTTPS أو localhost).",
        "Direct recording requires microphone access (available on HTTPS or localhost).",
      ),
      "error",
    );
    return;
  }

  const TARGET_SPEECH_S = 10.0;
  const MIN_TOTAL_S = 4.0;
  const FALLBACK_TOTAL_S = 22.0;
  const HARD_MAX_S = 25.0;

  let stream = null;
  let audioCtx = null;
  let sourceNode = null;
  let procNode = null;
  let gainNode = null;
  let countdownTimer = null;
  let phase = "ready"; // ready | counting | recording | done
  let closed = false;
  let pcmChunks = [];
  let noiseSamples = [];
  let speechThreshold = 0.015;
  let speechSec = 0;
  let totalSec = 0;
  let hangoverSec = 0;

  const stageBig = el("div", { class: "opt-rec-big", id: "opt-rec-big" }, [
    S("جاهز للتسجيل", "Ready to record"),
  ]);
  const stageMsg = el("div", { class: "small muted", id: "opt-rec-msg" }, [
    S(
      "اضغط «بدء التسجيل» للعد التنازلي من 3 ثم تحدّث بشكل طبيعي — سيتوقف التسجيل تلقائيًا بعد أخذ القدر المطلوب.",
      "Press Start Recording for a 3-second countdown, then speak naturally — capture stops automatically once enough speech is taken.",
    ),
  ]);
  const stageBox = el("div", { class: "opt-rec-stage", id: "opt-rec-stage" }, [stageBig, stageMsg]);

  const progressText = el("span", { class: "latin", id: "opt-rec-pct" }, ["0.0 / 10.0s"]);
  const progressFill = el("div", { class: "fill", id: "opt-rec-progress", style: "width:0%" });
  const meterPct = el("span", { class: "latin" }, ["0%"]);
  const meterFill = el("div", { class: "meter-fill", id: "opt-rec-meter", style: "width:0%" });
  const previewAudio = el("audio", { controls: true, class: "hidden", style: "width:100%" });

  const startBtn = el("button", { class: "btn primary", type: "button", id: "opt-rec-start" }, [
    icon("mic", 15), " ", S("بدء التسجيل", "Start recording"),
  ]);
  const cancelBtn = el("button", { class: "btn ghost", type: "button", id: "opt-rec-cancel" }, [
    S("إلغاء", "Cancel"),
  ]);

  const content = el("div", { class: "stack" }, [
    stageBox,
    el("div", {}, [
      el("div", { class: "progress-label" }, [
        el("span", {}, [S("القدر المأخوذ للتحسين الذكي", "Captured amount for optimization")]),
        progressText,
      ]),
      el("div", { class: "progress" }, [progressFill]),
    ]),
    el("div", { class: "meter" }, [
      el("div", { class: "meter-label" }, [
        el("span", {}, [S("مستوى الميكروفون المباشر", "Live microphone level")]),
        meterPct,
      ]),
      el("div", { class: "meter-bar" }, [meterFill]),
    ]),
    previewAudio,
    el("div", { class: "modal-actions" }, [cancelBtn, startBtn]),
  ]);

  function stopAudioNodes() {
    if (countdownTimer) { clearInterval(countdownTimer); countdownTimer = null; }
    if (procNode) {
      procNode.onaudioprocess = null;
      try { procNode.disconnect(); } catch { /* ignore */ }
      procNode = null;
    }
    if (sourceNode) { try { sourceNode.disconnect(); } catch { /* ignore */ } sourceNode = null; }
    if (gainNode) { try { gainNode.disconnect(); } catch { /* ignore */ } gainNode = null; }
    if (audioCtx) { try { audioCtx.close(); } catch { /* ignore */ } audioCtx = null; }
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
      stream = null;
    }
  }

  let closeModal = () => {};
  function handleClose() {
    closed = true;
    stopAudioNodes();
  }

  closeModal = openModal(content, {
    title: S("التسجيل المباشر — الصوت المراد تحويله", "Direct Recording — Audio to Convert"),
    onClose: handleClose,
  });

  cancelBtn.addEventListener("click", () => closeModal());

  function finishCapture() {
    if (phase !== "recording" || closed) return;
    phase = "done";
    const sr = audioCtx?.sampleRate || 16000;
    const chunks = pcmChunks.slice();
    stopAudioNodes();

    const file = encodeWavFile(chunks, sr, `direct_recording_${Date.now()}.wav`);
    const previewUrl = URL.createObjectURL(file);
    objectUrls.push(previewUrl);
    previewAudio.src = previewUrl;
    previewAudio.classList.remove("hidden");

    stageBox.className = "opt-rec-stage done";
    stageBig.textContent = S("تم الأخذ بنجاح", "Captured successfully");
    stageMsg.textContent = S(
      `تم أخذ ${speechSec.toFixed(1)} ثانية كلام (${totalSec.toFixed(1)}ث إجمالي) واعتماده لقياس وحساب التحسين الذكي.`,
      `Captured ${speechSec.toFixed(1)}s speech (${totalSec.toFixed(1)}s total) and attached for AI optimization.`,
    );
    progressFill.classList.add("ok");
    progressFill.style.width = "100%";
    progressText.textContent = S("مكتمل (100%)", "Complete (100%)");

    setInputAudio([file]);
    toast(S("تم الأخذ بنجاح — الصوت جاهز للتحسين الذكي.", "Captured successfully — audio ready for AI optimization."), "ok");

    startBtn.disabled = false;
    startBtn.innerHTML = "";
    startBtn.append(icon("check", 15), " ", S("اعتماد وإغلاق", "Use recording & close"));
    startBtn.onclick = () => closeModal();
    cancelBtn.classList.add("hidden");
  }

  startBtn.addEventListener("click", async () => {
    if (phase !== "ready") return;
    startBtn.disabled = true;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
    } catch (err) {
      startBtn.disabled = false;
      toast(S(`تعذّر الوصول للميكروفون: ${err.message}`, `Microphone error: ${err.message}`), "error");
      return;
    }
    if (closed) { stopAudioNodes(); return; }

    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    if (audioCtx.state === "suspended") {
      try { await audioCtx.resume(); } catch { /* ignore */ }
    }
    sourceNode = audioCtx.createMediaStreamSource(stream);
    procNode = audioCtx.createScriptProcessor(4096, 1, 1);
    gainNode = audioCtx.createGain();
    gainNode.gain.value = 0;

    pcmChunks = [];
    noiseSamples = [];
    speechSec = 0;
    totalSec = 0;
    hangoverSec = 0;
    phase = "counting";

    procNode.onaudioprocess = (ev) => {
      if (closed || phase === "done") return;
      const input = ev.inputBuffer.getChannelData(0);
      let sumSq = 0;
      for (let i = 0; i < input.length; i += 1) sumSq += input[i] * input[i];
      const rms = Math.sqrt(sumSq / input.length);
      const level = Math.min(100, Math.round((rms / 0.12) * 100));
      meterFill.style.width = `${level}%`;
      meterPct.textContent = `${level}%`;

      if (phase === "counting") {
        noiseSamples.push(rms);
        return;
      }
      if (phase !== "recording") return;

      pcmChunks.push(new Float32Array(input));
      const chunkSec = input.length / audioCtx.sampleRate;
      totalSec += chunkSec;

      if (rms >= speechThreshold) {
        hangoverSec = 0.30;
      }
      if (rms >= speechThreshold || hangoverSec > 0) {
        speechSec += chunkSec;
        if (rms < speechThreshold) hangoverSec = Math.max(0, hangoverSec - chunkSec);
      }

      const pct = Math.min(100, Math.round((speechSec / TARGET_SPEECH_S) * 100));
      progressFill.style.width = `${pct}%`;
      progressText.textContent = `${speechSec.toFixed(1)} / ${TARGET_SPEECH_S.toFixed(0)}s (${Math.round(totalSec)}s)`;

      if ((speechSec >= TARGET_SPEECH_S && totalSec >= MIN_TOTAL_S)
          || (totalSec >= FALLBACK_TOTAL_S && speechSec >= 3.5)
          || totalSec >= HARD_MAX_S) {
        finishCapture();
      }
    };

    sourceNode.connect(procNode);
    procNode.connect(gainNode);
    gainNode.connect(audioCtx.destination);

    let remaining = 3;
    stageBox.className = "opt-rec-stage counting";
    stageBig.textContent = String(remaining);
    stageMsg.textContent = S("استعد للتحدث... سيبدأ التسجيل تلقائيًا بعد العد التنازلي", "Get ready... recording starts automatically after countdown");

    countdownTimer = setInterval(() => {
      if (closed) { clearInterval(countdownTimer); return; }
      remaining -= 1;
      if (remaining > 0) {
        stageBig.textContent = String(remaining);
        return;
      }
      clearInterval(countdownTimer);
      countdownTimer = null;

      if (noiseSamples.length) {
        const sorted = noiseSamples.slice().sort((a, b) => a - b);
        const medianNoise = sorted[Math.floor(sorted.length / 2)] || 0;
        speechThreshold = clamp(medianNoise * 2.4, 0.012, 0.065);
      }
      phase = "recording";
      stageBox.className = "opt-rec-stage recording";
      stageBig.textContent = S("جارٍ التسجيل من الميكروفون…", "Recording from microphone…");
      stageMsg.textContent = S(
        "تحدّث الآن بصوت واضح حتى يكتمل القدر المطلوب للتحسين الذكي…",
        "Speak clearly now until enough speech is captured for AI optimization…",
      );
    }, 1000);
  });
}

function setInputAudio(files) {
  const list = Array.from(files || []);
  if (!list.length) return;
  state.inputAudios = list.map((file) => ({ file, path: null, duration: null }));
  const info = ui.inputInfo;
  clear(info);
  info.append(el("div", { class: "small" }, [
    S(`تم اختيار ${list.length} ${S("ملف", "file(s)")}:`, `Selected ${list.length} file(s):`),
  ]));
  for (const item of state.inputAudios) {
    const durSpan = el("span", { class: "latin muted" }, ["—"]);
    info.append(el("div", { class: "row tight", style: "gap:10px" }, [
      el("span", { class: "latin small", style: "overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:230px" }, [
        item.file.name,
      ]),
      el("span", { class: "small muted latin" }, [fmtMB(item.file.size / (1024 * 1024))]),
      durSpan,
    ]));
    probeDuration(item.file, (dur) => {
      item.duration = dur;
      if (dur === null) {
        durSpan.textContent = S("مدة غير معروفة", "unknown duration");
        return;
      }
      const m = Math.floor(dur / 60);
      const s = Math.round(dur % 60);
      durSpan.textContent = m > 0 ? `${m}m ${s}s` : `${s}s`;
      if (dur < 4) {
        durSpan.style.color = "var(--warn)";
        durSpan.title = S("مدة قصيرة", "short duration");
        durSpan.append(document.createTextNode(` · ${S("قصيرة", "short")}`));
      }
    });
  }
  if (list.length > 1) {
    info.append(el("div", { class: "small", style: "color:var(--ok)" }, [
      S(
        "عدة تسجيلات: سيُخصّص ملف كامل للتحقق وآخر للاختبار النهائي — نتائج أكثر موثوقية.",
        "Multiple recordings: one full file is reserved for validation and another for the final test — more reliable results.",
      ),
    ]));
  }
  updateStartButton();
}

function probeDuration(file, cb) {
  const url = URL.createObjectURL(file);
  objectUrls.push(url);
  const a = el("audio", { src: url, preload: "metadata", muted: true });
  let done = false;
  const finish = (val) => { if (!done) { done = true; cb(val); } };
  a.addEventListener("loadedmetadata", () => finish(Number.isFinite(a.duration) ? a.duration : null));
  a.addEventListener("error", () => finish(null));
  setTimeout(() => finish(null), 8000);
}

function updateStartButton() {
  const hasModel = Boolean(ui.model?.value) || Boolean(state.loadedModel);
  const hasInput = state.inputAudios.length > 0;
  const current = ui.profile?.value || "default";
  const prof = state.profiles.find((p) => p.name === current);
  const hasProfile = Boolean(prof && prof.n_samples > 0);
  ui.start.disabled = !(hasModel && hasInput && hasProfile);
  if (ui.start.disabled) {
    ui.start.title = S(
      "يلزم: نموذج + ملف مرجعي محلّل (عينات + تحليل) + ملف صوتي للتحسين",
      "Requires: a model + an analyzed reference profile (samples + analysis) + an input audio file",
    );
  } else {
    ui.start.title = "";
  }
}

/* ============================================================
   ربط الأحداث
   ============================================================ */

function wireUI() {
  /* بطاقات النمط */
  for (const card of qsa(".opt-mode-card", ui.modeCards)) {
    const activate = () => {
      for (const c of qsa(".opt-mode-card", ui.modeCards)) c.classList.remove("active");
      card.classList.add("active");
      state.mode = card.dataset.mode;
      ui.trials.value = String(MODES[state.mode]?.trials || 24);
    };
    card.addEventListener("click", activate);
    card.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); activate(); }
    });
  }

  /* سياسة النغمة تكشف نطاق الأنصاف */
  ui.pitch.addEventListener("change", () => {
    ui.pitchRangeRow.classList.toggle("hidden", ui.pitch.value !== "range");
  });

  /* استعادة الأوزان الافتراضية */
  ui.weightsReset.addEventListener("click", () => {
    state.weights = { ...(state.capabilities?.weights || {}) };
    renderWeights();
  });

  /* النموذج ↔ الملفات المرجعية */
  ui.model.addEventListener("change", () => refreshProfiles());
  ui.profile.addEventListener("change", () => refreshSamples());

  ui.profileDelete.addEventListener("click", async () => {
    const model = ui.model.value;
    const profile = ui.profile.value || "default";
    if (!model) { toast(S("اختر نموذجًا أولًا.", "Choose a model first."), "warn"); return; }
    if (profile === "default") {
      toast(
        S("لا يمكن حذف الملف الافتراضي default — أنشئ ملفًا جديدًا للحذف الآمن.", "The default profile cannot be deleted — create a new profile for safe deletion."),
        "warn",
      );
      return;
    }
    const ok = await confirmDialog({
      title: S("حذف الملف المرجعي", "Delete reference profile"),
      message: S(
        `سيُحذف الملف «${profile}» وكل عيناته وبصمته لنموذج «${model}» نهائيًا.`,
        `Profile "${profile}" and all its samples and fingerprint for model "${model}" will be permanently deleted.`,
      ),
      confirmText: S("حذف", "Delete"),
      danger: true,
    });
    if (!ok) return;
    try {
      await del(`/optimizer/profiles/${enc(profile)}?model_name=${enc(model)}`);
      toast(S(`حُذف الملف المرجعي «${profile}».`, `Reference profile "${profile}" deleted.`), "ok");
      ui.profileNew.value = "";
      await refreshProfiles();
    } catch (err) {
      toast(err.message, "error");
    }
  });

  /* تحميل النموذج في المحرك */
  ui.loadModel.addEventListener("click", async () => {
    const name = ui.model.value;
    if (!name) return;
    setBusy(ui.loadModel, true, S("جارٍ التحميل…", "Loading…"));
    try {
      await post(`/models/${enc(name)}/load`);
      await refreshEngineCard();
      await refreshProfiles();
      toast(S(`تم تحميل النموذج «${name}».`, `Model "${name}" loaded.`), "ok");
    } catch (err) {
      toast(err.message, "error", 9000);
    } finally {
      setBusy(ui.loadModel, false);
    }
  });

  /* رفع العينات المرجعية */
  ui.refUpload.addEventListener("click", () => ui.refFiles.click());
  ui.refFiles.addEventListener("change", async () => {
    const files = Array.from(ui.refFiles.files || []);
    if (!files.length) return;
    await uploadReferenceSamples(files);
    ui.refFiles.value = "";
  });

  /* تحليل العينات */
  ui.analyze.addEventListener("click", () => analyzeReference());

  /* اختيار صوت الدخل */
  ui.inputUpload.addEventListener("click", () => ui.inputFile.click());
  ui.inputRecord.addEventListener("click", () => openDirectRecordModal());
  ui.inputFile.addEventListener("change", () => {
    setInputAudio(ui.inputFile.files);
  });

  /* بدء التحسين */
  ui.start.addEventListener("click", () => startOptimization());

  /* أزرار التحكم بالجلسة */
  ui.pause.addEventListener("click", async () => {
    try { const r = await post("/optimizer/pause"); toast(r?.message || "…", "info"); }
    catch (err) { toast(err.message, "error"); }
  });
  ui.resume.addEventListener("click", async () => {
    try { const r = await post("/optimizer/resume"); toast(r?.message || "…", "info"); }
    catch (err) { toast(err.message, "error"); }
  });
  ui.cancel.addEventListener("click", async () => {
    const ok = await confirmDialog({
      title: S("إلغاء التحسين", "Cancel optimization"),
      message: S(
        "سيُوقف البحث بعد اكتمال التجربة الحالية، وتبقى النتائج المحفوظة. المتابعة؟",
        "The search stops after the current trial completes; saved results are kept. Continue?",
      ),
      confirmText: S("إلغاء البحث", "Stop search"),
      danger: true,
    });
    if (!ok) return;
    try { const r = await post("/optimizer/cancel"); toast(r?.message || "…", "info"); }
    catch (err) { toast(err.message, "error"); }
  });

  /* أزرار A/B */
  ui.abPlay.addEventListener("click", () => {
    for (const a of qsa("audio", ui.abGrid)) {
      try { a.currentTime = 0; } catch { /* قبل تحميل البيانات الوصفية */ }
      a.play().catch(() => {});
    }
  });
  ui.abStop.addEventListener("click", () => {
    for (const a of qsa("audio", ui.abGrid)) a.pause();
  });
  ui.abLoop.addEventListener("change", () => { if (state.results) renderAB(); });
  ui.abBlind.addEventListener("change", () => {
    state.blindMode = ui.abBlind.checked;
    ui.abReveal.classList.toggle("hidden", !state.blindMode);
    if (state.results) renderAB();
  });
  ui.abReveal.addEventListener("click", () => {
    ui.abBlind.checked = false;
    state.blindMode = false;
    ui.abReveal.classList.add("hidden");
    if (state.results) renderAB();
  });

  /* الاختبار الأعمى */
  ui.blindNew.addEventListener("click", () => createBlindPair());
}

/* ============================================================
   بدء التحسين
   ============================================================ */

async function startOptimization() {
  if (ui.start.disabled) return;
  const model = ui.model.value || state.loadedModel;
  const profile = profileSelection();
  if (!model) { toast(S("اختر نموذجًا أولًا.", "Choose a model first."), "warn"); return; }
  if (!state.inputAudios.length) {
    toast(S("اختر الملف الصوتي أولًا.", "Choose the input audio first."), "warn");
    return;
  }
  setBusy(ui.start, true, S("جارٍ الرفع…", "Uploading…"));
  try {
    /* 1) رفع صوت الدخل — طلب واحد مجمع لكل الملفات عند التعدد */
    const paths = [];
    if (state.inputAudios.length === 1) {
      const form = new FormData();
      form.append("file", state.inputAudios[0].file, state.inputAudios[0].file.name);
      const stored = await postForm("/optimizer/input", form);
      state.inputAudios[0].path = stored.stored.path;
      paths.push(stored.stored.path);
    } else {
      const form = new FormData();
      for (const item of state.inputAudios) form.append("files", item.file, item.file.name);
      const batch = await postForm("/optimizer/inputs", form);
      const storedList = batch.stored || [];
      for (const item of state.inputAudios) {
        const match = storedList.find((s) => s && s.file === item.file.name);
        if (match) { item.path = match.path; paths.push(match.path); }
      }
      for (const errItem of batch.errors || []) {
        toast(`${errItem.file}: ${errItem.error}`, "error");
      }
      if (!paths.length) throw new Error(S("فشل رفع كل ملفات الإدخال", "All input file uploads failed"));
    }

    /* 2) جمع طرق f0 المختارة */
    const f0Methods = qsa("input:checked", ui.f0Methods).map((i) => i.value);

    /* 3) إطلاق الجلسة */
    const startForm = new FormData();
    startForm.append("model_name", model);
    startForm.append("input_path", paths[0]);
    if (paths.length > 1) startForm.append("input_paths_json", JSON.stringify(paths));
    startForm.append("profile_name", profile);
    startForm.append("mode", state.mode);
    startForm.append("max_trials", ui.trials.value || "24");
    startForm.append("time_budget_s", String((Number(ui.timeBudget.value) || 0) * 60));
    startForm.append("strategy", ui.strategy.value);
    startForm.append("pitch_policy", ui.pitch.value);
    startForm.append("pitch_min", ui.pitchMin.value);
    startForm.append("pitch_max", ui.pitchMax.value);
    startForm.append("embedder_prefer", ui.embedder.value);
    startForm.append("denoise", ui.denoise.checked ? "true" : "false");
    startForm.append("normalize", ui.normalize.checked ? "true" : "false");
    startForm.append("weights_json", JSON.stringify(state.weights || {}));
    startForm.append("f0_methods_json", JSON.stringify(f0Methods));
    const started = await postForm("/optimizer/start", startForm);

    state.lastSessionId = started.session_id;
    state.activeSessionId = started.session_id;
    state.endedSessionId = null;
    state.wasActive = true;
    state.blindPair = null;
    state.blindReveal = null;
    ui.results.classList.add("hidden");
    ui.ab.classList.add("hidden");
    ui.blind.classList.add("hidden");
    ui.live.classList.remove("hidden");
    setUnloadGuard(S(
      "جلسة تحسين ذكي نشطة — مغادرة الصفحة توقف البحث (النتائج المحفوظة تبقى)",
      "An active optimization session is running — leaving stops the search (saved results are kept)",
    ));
    toast(S("بدأ التحسين الذكي.", "AI optimization started."), "ok");
    refreshOptimizerStatus();
  } catch (err) {
    toast(err.message, "error", 10000);
    if (err.detail) toast(err.detail, "error", 10000);
  } finally {
    setBusy(ui.start, false);
  }
}

/* ============================================================
   الاستقصاء الحي لحالة الجلسة
   ============================================================ */

function startPolling() {
  clearInterval(pollTimer);
  pollTimer = setInterval(() => {
    if (document.visibilityState !== "visible") return;
    refreshOptimizerStatus();
  }, 1500);
}

async function refreshOptimizerStatus() {
  if (statusBusy) return;
  statusBusy = true;
  try {
    const s = await get("/optimizer/status");
    applyStatus(s);
  } catch { /* نبقي آخر حالة */ }
  finally {
    statusBusy = false;
  }
}

function setPhaseBadge(phase) {
  ui.phase.textContent = PHASE_LABELS[phase] || phase || "—";
  ui.phase.className = `badge dot ${PHASE_BADGE[phase] || "info"}`;
}

function applyStatus(s) {
  if (!s) return;

  if (s.running || s.paused) {
    state.wasActive = true;
    if (s.session_id) {
      state.lastSessionId = s.session_id;
      state.activeSessionId = s.session_id;
      liveSessionBadge.textContent = s.session_id;
    }
    ui.live.classList.remove("hidden");
    setUnloadGuard(s.running ? S(
      "جلسة تحسين ذكي نشطة — مغادرة الصفحة توقف البحث (النتائج المحفوظة تبقى)",
      "An active optimization session is running — leaving stops the search (saved results are kept)",
    ) : "");

    if (s.paused) {
      ui.phase.textContent = PHASE_LABELS.paused;
      ui.phase.className = "badge dot warn";
    } else {
      setPhaseBadge(s.phase);
    }

    const pct = Math.round(clamp(s.progress || 0, 0, 1) * 100);
    ui.progressBar.style.width = `${pct}%`;
    ui.progressNum.textContent = `${pct}%`;
    ui.trialsCount.textContent = `${s.trials_done ?? 0} / ${s.max_trials ?? 0}`;
    ui.message.textContent = s.message || "…";
    ui.elapsed.textContent = s.elapsed_s
      ? `${S("الزمن", "Time")}: ${Math.floor(s.elapsed_s / 60)}${S(" د ", "m ")}${Math.round(s.elapsed_s % 60)}${S(" ث", "s")}`
      : "—";

    clear(ui.currentTrial);
    const cur = s.current_trial;
    if (cur && cur.params) {
      ui.currentTrial.append(...paramChips(cur.params, cur.number));
    } else {
      ui.currentTrial.append(el("span", { class: "muted small" }, ["—"]));
    }

    if (s.best) {
      renderAxisTiles(ui.liveBest, s.best.axes, s.best.composite);
    }
    renderResources(ui.resources, s.resources || {});

    ui.pause.classList.toggle("hidden", Boolean(s.paused));
    ui.resume.classList.toggle("hidden", !s.paused);
    return;
  }

  if (END_PHASES.includes(s.phase)) {
    handleSessionEnd(s.session_id || state.lastSessionId, s.phase);
    return;
  }

  /* خامل: إن كانت جلسة نشطة قد انقطعت دون مرحلة نهائية مرصودة */
  if (state.wasActive && state.activeSessionId && state.endedSessionId !== state.activeSessionId) {
    handleSessionEnd(state.activeSessionId, "stopped");
  }
}

function handleSessionEnd(sessionId, phase) {
  if (sessionId) state.lastSessionId = sessionId;
  state.endedSessionId = sessionId || state.endedSessionId;
  state.wasActive = false;
  setUnloadGuard("");
  setPhaseBadge(phase);
  if (phase === "completed") {
    /* آخر استقصاء قبل الاكتمال قد يفوّت 100% */
    ui.progressBar.style.width = "100%";
    ui.progressNum.textContent = "100%";
  }
  ui.pause.classList.add("hidden");
  ui.resume.classList.add("hidden");
  if (sessionId && (!state.results || state.results.session_id !== sessionId)) {
    loadResults().then((ok) => {
      /* إعادة محاولة واحدة إذا لم تكن النتائج جاهزة لحظة انتهاء الجلسة */
      if (!ok) setTimeout(() => { loadResults(); }, 2500);
    });
  }
}

/* أحداث SSE للمحسّن — أسرع من الاستقصاء وتلتقط لحظة الاكتمال */
function onOptimizerEvent(payload) {
  if (!payload || typeof payload !== "object") return;
  const phase = payload.phase;
  if (END_PHASES.includes(phase)) {
    handleSessionEnd(payload.session_id || state.lastSessionId, phase);
  } else if (payload.session_id) {
    state.lastSessionId = payload.session_id;
  }
  clearTimeout(statusTimer);
  statusTimer = setTimeout(refreshOptimizerStatus, 150);
}

const offOptimizer = bus.on("optimizer", onOptimizerEvent);

/* ============================================================
   النتائج
   ============================================================ */

async function loadResults() {
  try {
    const sid = state.lastSessionId ? `?session_id=${enc(state.lastSessionId)}` : "";
    const r = await get(`/optimizer/results${sid}`);
    state.results = r;
    if (r.session_id) state.lastSessionId = r.session_id;
    ui.results.classList.remove("hidden");
    renderResults();
    ui.ab.classList.remove("hidden");
    renderAB();
    ui.blind.classList.remove("hidden");
    await renderBlindCard();
    return true;
  } catch {
    /* لا نتائج بعد — مقبول */
    return false;
  }
}

function destroyChart() {
  if (chartHandle) {
    chartHandle.destroy();
    chartHandle = null;
  }
}

function renderResults() {
  const r = state.results;
  if (!r) return;
  destroyChart();
  clear(ui.resultsBody);
  clear(ui.resultsTools);

  /* شرائط الترويسة */
  for (const node of [
    el("span", { class: "badge brand latin" }, [r.model || "—"]),
    badge(`${S("الملف", "Profile")}: ${r.profile || "default"}`, "info"),
    el("span", { class: "badge idle latin" }, [r.session_id || "—"]),
    MODES[r.mode] ? badge(MODES[r.mode].label, "idle") : null,
    badge(S(`${(r.trials || []).length} تجربة`, `${(r.trials || []).length} trials`), "idle"),
  ].filter(Boolean)) {
    ui.resultsTools.append(node);
  }

  const best = r.best;
  if (!best) {
    ui.resultsBody.append(notice("warn", "alert", [
      el("div", {}, [
        S(
          "لم يُعثر على أفضل نتيجة (لا تجربة ناجحة ضمن حدود الجودة). جرّب توسيع الميزانية أو مراجعة العينات المرجعية.",
          "No best result found (no trial passed the quality gates). Try a larger budget or review the reference samples.",
        ),
      ]),
    ]));
    return;
  }

  /* ---- أفضل الإعدادات ---- */
  ui.resultsBody.append(el("div", { class: "stack tight" }, [
    sectionTitle(S("أفضل الإعدادات المكتشفة", "Best discovered settings")),
    el("div", { class: "chip-row" }, paramChips(best.params, best.number)),
    el("p", { class: "small muted", style: "margin:0" }, [
      best.validated_composite !== null && best.validated_composite !== undefined
        ? S(
            `نتيجة مركّبة على مقاطع البحث: ${fmtNum(best.composite, 4)} · على مقاطع التحقق المنفصلة: ${fmtNum(best.validated_composite, 4)}`,
            `Composite on search segments: ${fmtNum(best.composite, 4)} · on held-out validation segments: ${fmtNum(best.validated_composite, 4)}`,
          )
        : S(`النتيجة المركّبة: ${fmtNum(best.composite, 4)}`, `Composite score: ${fmtNum(best.composite, 4)}`),
    ]),
  ]));

  /* ---- بلاطات المحاور ---- */
  const axesBox = el("div", { class: "axis-grid" });
  renderAxisTiles(axesBox, best.axes, best.composite);
  ui.resultsBody.append(el("div", { class: "stack tight" }, [
    sectionTitle(S("المعايير التسعة", "The nine axes")),
    axesBox,
  ]));

  /* ---- الاستراتيجيات ---- */
  ui.resultsBody.append(renderStrategies());

  /* ---- خط الأساس مقابل المحسّن ---- */
  ui.resultsBody.append(el("div", { class: "stack tight" }, [
    sectionTitle(S("خط الأساس مقابل المحسّن (لكل معيار)", "Baseline vs optimized (per axis)")),
    el("div", { class: "stack tight" }, renderCompareRows(r, best)),
  ]));

  /* ---- الرسم ---- */
  ui.resultsBody.append(renderChartSection(r));

  /* ---- جدول التحقق ---- */
  const validationTable = renderValidationTable(r);
  if (validationTable) ui.resultsBody.append(validationTable);

  /* ---- جبهة باريتو ---- */
  const paretoBox = renderPareto(r);
  if (paretoBox) ui.resultsBody.append(paretoBox);

  /* ---- توزيع الأدوار ---- */
  const splitBox = renderDataSplit(r);
  if (splitBox) ui.resultsBody.append(splitBox);

  /* ---- الاستقرارية ---- */
  const robustnessBox = renderRobustness(r);
  if (robustnessBox) ui.resultsBody.append(robustnessBox);

  /* ---- ذكاء المعاملات ---- */
  const insightsBox = renderInsights(r);
  if (insightsBox) ui.resultsBody.append(insightsBox);

  /* ---- التشخيص ---- */
  const diagnosticsBox = renderDiagnostics(r);
  if (diagnosticsBox) ui.resultsBody.append(diagnosticsBox);

  /* ---- ملاحظات الموثوقية ---- */
  ui.resultsBody.append(el("div", { class: "stack tight" }, [
    sectionTitle(S("ملاحظات الموثوقية (إلزامية القراءة)", "Reliability notes (required reading)")),
    bullets(r.reliability_notes || []),
    el("p", { class: "small muted", style: "margin:0" }, [
      S(
        "جميع الدرجات مقاييس نسبية داخل نطاق هذا البحث وبياناته — ليست نسبة تطابق حقيقية ولا احتمال هوية.",
        "All scores are relative measures within this search and its data — not a true match percentage nor an identity probability.",
      ),
    ]),
  ]));

  /* ---- سجل التجارب ---- */
  ui.resultsBody.append(renderTrialsTable(r));

  /* ---- الإجراءات ---- */
  ui.resultsBody.append(renderActions());
}

/* ---- مقارنة المحاور (شريطان مزدوجان) ---- */

function renderCompareRows(r, best) {
  const baseAxes = r.baseline?.evaluation?.axes || {};
  const rows = [];
  for (const [key, label] of Object.entries(AXIS_LABELS)) {
    const o = best.axes?.[key];
    if (o === undefined || o === null) continue;
    rows.push(compareRow(key, label, baseAxes[key], o));
  }
  return rows;
}

function compareRow(key, label, baseVal, optVal) {
  const b = Number(baseVal ?? 0);
  const o = Number(optVal);
  const delta = o - b;
  const up = delta > 0.0005;
  const down = delta < -0.0005;
  const bp = Math.round(clamp(b, 0, 1) * 100);
  const op = Math.round(clamp(o, 0, 1) * 100);
  return el("div", { class: "stack tight", style: "gap:3px" }, [
    el("div", { class: "row between", style: "gap:8px" }, [
      el("span", { class: "small", title: AXIS_HINTS[key] || "" }, [label]),
      el("span", { class: "row tight latin small", style: "gap:10px" }, [
        el("span", { class: "muted", title: S("خط الأساس", "Baseline") }, [fmtNum(b, 3)]),
        el("span", { class: "bold", title: S("المحسّن", "Optimized") }, [fmtNum(o, 3)]),
        el("span", { style: `color:${up ? "var(--ok)" : down ? "var(--bad)" : "var(--text-3)"};font-family:var(--font-mono)` }, [
          `${up ? "▲" : down ? "▼" : "•"} ${fmtNum(Math.abs(delta), 3)}`,
        ]),
      ]),
    ]),
    el("div", { class: "dual-track" }, [
      el("div", { class: "dual-row" }, [
        el("div", { class: "dbar base" }, [el("span", { style: `width:${bp}%` })]),
        el("div", { class: "dbar opt" }, [el("span", { style: `width:${op}%` })]),
      ]),
    ]),
  ]);
}

/* ---- قسم الرسم ---- */

function renderChartSection(r) {
  const chart = r.chart || {};
  const numbers = chart.numbers || [];
  const shell = chartShell(300);
  if (numbers.length >= 2) {
    const host = shell.setHost();
    chartHandle = lineChart(host, numbers.map(String), [
      { label: S("المركّبة", "Composite"), data: chart.composite || [], color: CHART_COLORS.composite },
      { label: S("تشابه الهوية", "Identity"), data: chart.speaker || [], color: CHART_COLORS.speaker },
      { label: S("الوضوح", "Clarity"), data: chart.clarity || [], color: CHART_COLORS.clarity },
      { label: S("الطبيعية", "Naturalness"), data: chart.naturalness || [], color: CHART_COLORS.naturalness },
      { label: S("الخلو من العيوب", "Artifact-free"), data: chart.artifact || [], color: CHART_COLORS.artifact },
    ], { yMin: 0, yMax: 1 });
  } else {
    shell.setEmpty(S("لا توجد بيانات كافية للرسم بعد", "Not enough data to plot yet"));
  }
  return el("div", { class: "stack tight" }, [
    sectionTitle(S("تطور النتائج عبر التجارب", "Score evolution across trials")),
    shell.wrap,
  ]);
}

/* ---- جدول التحقق ---- */

function renderValidationTable(r) {
  if (!(r.validation || []).length) return null;
  const header = el("tr", {}, [
    el("th", {}, [S("تجربة", "Trial")]),
    el("th", {}, [S("الإعدادات", "Settings")]),
    el("th", {}, [S("نقاط البحث", "Search score")]),
    el("th", {}, [S("نقاط التحقق", "Validation score")]),
    el("th", {}, [S("الهبوط", "Drop")]),
    el("th", {}, [S("تشابه الهوية", "Identity sim.")]),
  ]);
  const rows = r.validation.map((v) => el("tr", {}, [
    el("td", { class: "num" }, [String(v.number)]),
    el("td", { class: "num small latin" }, [
      `idx ${fmtNum(v.params?.index_rate, 2)} · ${v.params?.f0_method} · pr ${fmtNum(v.params?.protect, 2)}`,
    ]),
    el("td", { class: "num" }, [fmtNum(v.search_composite, 3)]),
    el("td", { class: "num" }, [fmtNum(v.validation_composite, 3)]),
    el("td", { class: "num" }, [
      v.drop === null || v.drop === undefined ? "—" : `${fmtNum(v.drop * 100, 1)}%`,
    ]),
    el("td", { class: "num" }, [
      fmtNum(v.evaluation?.axes?.speaker_similarity ?? 0, 3),
    ]),
  ]));
  return el("div", { class: "stack tight" }, [
    sectionTitle(S("التحقق على مقاطع منفصلة (لم تُستخدم في البحث)", "Validation on held-out segments (never used in search)")),
    el("div", { class: "table-wrap" }, [
      el("table", { class: "tbl" }, [
        el("thead", {}, [header]),
        el("tbody", {}, rows),
      ]),
    ]),
  ]);
}

/* ---- جبهة باريتو ---- */

function renderPareto(r) {
  if ((r.pareto || []).length < 2) return null;
  return el("div", { class: "stack tight" }, [
    sectionTitle(S("جبهة باريتو (Pareto) — توازن التشابه/الطبيعية/الوضوح", "Pareto front — identity/naturalness/clarity trade-off")),
    el("div", { class: "chip-row" }, r.pareto.map((p) => el("span", { class: "pchip", style: "white-space:normal" }, [
      S(
        `تجربة ${p.number}: تشابه ${fmtNum(p.axes?.speaker_similarity ?? 0, 3)} · طبيعية ${fmtNum(p.axes?.naturalness ?? 0, 3)} · وضوح ${fmtNum(p.axes?.clarity ?? 0, 3)}`,
        `Trial ${p.number}: identity ${fmtNum(p.axes?.speaker_similarity ?? 0, 3)} · naturalness ${fmtNum(p.axes?.naturalness ?? 0, 3)} · clarity ${fmtNum(p.axes?.clarity ?? 0, 3)}`,
      ),
    ]))),
  ]);
}

/* ---- توزيع أدوار الملفات ---- */

function renderDataSplit(r) {
  if (!r.data_split || !(r.data_split.notes || []).length) return null;
  return el("div", { class: "stack tight" }, [
    sectionTitle(S("توزيع أدوار ملفات الإدخال (منع التخصيص الزائد)", "Input file role split (anti-overfitting)")),
    bullets(r.data_split.notes),
  ]);
}

/* ---- الاستقرارية ---- */

function renderRobustness(r) {
  const rob = r.robustness;
  if (!rob) return null;
  const box = el("div", { class: "stack tight" }, [
    sectionTitle(S("تقييم الاستقرارية عبر أنواع المقاطع (لم تُستخدم في البحث)", "Robustness across segment types (never used in search)")),
  ]);
  const cands = rob.candidates || [];
  if (cands.length) {
    const header = el("tr", {}, [
      el("th", {}, [S("تجربة", "Trial")]),
      el("th", {}, [S("نقاط البحث", "Search score")]),
      el("th", {}, [S("متوسط التحقق", "Validation mean")]),
      el("th", {}, [S("الاستقرارية", "Stability")]),
      el("th", {}, [S("الأنواع", "Segment types")]),
    ]);
    const rows = cands.map((c) => {
      const types = c.robustness?.per_type || {};
      const typeText = Object.entries(types).map(([t, v]) => {
        const val = typeof v === "number" ? v : v?.mean;
        return `${PROBE_LABELS[t] || t}: ${fmtNum(val, 3)}`;
      }).join(" · ") || "—";
      return el("tr", {}, [
        el("td", { class: "num" }, [String(c.number)]),
        el("td", { class: "num" }, [fmtNum(c.search_composite, 3)]),
        el("td", { class: "num" }, [fmtNum(c.validation_composite, 3)]),
        el("td", { class: "num" }, [fmtNum(c.robustness?.stability, 3)]),
        el("td", { class: "small" }, [typeText]),
      ]);
    });
    box.append(
      el("div", { class: "table-wrap" }, [
        el("table", { class: "tbl" }, [
          el("thead", {}, [header]),
          el("tbody", {}, rows),
        ]),
      ]),
      el("p", { class: "small muted", style: "margin:0" }, [
        S(
          "الاستقرارية = المتوسط − ½×الانحراف المعياري عبر الأنواع — مرشّح يستحق الثقة أكثر من قمة واحدة على مقطع واحد.",
          "Stability = mean − ½×std across types — a candidate more trustworthy than a single-segment peak.",
        ),
      ]),
    );
  }
  const ft = rob.final_test;
  if (ft) {
    box.append(el("div", { class: "row tight" }, [
      badge(S(`اختبار نهائي على تسجيل كامل منفصل: ${fmtNum(ft.test_composite, 3)}`, `Final test on a fully held-out recording: ${fmtNum(ft.test_composite, 3)}`), "ok"),
      el("span", { class: "hint" }, [
        S("ملف لم يشارك في البحث ولا في التحقق — أدق مؤشر على التعميم.", "A file that took part in neither search nor validation — the truest generalization signal."),
      ]),
    ]));
  }
  const rt = r.roundtrip;
  if (rt) {
    box.append(el("div", { class: "row tight" }, [
      badge(S(`سقف النموذج (تحويل عينة مرجعية نفسها): ${fmtNum(rt.speaker_similarity, 3)}`, `Model ceiling (converting a reference sample itself): ${fmtNum(rt.speaker_similarity, 3)}`), "warn"),
      el("span", { class: "hint" }, [
        S("حد أعلى تقريبي لما يمكن لأي إعدادات تحقيقه مع هذا النموذج.", "An approximate upper bound of what any settings can achieve with this model."),
      ]),
    ]));
  }
  return box;
}

/* ---- الاستراتيجيات (أربعة فائزين) ---- */

function renderStrategies() {
  const r = state.results;
  const byStrategy = r.best_by_strategy || {};
  const keys = STRATEGY_KEYS.filter((k) => byStrategy[k]);
  const box = el("div", { class: "stack tight" }, [
    sectionTitle(S("اختيار الهدف: أربعة فائزين لا رقم واحد مخفي", "Pick your goal: four winners, not one hidden number")),
  ]);

  const tabs = el("div", { class: "row tight", style: "flex-wrap:wrap" });
  for (const key of (keys.length ? keys : STRATEGY_KEYS)) {
    const meta = STRATEGY_LABELS[key] || { label: key, hint: "" };
    const cand = byStrategy[key];
    const tab = el("button", {
      class: `opt-strat-tab${state.strategy === key ? " active" : ""}`,
      type: "button",
      title: meta.hint,
      dataset: { strategy: key },
    }, [
      el("div", { class: "small bold" }, [meta.label]),
      el("div", { class: "os-score" }, [
        cand ? fmtNum(cand.validated_composite ?? cand.composite, 3) : "—",
      ]),
    ]);
    tab.addEventListener("click", () => {
      if (state.strategy === key) return;
      state.strategy = key;
      renderResults();
      ui.resultsBody.scrollIntoView({ behavior: "smooth", block: "start" });
    });
    tabs.append(tab);
  }
  box.append(tabs);

  const chosen = byStrategy[state.strategy] || r.best;
  if (chosen) {
    box.append(el("div", { class: "stack tight" }, [
      el("div", { class: "chip-row" }, paramChips(chosen.params, chosen.number)),
      el("div", { class: "row tight" }, [
        badge(S(`درجة موضوعية: ${fmtNum(chosen.objective_score ?? chosen.composite, 3)}`, `Objective: ${fmtNum(chosen.objective_score ?? chosen.composite, 3)}`), "info"),
        chosen.validated_composite !== null && chosen.validated_composite !== undefined
          ? badge(S(`تحقق: ${fmtNum(chosen.validated_composite, 3)}`, `Validation: ${fmtNum(chosen.validated_composite, 3)}`), "ok")
          : null,
        chosen.stability !== null && chosen.stability !== undefined
          ? badge(S(`استقرارية: ${fmtNum(chosen.stability, 3)}`, `Stability: ${fmtNum(chosen.stability, 3)}`), "idle")
          : null,
        chosen.preference_boost
          ? el("span", {
              class: "badge brand",
              title: S("تعديل الترتيب فقط — لا يغيّر المقاييس", "Ranking adjustment only — never changes the metrics"),
            }, [S(`تفضيلك: +${fmtNum(chosen.preference_boost * 100, 1)}%`, `Your preference: +${fmtNum(chosen.preference_boost * 100, 1)}%`)])
          : null,
      ].filter(Boolean)),
      byStrategy.note_preference
        ? el("p", { class: "small muted", style: "margin:0" }, [byStrategy.note_preference])
        : null,
    ]));
  }
  return box;
}

/* ---- ذكاء المعاملات ---- */

function renderInsights(r) {
  const ins = r.insights;
  if (!ins || ins.status === "error") return null;
  const box = el("div", { class: "stack tight" }, [
    sectionTitle(S(
      "ذكاء المعاملات: حساسية، أهمية، وتفاعلات (من تجاربك الفعلية)",
      "Parameter intelligence: sensitivity, importance & interactions (from your actual trials)",
    )),
  ]);
  if (ins.status !== "ok") {
    box.append(el("p", { class: "small muted", style: "margin:0" }, [
      ins.note || S("بيانات غير كافية بعد — أكمل البحث لاستخراج العلاقات.", "Not enough data yet — finish the search to extract relationships."),
    ]));
    return box;
  }

  /* صفوف الحساسية مرتبة تنازليًا */
  const params = ins.parameters || {};
  const order = Object.entries(params).sort((a, b) => (b[1].sensitivity || 0) - (a[1].sensitivity || 0));
  const rows = el("div", { class: "stack tight" });
  for (const [name, rep] of order) {
    rows.append(insightRow(name, rep));
  }
  box.append(rows);

  /* التفاعلات */
  const interactions = ins.interactions || [];
  if (interactions.length) {
    box.append(el("div", { class: "stack tight" }, [
      el("h4", { class: "small muted", style: "margin:8px 0 0" }, [S("تفاعلات مكتشفة بين المعاملات", "Detected parameter interactions")]),
      bullets(interactions.map((i) => {
        const cell = i.strongest_cell?.cell;
        const cellText = Array.isArray(cell) ? cell.join(" / ") : String(cell ?? "—");
        return el("span", {}, [
          i.a && i.b
            ? `${i.a} × ${i.b}: ${S("تأثير الخلية", "effect of cell")} "${cellText}" = ${fmtNum(i.strongest_cell?.interaction_effect, 3)}`
            : `${i.categorical} × ${i.numeric}: ${S(`يختلف تأثير ${i.numeric} حسب ${i.categorical} (فرق الاتجاه ${fmtNum(i.trend_spread, 2)})`, `the effect of ${i.numeric} varies by ${i.categorical} (trend spread ${fmtNum(i.trend_spread, 2)})`)}`,
          i.note ? el("div", { class: "small muted" }, [i.note]) : null,
        ]);
      })),
    ]));
  }

  /* تكرار العيوب وربطها بالمعاملات */
  const rec = ins.artifact_recurrence;
  if (rec && (rec.recurrence || []).length) {
    box.append(el("div", { class: "stack tight" }, [
      el("h4", { class: "small muted", style: "margin:8px 0 0" }, [S("تكرار عيوب الصوت وربطها بالمعاملات", "Audio artifact recurrence & parameter links")]),
      bullets((rec.recurrence || []).slice(0, 5).map((a) => el("span", {}, [
        `${a.artifact}: ${S(`ظهر في ${fmtNum((a.share_of_trials || 0) * 100, 0)}% من التجارب (شدة قصوى ${fmtNum(a.max_severity, 2)})`, `appeared in ${fmtNum((a.share_of_trials || 0) * 100, 0)}% of trials (max severity ${fmtNum(a.max_severity, 2)})`)}`,
        ...((rec.parameter_links || {})[a.artifact] || []).map((l) =>
          el("div", { class: "small muted latin ltr" }, [
            `↔ ${l.parameter} (ρ=${l.spearman_rho}) — ${l.note}`,
          ])),
      ]))),
    ]));
  }

  /* توصيات المحرك */
  if ((ins.recommendations || []).length) {
    box.append(el("div", { class: "stack tight" }, [
      el("h4", { class: "small muted", style: "margin:8px 0 0" }, [S("توصيات المحرك المستخرجة من البيانات", "Engine recommendations extracted from your data")]),
      bullets(ins.recommendations),
    ]));
  }
  return box;
}

function insightRow(name, rep) {
  const sens = rep.sensitivity ?? 0;
  const eta = rep.importance_eta2;
  const bestTxt = rep.best_bin
    ? S(
        `أفضل نطاق: ${rep.best_bin.lo}-${rep.best_bin.hi} (متوسط ${fmtNum(rep.best_bin.mean_composite, 3)}، n=${rep.best_bin.n})`,
        `Best range: ${rep.best_bin.lo}-${rep.best_bin.hi} (mean ${fmtNum(rep.best_bin.mean_composite, 3)}, n=${rep.best_bin.n})`,
      )
    : rep.best_level
      ? S(`أفضل مستوى: ${rep.best_level}`, `Best level: ${rep.best_level}`)
      : "";
  const unstable = (rep.unstable_regions || [])
    .map((u) => (u && u.range ? `${u.range[0]}-${u.range[1]}` : String(u)))
    .join("، ");
  const parts = [
    bestTxt,
    unstable ? S(`نطاق غير مستقر: ${unstable}`, `Unstable region: ${unstable}`) : "",
    rep.note || "",
  ].filter(Boolean);
  return el("div", { class: "row", style: "gap:10px" }, [
    el("span", { class: "latin small bold", style: "min-width:110px" }, [name]),
    el("div", {
      class: "progress thin grow",
      title: S(`الحساسية ${fmtNum(sens, 2)}`, `Sensitivity ${fmtNum(sens, 2)}`),
    }, [el("span", { class: "bar", style: `width:${Math.round(clamp(sens, 0, 1) * 100)}%` })]),
    el("span", { class: "latin small", style: "min-width:44px;text-align:center" }, [fmtNum(sens, 2)]),
    eta !== undefined && eta !== null
      ? el("span", { class: "badge info latin" }, [`η² ${fmtNum(eta, 2)}`])
      : null,
    parts.length
      ? el("span", { class: "small muted", style: "flex:1;min-width:200px" }, [parts.join(" · ")])
      : null,
  ].filter(Boolean));
}

/* ---- التشخيص التلقائي ---- */

function renderDiagnostics(r) {
  const diag = r.diagnostics;
  if (!diag || !(diag.diagnoses || []).length) return null;
  const box = el("div", { class: "stack tight" }, [
    sectionTitle(S("التشخيص التلقائي: لماذا لم تصل النتيجة لأعلى؟ (بحسب الأدلة)", "Automatic diagnostics: why didn't the score go higher? (evidence-based)")),
  ]);
  for (const d of (diag.diagnoses || []).slice(0, 6)) {
    const label = DIAG_CLASS_LABELS[d.class] || d.class;
    box.append(el("div", {
      class: "stack tight",
      style: "border:1px solid var(--border-1);border-radius:var(--r-md);padding:12px 14px;background:var(--bg-3);gap:6px",
    }, [
      el("div", { class: "row between" }, [
        badge(label, "info"),
        el("span", { class: "small muted latin" }, [`${S("ثقة", "confidence")} ${fmtNum(d.confidence, 2)}`]),
      ]),
      d.problem ? el("div", { class: "small bold" }, [d.problem]) : null,
      d.summary ? el("div", { class: "small" }, [d.summary]) : null,
      (d.evidence || []).length ? bullets(d.evidence, "small muted") : null,
      (d.likely_causes || []).length
        ? el("div", { class: "small" }, [
            S("الأسباب المرجحة: ", "Likely causes: "),
            el("span", { class: "muted" }, [
              d.likely_causes.map((c) => `${c.cause} (${c.likelihood})`).join(" · "),
            ]),
          ])
        : null,
      d.recommendation
        ? el("div", { class: "small" }, [el("b", {}, [S("التوصية: ", "Recommendation: ")]), d.recommendation])
        : null,
      d.engine_action
        ? el("div", { class: "small muted" }, [S(`إجراء مقترح للمحرك: ${d.engine_action}`, `Suggested engine action: ${d.engine_action}`)])
        : null,
    ].filter(Boolean)));
  }
  box.append(el("p", { class: "small muted", style: "margin:0" }, [diag.disclaimer || ""]));
  return box;
}

/* ---- سجل التجارب ---- */

function renderTrialsTable(r) {
  const header = el("tr", {}, [
    el("th", {}, ["#"]),
    el("th", {}, [S("طريقة f0", "f0 method")]),
    el("th", {}, ["Index"]),
    el("th", {}, ["Filter"]),
    el("th", {}, ["RMS"]),
    el("th", {}, ["Protect"]),
    el("th", {}, ["Pitch"]),
    el("th", {}, [S("المركّبة", "Composite")]),
    el("th", {}, [S("الهوية", "Identity")]),
    el("th", {}, [S("الوضوح", "Clarity")]),
    el("th", {}, [S("البوابات", "Gates")]),
    el("th", {}, [S("الزمن", "Time")]),
  ]);
  const rows = (r.trials || []).map((t) => el("tr", { style: t.error ? "opacity:.45" : "" }, [
    el("td", { class: "num" }, [String(t.number)]),
    el("td", { class: "num" }, [t.error ? "—" : t.params.f0_method]),
    el("td", { class: "num" }, [t.error ? "—" : fmtNum(t.params.index_rate, 2)]),
    el("td", { class: "num" }, [t.error ? "—" : String(t.params.filter_radius)]),
    el("td", { class: "num" }, [t.error ? "—" : fmtNum(t.params.rms_mix_rate, 2)]),
    el("td", { class: "num" }, [t.error ? "—" : fmtNum(t.params.protect, 2)]),
    el("td", { class: "num" }, [t.error ? "—" : String(t.params.pitch_shift ?? 0)]),
    el("td", { class: "num" }, [t.composite === null || t.composite === undefined ? S("خطأ", "error") : fmtNum(t.composite, 3)]),
    el("td", { class: "num" }, [fmtNum(t.axes?.speaker_similarity ?? 0, 3)]),
    el("td", { class: "num" }, [fmtNum(t.axes?.clarity ?? 0, 3)]),
    el("td", {}, [
      t.error
        ? badge(S("فشلت", "Failed"), "bad")
        : t.gates_passed
          ? badge(S("مجتازة", "Passed"), "ok")
          : badge((t.failed_gates || []).join("، ") || S("مرفوضة", "rejected"), "bad"),
    ]),
    el("td", { class: "num" }, [`${fmtNum(t.duration_s, 1)}${S("ث", "s")}`]),
  ]));
  return el("div", { class: "stack tight" }, [
    sectionTitle(S("سجل التجارب", "Trials log")),
    el("div", { class: "table-wrap" }, [
      el("table", { class: "tbl" }, [
        el("thead", {}, [header]),
        el("tbody", {}, rows),
      ]),
    ]),
  ]);
}

/* ---- الإجراءات ---- */

function renderActions() {
  const applyBtn = el("button", { class: "btn primary", type: "button", id: "opt-apply" }, [
    icon("check", 15), " ", S("تطبيق أفضل الإعدادات على هذا النموذج", "Apply best settings to this model"),
  ]);
  applyBtn.addEventListener("click", () => applyBest(applyBtn));
  const exportBtn = el("button", { class: "btn", type: "button", id: "opt-export" }, [
    icon("download", 15), " ", S("تصدير تقرير التحسين JSON", "Export optimization report (JSON)"),
  ]);
  exportBtn.addEventListener("click", () => exportReport(exportBtn));
  return el("div", { class: "stack tight" }, [
    sectionTitle(S("الإجراءات", "Actions")),
    el("div", { class: "row" }, [applyBtn, exportBtn]),
    el("span", { class: "hint" }, [
      S(
        "التطبيق يربط الإعدادات بهذا النموذج فقط، وتبقى الإعدادات السابقة قابلة للاسترجاع.",
        "Applying binds the settings to this model only; previous settings remain recoverable.",
      ),
    ]),
  ]);
}

async function applyBest(btn) {
  const r = state.results;
  if (!r || !r.best) { toast(S("لا توجد نتيجة لتطبيقها.", "No result to apply."), "warn"); return; }
  const strategy = state.strategy || "balanced";
  const meta = STRATEGY_LABELS[strategy] || { label: strategy };
  setBusy(btn, true, S("جارٍ التطبيق…", "Applying…"));
  try {
    const applied = await post(
      `/optimizer/apply?session_id=${enc(r.session_id)}&strategy=${enc(strategy)}`);
    toast(
      S(
        `تم تطبيق إعدادات «${meta.label}» وربطها بالنموذج — ستظهر في صفحة التحويل.`,
        `Applied the "${meta.label}" settings and bound them to the model — they will appear on the Convert page.`,
      ),
      "ok",
    );
    if (applied.previous) {
      toast(
        S("الإعدادات السابقة محفوظة ويمكن استرجاعها بإعادة التطبيق.", "Previous settings were saved and can be restored by re-applying."),
        "info",
      );
    }
    await refreshEngineCard();
  } catch (err) {
    toast(err.message, "error", 9000);
  } finally {
    setBusy(btn, false);
  }
}

async function exportReport(btn) {
  const r = state.results;
  if (!r) { toast(S("لا توجد نتائج للتصدير.", "No results to export."), "warn"); return; }
  setBusy(btn, true);
  try {
    const report = await get(`/optimizer/report?session_id=${enc(r.session_id)}`);
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = el("a", { href: url, download: `optimizer_report_${r.session_id}.json` });
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
    toast(S("تم تصدير التقرير.", "Report exported."), "ok");
  } catch (err) {
    toast(err.message, "error");
  } finally {
    setBusy(btn, false);
  }
}

/* ============================================================
   مقارنة A/B
   ============================================================ */

function abCardNode({ title, sub, kindLabel, url, kind, loop }) {
  const audio = el("audio", { controls: true, preload: "metadata", src: url, dataset: { kind } });
  if (loop) {
    audio.addEventListener("ended", () => {
      audio.currentTime = 0;
      audio.play().catch(() => {});
    });
  }
  return el("div", { class: "audio-row" }, [
    el("div", { class: "audio-label" }, [
      el("span", { class: "small bold", style: "overflow:hidden;text-overflow:ellipsis;white-space:nowrap" }, [title]),
      badge(kindLabel),
    ]),
    el("span", { class: "hint" }, [sub]),
    audio,
  ]);
}

function labelForKind(kind) {
  if (kind === "ref") return S("مرجع", "Ref");
  if (kind === "input") return S("مدخل", "Input");
  if (kind === "baseline") return S("أساس", "Base");
  if (kind === "best") return S("الأفضل", "Best");
  return S("بديل", "Alt");
}

function renderAB() {
  clear(ui.abGrid);
  const r = state.results;
  if (!r) return;
  const sid = r.session_id;
  const loop = ui.abLoop.checked;

  const cards = [];

  /* 1) عينة مرجعية (أول عينة محفوظة) */
  const model = r.model;
  const profile = r.profile || "default";
  cards.push({
    kind: "ref",
    title: S("الصوت المرجعي الأصلي", "Original reference audio"),
    sub: S("عينة من المتحدث الذي دُرّب النموذج عليه", "A sample of the speaker the model was trained on"),
    url: audioUrl(
      `/optimizer/reference-samples/audio?model_name=${enc(model)}&profile_name=${enc(profile)}&sample_id=${enc(state.samples[0]?.id || "")}`),
    available: Boolean(state.samples.length),
  });

  /* 2) مقطع الدخل */
  cards.push({
    kind: "input",
    title: S("المدخل (قبل التحويل)", "Input (before conversion)"),
    sub: S("المقطع المستخدم في البحث", "The segment used in the search"),
    url: audioUrl(`/optimizer/results/audio?session_id=${enc(sid)}&name=input_segment`),
    available: true,
  });

  /* 3) خط الأساس */
  if (r.baseline?.audio) {
    cards.push({
      kind: "baseline",
      title: S("خط الأساس (الإعدادات الافتراضية)", "Baseline (default settings)"),
      sub: S("قبل التحسين", "Before optimization"),
      url: audioUrl(`/optimizer/results/audio?session_id=${enc(sid)}&name=baseline`),
      available: true,
    });
  }

  /* 4) الأفضل */
  if (r.best) {
    cards.push({
      kind: "best",
      title: S("أفضل نتيجة (المحسّنة)", "Best result (optimized)"),
      sub: S("الإعدادات المنتقاة بعد التحقق", "Settings selected after validation"),
      url: audioUrl(`/optimizer/results/audio?session_id=${enc(sid)}&name=best`),
      available: true,
    });
  }

  /* 5) بدائل مرشّحة (أفضل مدخلات التحقق) */
  for (const v of (r.validation || []).slice(0, 3)) {
    cards.push({
      kind: `alt-${v.number}`,
      title: S(`بديل مرشّح (تجربة ${v.number})`, `Candidate alternative (trial ${v.number})`),
      sub: S("من أفضل النتائج البديلة", "One of the top alternatives"),
      url: audioUrl(`/optimizer/results/audio?session_id=${enc(sid)}&name=validation_${enc(v.number)}`),
      available: true,
    });
  }

  const playable = cards.filter((c) => c.available);
  const order = playable.slice();
  if (state.blindMode) {
    order.sort((a, b) => hashStr(a.kind) - hashStr(b.kind));
  }

  order.forEach((c, i) => {
    const blind = state.blindMode;
    ui.abGrid.append(abCardNode({
      title: blind ? BLIND_NAMES[i] || S(`النسخة ${i + 1}`, `Version ${i + 1}`) : c.title,
      sub: blind ? S("التسمية مخفية (وضع Blind)", "Label hidden (blind mode)") : c.sub,
      kindLabel: blind ? "؟" : labelForKind(c.kind),
      url: c.url,
      kind: c.kind,
      loop,
    }));
  });

  if (!playable.length) {
    ui.abGrid.append(el("span", { class: "hint" }, [S("لا توجد مقاطع للاستماع بعد.", "No audio segments to listen to yet.")]));
  }
}

function hashStr(s) {
  let h = 0;
  for (let i = 0; i < s.length; i += 1) h = (h * 31 + s.charCodeAt(i)) >>> 0;
  return h;
}

/* ============================================================
   الاختبار الأعمى (مدعوم بالخادم)
   ============================================================ */

async function renderBlindCard() {
  const body = ui.blindBody;
  clear(body);
  const r = state.results;
  if (!r) return;

  /* ملخص التفضيلات للنموذج */
  try {
    const summary = await get(`/optimizer/preferences?model_name=${enc(r.model)}`);
    if (summary && summary.n_preferences > 0) {
      body.append(el("div", { class: "small muted" }, [
        S(
          `تفضيلاتك المسجّلة لهذا النموذج: ${summary.n_preferences} اختيارًا أعمى — تؤثر على التوصية المدمجة فقط (معلنة ومحدودة).`,
          `Your recorded preferences for this model: ${summary.n_preferences} blind choices — they only affect the combined recommendation (openly and limited).`,
        ),
      ]));
    }
  } catch { /* عرض اختياري */ }

  /* كشف نتيجة الاختبار الأخير */
  if (state.blindReveal) {
    const rev = state.blindReveal;
    const fmt = (p) => p
      ? `idx ${fmtNum(p.index_rate, 2)} · ${p.f0_method} · rms ${fmtNum(p.rms_mix_rate, 2)} · pr ${fmtNum(p.protect, 2)}`
      : "—";
    body.append(
      notice("ok", "check", [
        el("div", {}, [
          S(
            `سُجّل اختيارك (${String(rev.chosen || "").toUpperCase()}) وكُشفت الإعدادات. شكرًا — سيُستخدم في التوصية المدمجة فقط.`,
            `Your choice (${String(rev.chosen || "").toUpperCase()}) was recorded and the settings revealed. Thank you — it will only be used in the combined recommendation.`,
          ),
        ]),
      ]),
      el("div", { class: "row tight" }, [
        el("span", { class: "pchip", style: "white-space:normal" }, [
          `${S("أ", "A")}: ${fmt(rev.a_params)} (${rev.a_label || "—"})`,
        ]),
        el("span", { class: "pchip", style: "white-space:normal" }, [
          `${S("ب", "B")}: ${fmt(rev.b_params)} (${rev.b_label || "—"})`,
        ]),
      ]),
    );
    return;
  }

  if (state.blindPair) {
    renderBlindPair();
    return;
  }

  body.append(el("span", { class: "hint" }, [
    S(
      "أنشئ زوجًا ثم استمع للنسختين واختر الأقرب للمرجع — الإعدادات تُكشف بعد اختيارك فقط.",
      "Create a pair, listen to both versions and pick the closest to the reference — settings are revealed only after your choice.",
    ),
  ]));
}

async function createBlindPair() {
  const r = state.results;
  if (!r || !r.best) { toast(S("لا توجد نتائج كاملة بعد.", "No complete results yet."), "warn"); return; }
  setBusy(ui.blindNew, true, S("جارٍ التحضير…", "Preparing…"));
  try {
    const pair = await post(`/optimizer/ab?session_id=${enc(r.session_id)}`);
    state.blindPair = pair;
    state.blindReveal = null;
    await renderBlindCard();
  } catch (err) {
    toast(err.message, "error", 9000);
  } finally {
    setBusy(ui.blindNew, false);
  }
}

function renderBlindPair() {
  const body = ui.blindBody;
  const pair = state.blindPair;
  if (!pair) return;
  const sid = state.results.session_id;
  /* الخادم الحقيقي يعيد أسماء المقاطع؛ بعض النسخ تعيد إشارة توفر فقط */
  const nameA = typeof pair.a_audio === "string" ? pair.a_audio : "best";
  const nameB = typeof pair.b_audio === "string" ? pair.b_audio : "baseline";

  const grid = el("div", { class: "grid side" });
  for (const side of ["a", "b"]) {
    const chooseBtn = el("button", { class: "btn block mt-2", type: "button" }, [
      side === "a" ? S("أختار النسخة أ", "Choose version A") : S("أختار النسخة ب", "Choose version B"),
    ]);
    chooseBtn.addEventListener("click", () => blindChoose(side));
    grid.append(el("div", { class: "audio-row" }, [
      el("div", { class: "audio-label" }, [
        el("span", { class: "small bold" }, [
          side === "a" ? S("النسخة أ", "Version A") : S("النسخة ب", "Version B"),
        ]),
        badge("؟", "brand"),
      ]),
      el("span", { class: "hint" }, [S("الإعدادات مخفية — استمع ثم اختر", "Settings hidden — listen then choose")]),
      el("audio", {
        controls: true, preload: "metadata",
        src: audioUrl(`/optimizer/results/audio?session_id=${enc(sid)}&name=${enc(side === "a" ? nameA : nameB)}`),
      }),
      chooseBtn,
    ]));
  }
  body.append(grid);
}

async function blindChoose(side) {
  const pair = state.blindPair;
  if (!pair) return;
  try {
    const revealed = await post(
      `/optimizer/ab/choice?session_id=${enc(pair.session_id)}&pair_id=${enc(pair.pair_id)}&choice=${enc(side)}`);
    state.blindPair = null;
    state.blindReveal = { ...revealed, chosen: side };
    await loadResults();
  } catch (err) {
    toast(err.message, "error", 9000);
  }
}

/* ============================================================
   التهيئة والتنظيف
   ============================================================ */

wireUI();

await Promise.allSettled([
  loadModels(),
  loadCapabilities(),
  refreshEngineCard(),
  refreshOptimizerStatus(),
]);

/* مزامنة اختيار النموذج مع المحرك ثم تحميل ملفاته المرجعية */
if (state.loadedModel && ui.model && [...ui.model.options].some((o) => o.value === state.loadedModel)) {
  ui.model.value = state.loadedModel;
}
await refreshProfiles();

/* عرض نتائج آخر جلسة محفوظة فورًا عند عدم وجود جلسة نشطة */
if (!state.results) {
  await loadResults();
}

startPolling();

window.addEventListener("pagehide", () => {
  clearInterval(pollTimer);
  clearTimeout(statusTimer);
  offOptimizer();
  destroyChart();
  for (const url of objectUrls) URL.revokeObjectURL(url);
  objectUrls.length = 0;
  setUnloadGuard("");
}, { once: true });
