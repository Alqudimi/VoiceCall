/* ============================================================
   sessions.js — صفحة الجلسات والذاكرة (MPA)
   ------------------------------------------------------------
   - متصفح جلسات التحسين الذكي المحفوظة + بحث فوري
   - استعراض تفصيلي: محاور الجودة، الاستماع، التحقق، التقرير
   - ذاكرة التجارب الدائمة (إحصاءات + أفضل معاملات لكل نموذج)
   - تعلّم التفضيلات الاستماعية (A/B الأعمى)
   ============================================================ */

import { S } from "../core/i18n.js";
import { initShell } from "../core/shell.js";
import { get, audioUrl } from "../core/api.js";
import {
  el, clear, icon, fmtNum, fmtTime, fmtRelative, clamp, setBusy,
} from "../core/dom.js";
import { toast } from "../core/ui.js";

const root = initShell();

/* ------------------------------ ثوابت ------------------------------ */

const AXIS_ORDER = [
  "speaker_similarity", "timbre_similarity", "pitch_consistency", "naturalness",
  "clarity", "artifact_score", "prosody_preservation", "content_preservation", "audio_quality",
];
const AXIS_LABELS = () => ({
  speaker_similarity: S("تشابه الهوية", "Identity"),
  timbre_similarity: S("الطابع", "Timbre"),
  pitch_consistency: S("ثبات النغمة", "Pitch"),
  naturalness: S("الطبيعية", "Naturalness"),
  clarity: S("الوضوح", "Clarity"),
  artifact_score: S("خلوّها من العيوب", "Artifact-free"),
  prosody_preservation: S("الإيقاع", "Prosody"),
  content_preservation: S("المحتوى", "Content"),
  audio_quality: S("جودة الصوت", "Audio quality"),
});
const PHASE_LABELS = () => ({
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
});

let allSessions = [];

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

function emptyBrain(title, hint, extra = []) {
  return el("div", { class: "empty-state" }, [
    icon("brain", 30),
    el("div", { class: "es-title" }, [title]),
    el("div", { class: "es-hint" }, [hint]),
    ...extra,
  ]);
}

function phaseBadge(phase) {
  const labels = PHASE_LABELS();
  const label = labels[phase] || phase || "—";
  const cls = phase === "completed" ? "ok"
    : phase === "failed" ? "bad"
    : phase === "paused" ? "warn"
    : phase === "stopped" || phase === "idle" ? "idle" : "info";
  return el("span", { class: `badge ${cls}` }, [label]);
}

function subTitle(text) {
  return el("h4", { style: "margin:0;font-size:var(--fs-md);font-weight:800;color:var(--brand-1);display:flex;align-items:center;gap:7px" }, [text]);
}

function modelBoxTitle(name, subLabel) {
  return el("div", { class: "row between" }, [
    el("span", { class: "latin", style: "font-weight:700" }, [name]),
    el("span", { class: "card-sub" }, [subLabel]),
  ]);
}

/* ------------------------------ رأس الصفحة ------------------------------ */

const refreshBtn = el("button", { class: "btn ghost sm", type: "button" }, [icon("refresh", 14), S("تحديث", "Refresh")]);

root.append(
  el("div", { class: "page-head" }, [
    el("div", { class: "page-head-text" }, [
      el("div", { class: "page-title" }, [
        el("span", { class: "title-ico" }, [icon("db", 22)]),
        S("الجلسات والذاكرة", "Sessions & Memory"),
      ]),
      el("div", { class: "page-sub" }, [
        S(
          "كل جلسات التحسين الذكي محفوظة على القرص بعد كل تجربة — تصفّحها هنا، واستعرض ذاكرة التجارب الدائمة التي تتعلّم منها المحسّن عبر الجلسات.",
          "Every AI-optimizer session is persisted to disk after each trial — browse them here, plus the permanent experiment memory the optimizer learns from across sessions.",
        ),
      ]),
    ]),
    el("div", { class: "page-actions" }, [refreshBtn]),
  ]),
);

/* ------------------------------ بطاقة الجلسات ------------------------------ */

const searchInput = el("input", {
  type: "search", class: "input sm", style: "max-width:280px",
  placeholder: S("ابحث باسم النموذج أو الجلسة…", "Search by model or session…"),
  "aria-label": S("بحث في الجلسات", "Search sessions"),
});

const sessionsCard = card("history", S("جلسات التحسين الذكي", "AI optimizer sessions"), "", searchInput);
const sessionsTable = el("table", { class: "tbl" });
const sessionsTableWrap = el("div", { class: "table-wrap hidden" }, [sessionsTable]);
const sessionsEmpty = emptyBrain(
  S("لا توجد جلسات محفوظة", "No saved sessions"),
  S("شغّل جلسة تحسين من صفحة «التحسين الذكي» ثم ارجع هنا لتصفح نتائجها.",
    "Run an optimization session from the AI Optimizer page, then come back here to browse its results."),
  [el("a", { class: "btn primary sm", href: "/optimizer" }, [icon("brain", 14), S("الذهاب إلى التحسين الذكي", "Go to AI Optimizer")])],
);
sessionsCard.body.append(sessionsTableWrap, sessionsEmpty);
root.append(sessionsCard.box);

function renderSessionsTable() {
  const q = (searchInput.value || "").trim().toLowerCase();
  const rows = q
    ? allSessions.filter((s) =>
        (s.model || "").toLowerCase().includes(q) || (s.session_id || "").toLowerCase().includes(q))
    : allSessions;

  sessionsEmpty.classList.toggle("hidden", rows.length > 0);
  sessionsTableWrap.classList.toggle("hidden", rows.length === 0);
  clear(sessionsTable);
  if (!rows.length) return;

  const tb = el("tbody");
  for (const s of rows) {
    const viewBtn = el("button", { class: "btn ghost sm", type: "button" }, [icon("eye", 13), S("استعراض", "View")]);
    viewBtn.addEventListener("click", () => openDetail(s.session_id));
    tb.append(el("tr", { dataset: { sid: s.session_id } }, [
      el("td", {}, [s.model || "—"]),
      el("td", {}, [phaseBadge(s.phase)]),
      el("td", { class: "latin" }, [s.mode || "—"]),
      el("td", { class: "latin" }, [`${s.n_trials ?? 0}/${s.max_trials ?? "—"}`]),
      el("td", { class: "latin" }, [s.best_composite != null ? fmtNum(s.best_composite, 4) : "—"]),
      el("td", { title: s.updated_at ? fmtTime(s.updated_at) : "" }, [s.updated_at ? fmtRelative(s.updated_at, S) : "—"]),
      el("td", {}, [viewBtn]),
    ]));
  }
  sessionsTable.append(
    el("thead", {}, [el("tr", {}, [
      el("th", {}, [S("النموذج", "Model")]),
      el("th", {}, [S("الطور", "Phase")]),
      el("th", {}, [S("الوضع", "Mode")]),
      el("th", {}, [S("التجارب", "Trials")]),
      el("th", {}, [S("أفضل مركّب", "Best composite")]),
      el("th", {}, [S("آخر نشاط", "Last activity")]),
      el("th", {}, [S("إجراءات", "Actions")]),
    ])]),
    tb,
  );
}

async function loadSessions() {
  try {
    const data = await get("/optimizer/sessions");
    allSessions = (data?.sessions || []).slice().sort((a, b) => (b.updated_at || 0) - (a.updated_at || 0));
  } catch (err) {
    toast(err.message, "error");
    allSessions = [];
  }
  renderSessionsTable();
}

/* ------------------------------ البطاقة التفصيلية ------------------------------ */

const detailCard = card("target", S("تفاصيل الجلسة", "Session detail"));
detailCard.box.classList.add("hidden");
const detailBody = detailCard.body;
root.append(detailCard.box);

function axisGrid(axes) {
  const box = el("div", { class: "axis-grid" });
  if (!axes) return box;
  const labels = AXIS_LABELS();
  const keys = [
    ...AXIS_ORDER.filter((k) => axes[k] !== undefined),
    ...Object.keys(axes).filter((k) => !AXIS_ORDER.includes(k)),
  ];
  for (const key of keys) {
    const v = Number(axes[key]);
    if (!Number.isFinite(v)) continue;
    const level = v >= 0.75 ? "ok" : v >= 0.5 ? "mid" : "low";
    box.append(el("div", { class: `axis-tile ${level}` }, [
      el("span", { class: "ax-label", title: key }, [labels[key] || key]),
      el("span", { class: "ax-value" }, [fmtNum(v, 3)]),
      el("span", { class: "ax-bar" }, [el("span", { style: `width:${(clamp(v, 0, 1) * 100).toFixed(1)}%` })]),
    ]));
  }
  return box;
}

function audioBox(label, url, hint) {
  return el("div", { class: "audio-row" }, [
    el("div", { class: "audio-label" }, [label]),
    el("audio", { controls: true, preload: "none", src: url }),
    hint ? el("span", { class: "hint" }, [hint]) : null,
  ]);
}

async function exportReport(sessionId) {
  try {
    const report = await get(`/optimizer/report?session_id=${encodeURIComponent(sessionId)}`);
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = el("a", { href: url, download: `optimizer-report-${sessionId}.json` });
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
    toast(S("تم تنزيل تقرير JSON.", "JSON report downloaded."), "ok");
  } catch (err) {
    toast(err.message, "error");
  }
}

function renderDetail(sessionId, r) {
  clear(detailBody);

  const reportBtn = el("button", { class: "btn ghost sm", type: "button" }, [icon("download", 13), S("تقرير JSON", "JSON report")]);
  reportBtn.addEventListener("click", () => exportReport(sessionId));
  const closeBtn = el("button", { class: "btn ghost sm", type: "button" }, [icon("x", 13), S("إغلاق", "Close")]);
  closeBtn.addEventListener("click", () => detailCard.box.classList.add("hidden"));

  detailBody.append(el("div", { class: "card-head" }, [
    el("div", { class: "card-title" }, [
      el("span", { class: "card-ico" }, [icon("target", 17)]),
      `${S("جلسة", "Session")} ${(r.session_id || sessionId || "").slice(0, 14)}… — ${r.model || ""}`,
    ]),
    el("div", { class: "card-tools" }, [reportBtn, closeBtn]),
  ]));

  if (r.best) {
    detailBody.append(subTitle(S("أفضل نتيجة (استراتيجية متوازنة)", "Best result (balanced strategy)")));
    detailBody.append(axisGrid(r.best.axes));
    const chips = el("div", { class: "chip-row" });
    for (const [k, v] of Object.entries(r.best.params || {})) {
      chips.append(el("span", { class: "pchip" }, [`${k}=${v}`]));
    }
    if (r.best.composite != null) {
      chips.append(el("span", { class: "badge brand" }, [
        S("المركّب", "Composite"), " ", el("span", { class: "latin" }, [fmtNum(r.best.composite, 4)]),
      ]));
    }
    detailBody.append(chips);
  }

  const enc = encodeURIComponent(sessionId);
  detailBody.append(subTitle(S("الاستماع — خط الأساس مقابل الأفضل", "Listen — baseline vs best")));
  detailBody.append(el("div", { class: "grid cols-3" }, [
    audioBox(
      S("الأصل (مدخل البحث)", "Source (search input)"),
      audioUrl(`/optimizer/results/audio?session_id=${enc}&name=input_segment`),
    ),
    audioBox(
      S("خط الأساس", "Baseline"),
      audioUrl(`/optimizer/results/audio?session_id=${enc}&name=baseline`),
    ),
    audioBox(
      S("النتيجة المثلى", "Best result"),
      audioUrl(`/optimizer/results/audio?session_id=${enc}&name=best`),
      r.n_cache_replays != null
        ? S(`إعادة تشغيل من كاش الذاكرة: ${r.n_cache_replays} تجربة`, `${r.n_cache_replays} trials replayed from the memory cache`)
        : null,
    ),
  ]));

  if (Array.isArray(r.validation) && r.validation.length) {
    detailBody.append(subTitle(S("التحقق على بيانات محجوزة", "Validation on held-out data")));
    const vb = el("tbody");
    for (const v of r.validation) {
      const overfit = v.drop != null && v.drop < -0.02;
      vb.append(el("tr", {}, [
        el("td", { class: "latin" }, [`#${v.number ?? "—"}`]),
        el("td", { class: "num" }, [fmtNum(v.validation_composite ?? v.composite ?? 0, 4)]),
        el("td", { class: "num" }, [
          v.drop != null ? `${v.drop > 0 ? "▼" : "▲"} ${fmtNum(Math.abs(v.drop), 4)}` : "—",
        ]),
        el("td", {}, [
          overfit
            ? el("span", { class: "badge warn" }, [S("مؤشر إفراط في التلاؤم", "Overfitting sign")])
            : el("span", { class: "badge ok" }, [S("مستقر", "Stable")]),
        ]),
      ]));
    }
    detailBody.append(el("div", { class: "table-wrap" }, [
      el("table", { class: "tbl" }, [
        el("thead", {}, [el("tr", {}, [
          el("th", {}, [S("المرشّح", "Candidate")]),
          el("th", {}, [S("المركّب", "Composite")]),
          el("th", {}, [S("التغير مقابل البحث", "Δ vs search")]),
          el("th", {}, [S("الملاحظة", "Note")]),
        ])]),
        vb,
      ]),
    ]));
  }
}

async function openDetail(sessionId) {
  detailCard.box.classList.remove("hidden");
  clear(detailBody);
  detailBody.append(loading(S("جارٍ تحميل تفاصيل الجلسة…", "Loading session details…")));
  try {
    const results = await get(`/optimizer/results?session_id=${encodeURIComponent(sessionId)}`);
    renderDetail(sessionId, results);
    detailCard.box.scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (err) {
    clear(detailBody);
    detailBody.append(el("div", { class: "notice danger" }, [
      icon("alert", 16),
      `${S("تعذّر تحميل النتائج", "Could not load results")}: ${err.message}`,
    ]));
  }
}

/* ------------------------------ بطاقة الذاكرة ------------------------------ */

const memoryCard = card("brain", S("ذاكرة التجارب الدائمة", "Permanent experiment memory"));
const memoryBody = memoryCard.body;
root.append(memoryCard.box);

async function renderMemory() {
  clear(memoryBody);
  memoryBody.append(loading(S("جارٍ جلب حالة الذاكرة…", "Loading memory state…")));
  try {
    const [stats, memSessions, models] = await Promise.all([
      get("/optimizer/memory/stats").catch(() => null),
      get("/optimizer/memory/sessions").catch(() => null),
      get("/models").catch(() => []),
    ]);
    clear(memoryBody);

    if (stats) {
      const tiles = el("div", { class: "tiles" });
      const items = [
        [String(stats.n_records ?? "—"), S("سجل في الذاكرة", "Memory records")],
        [String(stats.n_reusable ?? "—"), S("قابل لإعادة الاستخدام", "Reusable")],
        [String(stats.optimizer_version ?? "—"), S("إصدار المحسّن", "Optimizer version")],
        [String(stats.n_models ?? "—"), S("نماذج مُغطاة", "Models covered")],
      ];
      for (const [v, l] of items) {
        tiles.append(el("div", { class: "tile" }, [
          el("span", { class: "t-value" }, [v]),
          el("span", { class: "t-label" }, [l]),
        ]));
      }
      memoryBody.append(tiles);
    }

    const modelNames = (Array.isArray(models) ? models : []).map((m) => m?.name).filter(Boolean).slice(0, 12);
    if (modelNames.length) {
      const grid = el("div", { class: "grid cols-2" });
      for (const name of modelNames) {
        const content = el("div", { class: "stack tight" }, [
          el("span", { class: "hint" }, [S("جارٍ الفحص…", "Checking…")]),
        ]);
        const box = el("div", { class: "card", style: "padding:var(--sp-4);gap:var(--sp-2)" }, [
          modelBoxTitle(name, S("أفضل معاملات معروفة", "Best known params")),
          content,
        ]);
        grid.append(box);

        get(`/optimizer/memory/best?model_name=${encodeURIComponent(name)}`)
          .then((res) => {
            clear(content);
            const best = res?.best_known;
            if (!best || !best.params) {
              content.append(el("span", { class: "hint" }, [
                S("لا توجد تجارب ناجحة محفوظة لهذا النموذج بعد.", "No successful experiments stored for this model yet."),
              ]));
              return;
            }
            const chips = el("div", { class: "chip-row" });
            for (const [k, v] of Object.entries(best.params)) {
              chips.append(el("span", { class: "pchip" }, [`${k}=${v}`]));
            }
            content.append(chips);
            if (best.composite != null) {
              content.append(el("span", { class: "hint" }, [
                S(`أفضل مركّب مُقاس: ${fmtNum(best.composite, 4)} — يُستخدم كنقطة بدء دافئة للجلسات القادمة.`,
                  `Best measured composite: ${fmtNum(best.composite, 4)} — used as a warm start for future sessions.`),
              ]));
            }          })
          .catch(() => {
            clear(content);
            content.append(el("span", { class: "hint" }, [
              S("لا توجد تجارب ناجحة محفوظة لهذا النموذج بعد.", "No successful experiments stored for this model yet."),
            ]));
          });
      }
      memoryBody.append(grid);
    }

    const mem = memSessions?.sessions || [];
    if (mem.length) {
      memoryBody.append(subTitle(S("ملخص الجلسات في الذاكرة", "Sessions in memory")));
      const tb = el("tbody");
      for (const s of mem.slice(0, 15)) {
        tb.append(el("tr", {}, [
          el("td", { class: "latin" }, [String(s.session_id || s.session || "—").slice(0, 16)]),
          el("td", {}, [s.model || "—"]),
          el("td", { class: "num" }, [String(s.n_trials ?? s.trials ?? "—")]),
          el("td", {}, [
            s.updated_at || s.last_at || s.first_at ? fmtRelative(s.updated_at || s.last_at || s.first_at, S) : "—",
          ]),
        ]));
      }
      memoryBody.append(el("div", { class: "table-wrap" }, [
        el("table", { class: "tbl" }, [
          el("thead", {}, [el("tr", {}, [
            el("th", {}, [S("الجلسة", "Session")]),
            el("th", {}, [S("النموذج", "Model")]),
            el("th", {}, [S("التجارب", "Trials")]),
            el("th", {}, [S("التاريخ", "Date")]),
          ])]),
          tb,
        ]),
      ]));
    }

    if (!stats && !modelNames.length && !mem.length) {
      memoryBody.append(emptyBrain(
        S("الذاكرة فارغة", "Memory is empty"),
        S("تُبنى الذاكرة تلقائيًا بعد أول جلسة تحسين مكتملة.", "Memory is built automatically after the first completed optimization session."),
      ));
    }
  } catch {
    clear(memoryBody);
    memoryBody.append(emptyBrain(
      S("تعذّر جلب حالة الذاكرة", "Could not load memory state"),
      S("تأكد من تشغيل الخادم ثم اضغط «تحديث».", "Make sure the server is running, then press “Refresh”."),
    ));
  }
}

/* ------------------------------ بطاقة التفضيلات ------------------------------ */

const prefCard = card("heart", S("تعلّم التفضيلات (A/B الأعمى)", "Preference learning (blind A/B)"));
const prefBody = prefCard.body;
root.append(prefCard.box);

async function renderPreferences() {
  clear(prefBody);
  prefBody.append(loading(S("جارٍ جلب التفضيلات…", "Loading preferences…")));
  try {
    const models = await get("/models").catch(() => []);
    const names = (Array.isArray(models) ? models : []).map((m) => m?.name).filter(Boolean);
    clear(prefBody);
    if (!names.length) {
      prefBody.append(emptyBrain(
        S("لا توجد نماذج", "No models"),
        S("تظهر التفضيلات بعد أول اختبار A/B أعمى داخل التحسين الذكي.",
          "Preferences appear after your first blind A/B test in the AI optimizer."),
      ));
      return;
    }
    const grid = el("div", { class: "grid cols-2" });
    prefBody.append(grid);

    await Promise.all(names.slice(0, 6).map(async (name) => {
      const content = el("div", { class: "stack tight" }, [
        el("span", { class: "hint" }, [S("جارٍ الفحص…", "Checking…")]),
      ]);
      const box = el("div", { class: "card", style: "padding:var(--sp-4);gap:var(--sp-2)" }, [
        modelBoxTitle(name, S("تفضيلات استماعية", "Listening preferences")),
        content,
      ]);
      grid.append(box);
      try {
        const pref = await get(`/optimizer/preferences?model_name=${encodeURIComponent(name)}`);
        clear(content);
        const n = pref?.n_preferences ?? 0;
        if (!n) {
          content.append(el("span", { class: "hint" }, [
            S("تظهر التفضيلات بعد أول اختبار A/B أعمى.", "Preferences appear after the first blind A/B test."),
          ]));
          return;
        }
        content.append(el("span", { class: "hint" }, [
          S(`عدد التفضيلات المسجّلة: ${n}`, `${n} recorded preferences`),
        ]));
        const views = pref?.parameter_views || {};
        if (Object.keys(views).length) {
          const tb = el("tbody");
          for (const [param, view] of Object.entries(views)) {
            tb.append(el("tr", {}, [
              el("td", { class: "latin" }, [param]),
              el("td", { class: "num" }, [view.preferred_mean != null ? fmtNum(view.preferred_mean, 3) : "—"]),
              el("td", { class: "num" }, [String(view.n ?? "—")]),
            ]));
          }
          content.append(el("div", { class: "table-wrap" }, [
            el("table", { class: "tbl", style: "min-width:0" }, [
              el("thead", {}, [el("tr", {}, [
                el("th", {}, [S("المعامل", "Parameter")]),
                el("th", {}, [S("المتوسط المفضّل", "Preferred mean")]),
                el("th", {}, [S("العدّة", "Count")]),
              ])]),
              tb,
            ]),
          ]));
        }
      } catch {
        clear(content);
        content.append(el("span", { class: "hint" }, [S("غير متاح.", "Unavailable.")]));
      }
    }));
  } catch {
    clear(prefBody);
    prefBody.append(emptyBrain(
      S("تعذّر جلب التفضيلات", "Could not load preferences"),
      S("تأكد من تشغيل الخادم ثم اضغط «تحديث».", "Make sure the server is running, then press “Refresh”."),
    ));
  }
}

/* ------------------------------ التحميل ------------------------------ */

searchInput.addEventListener("input", renderSessionsTable);

refreshBtn.addEventListener("click", async () => {
  setBusy(refreshBtn, true, S("جارٍ التحديث…", "Refreshing…"));
  try {
    await Promise.all([loadSessions(), renderMemory(), renderPreferences()]);
    toast(S("تم التحديث", "Refreshed"), "ok");
  } finally {
    setBusy(refreshBtn, false);
  }
});

await Promise.all([loadSessions(), renderMemory(), renderPreferences()]);
