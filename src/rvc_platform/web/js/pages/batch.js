/* ============================================================
   batch.js — صفحة التحوويل الدفعي
   ------------------------------------------------------------
   - قائمة ملفات متعددة تُحوَّل تباعًا (المحرك أحادي النموذج)
   - تقدم حقيقي لكل ملف (رفع XHR) + إلغاء/إعادة/إزالة لكل عنصر
   - إعدادات مشتركة لكل الدفعة + حارس مغادرة أثناء التنفيذ
   - تشغيل الناتج (?token=) وتنزيله لكل ملف مكتمل
   ============================================================ */

import { S } from "../core/i18n.js";
import { initShell } from "../core/shell.js";
import {
  bus, get, postFormWithProgress, getBlob, audioUrl, setUnloadGuard,
} from "../core/api.js";
import {
  el, clear, icon, fmtNum, fmtMB, fmtDuration, setBusy,
} from "../core/dom.js";
import { toast } from "../core/ui.js";

const root = initShell();

/* ------------------------------ ثوابت ------------------------------ */

const ALLOWED_RE = /\.(wav|mp3|flac|ogg|m4a|opus|webm|aac)$/i;
const MAX_CONCURRENT = 1; /* المحرك ينسّب عملياته أصلًا — نبقيها صريحة */

const STATUS_LABEL = {
  pending: S("بالانتظار", "Pending"),
  uploading: S("جارٍ الإرسال", "Uploading"),
  converting: S("جارٍ التحويل", "Converting"),
  done: S("اكتمل", "Done"),
  error: S("فشل", "Failed"),
  canceled: S("أُلغي", "Canceled"),
};

/* ------------------------------ رأس الصفحة ------------------------------ */

const clearDoneBtn = el("button", { class: "btn ghost sm", type: "button", id: "b-clear-done" }, [
  icon("trash", 14), S("مسح المكتملة", "Clear completed"),
]);
const startBtn = el("button", { class: "btn primary", type: "button", id: "b-start" }, [
  icon("play", 15), S("ابدأ التحويل", "Start Batch"),
]);

root.append(
  el("div", { class: "page-head" }, [
    el("div", { class: "page-head-text" }, [
      el("div", { class: "page-title" }, [
        el("span", { class: "title-ico" }, [icon("list", 22)]),
        S("التحويل الدفعي", "Batch Convert"),
      ]),
      el("div", { class: "page-sub" }, [
        S(
          "حوّل عدة ملفات صوتية دفعة واحدة بنفس الإعدادات — تُنفَّذ تباعًا مع تقدم حقيقي ومشغّل ونتيجة قابلة للتنزيل لكل ملف.",
          "Convert multiple audio files in one batch with shared settings — executed sequentially with real progress, a player and a downloadable result per file.",
        ),
      ]),
    ]),
    el("div", { class: "page-actions" }, [clearDoneBtn, startBtn]),
  ]),
);

const bento = el("div", { class: "bento" });
root.append(bento);

function card(ico, title, { span = "b-span-6", id = "", tools = [] } = {}) {
  const body = el("div", { class: "card-body" });
  bento.append(el("div", { class: `card ${span}${id ? ` ${id}` : ""}` }, [
    el("div", { class: "card-head" }, [
      el("div", { class: "card-title" }, [el("span", { class: "card-ico" }, [icon(ico, 17)]), title]),
      tools.length ? el("div", { class: "card-tools" }, tools) : null,
    ]),
    body,
  ]));
  return body;
}

/* ------------------------------ حالة الصفحة ------------------------------ */

const queue = []; /* {id, file, status, progress, result, error, controller} */
let uid = 0;
let running = false;
let settings = null;

/* ------------------------------ بطاقة المحرك ------------------------------ */

const engineBody = card("bolt", S("حالة المحرك", "Engine Status"), {
  span: "b-span-12",
  id: "b-engine",
  tools: [el("a", { class: "btn ghost sm", href: "/models" }, [icon("layers", 14), S("النماذج", "Models")])],
});

function renderEngine(engine) {
  clear(engineBody);
  if (!engine) {
    engineBody.append(el("div", { class: "notice danger" }, [
      icon("alert", 17),
      el("span", {}, [S("تعذّر جلب حالة المحرك — تأكد من تشغيل الخادم.", "Could not fetch engine status — make sure the server is running.")]),
    ]));
    return;
  }
  const model = engine.loaded_model;
  if (engine.status === "ready" && model) {
    engineBody.append(el("div", { class: "notice ok" }, [
      icon("check", 17),
      el("span", {}, [
        S("المحرك جاهز — النموذج المحمّل: ", "Engine ready — loaded model: "),
        el("span", { class: "latin bold" }, [model.name]),
        model.sample_rate ? ` · ${(model.sample_rate / 1000).toFixed(0)} kHz` : "",
        model.version ? ` · ${model.version}` : "",
      ]),
    ]));
    return;
  }
  engineBody.append(el("div", { class: "notice warn" }, [
    icon("alert", 17),
    el("span", {}, [
      engine.message
        ? el("span", { class: "latin ltr" }, [engine.message])
        : S("المحرك غير جاهز — ", "Engine not ready — "),
      !engine.message ? el("a", { href: "/models" }, [S("حمّل نموذجًا من صفحة النماذج", "load a model from the Models page")]) : null,
      !engine.message ? "." : null,
    ]),
  ]));
}

const offSystem = bus.on("system", (system) => {
  if (!system) return;
  renderEngine({
    status: system.engine,
    message: system.engine_message,
    loaded_model: system.loaded_model,
  });
});

/* ------------------------------ بطاقة الملفات ------------------------------ */

const filesBody = card("upload", S("الملفات", "Files"), { id: "b-files" });

const dzBox = el("div", { class: "stack tight", style: "align-items:center" });
const dropzone = el("div", {
  class: "dropzone",
  id: "b-drop",
  tabindex: "0",
  role: "button",
  "aria-label": S("إضافة ملفات صوتية للتحويل الدفعي", "Add audio files to the batch queue"),
}, [
  dzBox,
]);
const fileInput = el("input", {
  type: "file", accept: "audio/*", multiple: true,
  id: "b-file", style: "display:none", "aria-hidden": "true", tabindex: "-1",
});

dzBox.replaceChildren(
  icon("upload", 28),
  el("div", { class: "dz-title" }, [S("أفلِت ملفات الصوت هنا أو اضغط للاختيار", "Drop audio files here or click to browse")]),
  el("div", { class: "dz-hint" }, ["WAV / MP3 / FLAC / OGG / M4A / OPUS / WebM / AAC"]),
);
filesBody.append(dropzone, fileInput);

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (ev) => {
  if (ev.key === "Enter" || ev.key === " ") {
    ev.preventDefault();
    fileInput.click();
  }
});
for (const evt of ["dragenter", "dragover"]) {
  dropzone.addEventListener(evt, (ev) => { ev.preventDefault(); dropzone.classList.add("over"); });
}
for (const evt of ["dragleave", "drop"]) {
  dropzone.addEventListener(evt, (ev) => { ev.preventDefault(); dropzone.classList.remove("over"); });
}
dropzone.addEventListener("drop", (ev) => {
  ev.preventDefault();
  addFiles(ev.dataTransfer?.files || []);
});
fileInput.addEventListener("change", () => {
  addFiles(fileInput.files);
  fileInput.value = "";
});

function addFiles(list) {
  let added = 0;
  for (const file of Array.from(list || [])) {
    if (!ALLOWED_RE.test(file.name)) {
      toast(S(`تخطي ${file.name} — صيغة غير مدعومة`, `Skipped ${file.name} — unsupported format`), "warn");
      continue;
    }
    queue.push({
      id: ++uid, file, status: "pending", progress: 0,
      result: null, error: null, controller: null,
    });
    added += 1;
  }
  if (added) {
    renderQueue();
    toast(S(`أُضيف ${added} ملفًا إلى القائمة`, `Added ${added} file(s) to the queue`), "ok");
  }
}

/* ------------------------------ بطاقة الإعدادات المشتركة ------------------------------ */

const settingsBody = card("settings", S("الإعدادات المشتركة", "Shared Settings"), { id: "b-settings" });

const SLIDER_DEFS = [
  { key: "pitch_shift", ar: "إزاحة النغمة (أنصاف نغمات)", en: "Pitch shift (semitones)", min: -24, max: 24, step: 1, fmt: (v) => `${v > 0 ? "+" : ""}${Math.round(v)}` },
  { key: "index_rate", ar: "قوة الفهرس", en: "Index strength", min: 0, max: 1, step: 0.01, fmt: (v) => fmtNum(v, 2) },
  { key: "rms_mix_rate", ar: "مزج الطاقة", en: "RMS mix", min: 0, max: 1, step: 0.01, fmt: (v) => fmtNum(v, 2) },
  { key: "protect", ar: "حماية السواكن", en: "Protect", min: 0, max: 0.5, step: 0.01, fmt: (v) => fmtNum(v, 2) },
  { key: "filter_radius", ar: "تنعيم النغمة", en: "F0 smoothing", min: 0, max: 7, step: 1, fmt: (v) => String(Math.round(v)) },
  { key: "formant_shift", ar: "إزاحة الفورمانت", en: "Formant shift", min: -12, max: 12, step: 0.5, fmt: (v) => fmtNum(v, 1) },
];

const inputs = {};
for (const def of SLIDER_DEFS) {
  const value = 0;
  const val = el("span", { class: "slider-val" }, [def.fmt(value)]);
  const range = el("input", {
    type: "range", id: `b-${def.key}`, min: String(def.min), max: String(def.max),
    step: String(def.step), value: String(value), "aria-label": S(def.ar, def.en),
  });
  range.addEventListener("input", () => { val.textContent = def.fmt(range.value); });
  inputs[def.key] = range;
  settingsBody.append(el("div", { class: "slider-row" }, [
    el("div", { class: "stack tight", style: "min-width:0" }, [
      el("label", { for: `b-${def.key}` }, [S(def.ar, def.en)]),
      range,
    ]),
    val,
  ]));
}
settingsBody.append(el("div", { class: "hint" }, [
  S("تُطبَّق هذه القيم على كل ملفات الدفعة.", "These values apply to every file in the batch."),
]));

async function refreshSettings() {
  try {
    const data = await get("/convert/settings");
    settings = data.defaults || {};
    const d = settings;
    for (const def of SLIDER_DEFS) {
      if (d[def.key] === undefined) continue;
      inputs[def.key].value = String(d[def.key]);
      const row = inputs[def.key].closest(".slider-row");
      const label = row?.querySelector(".slider-val");
      if (label) label.textContent = def.fmt(d[def.key]);
    }
    renderEngine(data.engine);
  } catch (err) {
    renderEngine(null);
    toast(err.message, "error");
  }
}

/* ------------------------------ قائمة الانتظار ------------------------------ */

const countBadge = el("span", { class: "badge idle" }, ["0"]);
const queueBody = card("list", S("قائمة الانتظار", "Queue"), {
  span: "b-span-12",
  id: "b-queue",
  tools: [countBadge],
});

const queueList = el("div", { class: "stack", style: "gap:10px" });
const emptyHint = el("div", { class: "empty-state" }, [
  icon("list", 32),
  el("div", { class: "es-title" }, [S("القائمة فارغة", "The queue is empty")]),
  el("div", { class: "es-hint" }, [S("أضف ملفات من الأعلى ثم اضغط «ابدأ التحويل».", "Add files above, then press “Start Batch”.")]),
]);
queueBody.append(queueList, emptyHint);

function statusIcon(item) {
  if (item.status === "done") return icon("check", 16);
  if (item.status === "error") return icon("alert", 16);
  if (item.status === "uploading" || item.status === "converting") return icon("bolt", 16);
  return icon("wave", 16);
}

function renderQueue() {
  countBadge.textContent = S(`${queue.length} ملف`, `${queue.length} file(s)`);
  emptyHint.classList.toggle("hidden", queue.length > 0);
  queueList.replaceChildren();

  for (const item of queue) {
    const active = item.status === "uploading" || item.status === "converting";
    const rowCls = item.status === "done" ? "done"
      : item.status === "error" ? "error"
      : active ? "active" : "";

    const sub = el("div", { class: "qi-sub" }, [
      el("span", { class: "latin" }, [fmtMB(item.file.size / 1048576)]),
      el("span", {}, [STATUS_LABEL[item.status] || item.status]),
      item.result
        ? el("span", {}, [
          `${fmtDuration(item.result.duration_s, S)} → ${fmtDuration(item.result.processing_s, S)}`,
        ])
        : null,
      item.result
        ? el("span", { class: "latin" }, [`RTF ×${fmtNum(item.result.realtime_factor, 2)}`])
        : null,
    ]);

    /* أزرار كل عنصر */
    const actions = el("div", { class: "qi-actions" });
    if (active) {
      actions.append(el("button", {
        class: "btn ghost sm", type: "button",
        title: S("إلغاء هذا الملف", "Cancel this file"),
        "aria-label": S("إلغاء هذا الملف", "Cancel this file"),
        onclick: () => cancelItem(item),
      }, [icon("stop", 13)]));
    } else if (item.status === "error" || item.status === "canceled") {
      actions.append(el("button", {
        class: "btn ghost sm", type: "button",
        title: S("إعادة المحاولة", "Retry"),
        "aria-label": S("إعادة المحاولة", "Retry"),
        onclick: () => {
          item.status = "pending";
          item.error = null;
          item.progress = 0;
          renderQueue();
        },
      }, [icon("refresh", 13)]));
    }
    actions.append(el("button", {
      class: "btn ghost sm", type: "button",
      title: S("إزالة من القائمة", "Remove from queue"),
      "aria-label": S("إزالة من القائمة", "Remove from queue"),
      onclick: () => {
        cancelItem(item);
        const idx = queue.indexOf(item);
        if (idx >= 0) queue.splice(idx, 1);
        renderQueue();
      },
    }, [icon("trash", 13)]));

    const row = el("div", { class: `qi-row ${rowCls}` }, [
      el("div", { class: "qi-line1" }, [
        el("span", { class: "qi-ico" }, [statusIcon(item)]),
        el("span", { class: "qi-name" }, [item.file.name]),
        actions,
      ]),
      sub,
      active
        ? el("div", { class: "progress thin" }, [
          el("span", { class: "bar", style: `width:${Math.round(item.progress * 100)}%` }),
        ])
        : null,
      item.error ? el("div", { class: "qi-err" }, [item.error]) : null,
    ]);

    /* صف النتيجة للمكتمل: مشغّل كامل العرض + تنزيل */
    if (item.status === "done" && item.result) {
      const dlBtn = el("button", { class: "btn ghost sm", type: "button" }, [
        icon("download", 13), S("تنزيل", "Download"),
      ]);
      dlBtn.addEventListener("click", async () => {
        setBusy(dlBtn, true, S("جارٍ التنزيل…", "Downloading…"));
        try {
          const blob = await getBlob(`/convert/results/${encodeURIComponent(item.result.output_path)}/download`);
          const url = URL.createObjectURL(blob);
          const a = el("a", { href: url, download: `${item.result.output_path}.wav` });
          document.body.append(a);
          a.click();
          a.remove();
          setTimeout(() => URL.revokeObjectURL(url), 5000);
        } catch (err) {
          toast(err.message, "error");
        } finally {
          setBusy(dlBtn, false);
        }
      });
      row.append(el("div", { class: "row tight", style: "align-items:center" }, [
        el("audio", {
          controls: true, preload: "none",
          src: audioUrl(`/convert/results/${encodeURIComponent(item.result.output_path)}/download`),
          style: "flex:1;min-width:220px;height:38px",
        }),
        dlBtn,
      ]));
    }

    queueList.append(row);
  }
}

function cancelItem(item) {
  if (item.controller) {
    try { item.controller.abort(); } catch { /* noop */ }
  }
  if (item.status === "uploading" || item.status === "converting") {
    item.status = "canceled";
    renderQueue();
  }
}

/* تحديث خفيف مُقيَّد أثناء تدفقات تقدم الرفع */
let softTimer = null;
function renderQueueSoft() {
  if (softTimer) return;
  softTimer = setTimeout(() => {
    softTimer = null;
    renderQueue();
  }, 180);
}

/* ------------------------------ التنفيذ التتابعي ------------------------------ */

async function runBatch() {
  if (running) {
    toast(S("الدفعة قيد التنفيذ بالفعل", "A batch is already running"), "warn");
    return;
  }
  const pending = queue.filter((i) => i.status === "pending");
  if (!pending.length) {
    toast(S("لا توجد ملفات بانتظار التحويل", "No files are waiting for conversion"), "warn");
    return;
  }

  /* تحقق من المحرك قبل بدء الدفعة */
  try {
    const data = await get("/convert/settings");
    renderEngine(data.engine);
    const eng = data.engine;
    if (!eng || eng.status !== "ready" || !eng.loaded_model) {
      toast(S("المحرك غير جاهز — حمّل نموذجًا من صفحة النماذج أولًا.", "Engine not ready — load a model from the Models page first."), "error");
      return;
    }
  } catch (err) {
    toast(err.message, "error");
    return;
  }

  running = true;
  setUnloadGuard(S("جارٍ تحويل دفعة ملفات — الخروج سيوقف العملية", "A batch conversion is running — leaving will stop it"));
  setBusy(startBtn, true, S("جارٍ التحويل…", "Converting…"));

  let ok = 0;
  const total = pending.length;
  for (const item of pending) {
    if (item.status !== "pending") continue; /* أُلغي أو أُزيل أثناء الانتظار */
    item.status = "uploading";
    item.progress = 0;
    renderQueue();

    try {
      const form = new FormData();
      form.append("file", item.file, item.file.name);
      for (const def of SLIDER_DEFS) {
        const input = inputs[def.key];
        if (!input) continue;
        const v = parseFloat(input.value) || 0;
        form.append(def.key, String(v));
      }
      item.controller = new AbortController();
      const result = await postFormWithProgress("/convert", form, (p) => {
        item.progress = p;
        if (p >= 1) item.status = "converting"; /* اكتمل الرفع → معالجة الخادم */
        renderQueueSoft();
      }, { signal: item.controller.signal });
      item.result = result;
      item.status = "done";
      item.progress = 1;
      ok += 1;
    } catch (err) {
      if (err.detail === "aborted") item.status = "canceled";
      else {
        item.status = "error";
        item.error = err.message;
      }
    } finally {
      item.controller = null;
      renderQueue();
    }
  }

  running = false;
  setUnloadGuard("");
  setBusy(startBtn, false);
  toast(
    S(`اكتملت الدفعة: ${ok}/${total} ملف نُفِّذ بنجاح`, `Batch finished: ${ok}/${total} file(s) succeeded`),
    ok === total ? "ok" : "warn",
  );
}

startBtn.addEventListener("click", runBatch);

clearDoneBtn.addEventListener("click", () => {
  const keep = queue.filter((i) => i.status !== "done");
  if (keep.length === queue.length) {
    toast(S("لا توجد عناصر مكتملة للمسح", "No completed items to clear"), "info");
    return;
  }
  queue.length = 0;
  queue.push(...keep);
  renderQueue();
  toast(S("تم مسح العناصر المكتملة", "Completed items cleared"), "ok");
});

/* ------------------------------ التحميل والتنظيف ------------------------------ */

renderQueue();
await refreshSettings();

window.addEventListener("pagehide", () => {
  offSystem();
  setUnloadGuard("");
  for (const item of queue) {
    if (item.controller) {
      try { item.controller.abort(); } catch { /* noop */ }
    }
  }
  if (softTimer) clearTimeout(softTimer);
}, { once: true });
