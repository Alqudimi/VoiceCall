/* ============================================================
   convert.js — صفحة تحويل الملفات (استوديو الملف الواحد)
   ------------------------------------------------------------
   - بطاقة محرك حيّة (bus/system) + إشعار تحذيري عند غياب النموذج
   - منطقة إسقاط + تسجيل ميكروفون (مؤقّت MM:SS + مقياس مستوى rAF)
   - إعدادات تحويل كاملة مع تسميات قيم حيّة + حفظ محلي
   - إشعار إعدادات «التحسين الذكي» (تطبيق / استعادة)
   - رفع بتقدم حقيقي ثم مقارنة الأصلي/المحوّل + إحصاءات
   ============================================================ */

import { S } from "../core/i18n.js";
import { initShell } from "../core/shell.js";
import {
  bus, get, postFormWithProgress, getBlob, f0MethodSelect, ENGINE_LABELS,
} from "../core/api.js";
import {
  el, clear, icon, fmtNum, fmtMB, fmtDuration, saveLocal, loadLocal, setBusy,
} from "../core/dom.js";
import { toast } from "../core/ui.js";

const root = initShell();

/* ------------------------------ ثوابت وحالة ------------------------------ */

const AUDIO_ACCEPT = ".wav,.mp3,.flac,.ogg,.m4a,.aac,.opus,.webm,audio/*";
const AUDIO_RE = /\.(wav|mp3|flac|ogg|m4a|aac|opus|webm)$/i;
const CV_PREFS_KEY = "ivs_convert_settings_v1";

const state = {
  file: null,
  fileUrl: null,
  fileDuration: null,
  engineReady: false,
  result: null,
  resultUrl: null,
};

/* ------------------------------ رأس الصفحة ------------------------------ */

root.append(
  el("div", { class: "page-head" }, [
    el("div", { class: "page-head-text" }, [
      el("div", { class: "page-title" }, [
        el("span", { class: "title-ico" }, [icon("wave", 22)]),
        S("تحويل الملفات", "Convert Files"),
      ]),
      el("div", { class: "page-sub" }, [
        S(
          "حوّل ملفًا صوتيًا واحدًا بالنموذج المحمّل — ارفع ملفًا أو سجّل من الميكروفون، اضبط الإعدادات، ثم قارن النتيجة بالأصل.",
          "Convert a single audio file with the loaded model — upload a file or record from the mic, tune the settings, then compare the result with the original.",
        ),
      ]),
    ]),
    el("div", { class: "page-actions" }, [
      el("a", { class: "btn ghost sm", href: "/batch" }, [icon("list", 14), S("التحويل الدفعي", "Batch")]),
      el("a", { class: "btn ghost sm", href: "/history" }, [icon("history", 14), S("السجل", "History")]),
    ]),
  ]),
);

const bento = el("div", { class: "bento" });
root.append(bento);

function card(ico, title, { span = "b-span-6", id = "", tools = [] } = {}) {
  const body = el("div", { class: "card-body" });
  const box = el("div", { class: `card ${span}${id ? ` ${id}` : ""}` }, [
    el("div", { class: "card-head" }, [
      el("div", { class: "card-title" }, [el("span", { class: "card-ico" }, [icon(ico, 17)]), title]),
      tools.length ? el("div", { class: "card-tools" }, tools) : null,
    ]),
    body,
  ]);
  bento.append(box);
  return { box, body };
}

/* ------------------------------ بطاقة المحرك ------------------------------ */

const engineBody = card("bolt", S("المحرك والنموذج", "Engine & Model"), {
  span: "b-span-12",
  id: "convert-engine",
  tools: [el("a", { class: "btn ghost sm", href: "/models" }, [icon("layers", 14), S("إدارة النماذج", "Models")])],
}).body;

/* ------------------------------ بطاقة الملف المصدر ------------------------------ */

const inputBody = card("upload", S("الملف المصدر", "Source File"), { id: "convert-input" }).body;

/* منطقة الإسقاط */
const dzBox = el("div", { class: "stack tight", style: "align-items:center" });
const dropzone = el("div", {
  class: "dropzone",
  id: "convert-dropzone",
  tabindex: "0",
  role: "button",
  "aria-label": S("اختيار ملف صوتي للتحويل", "Choose an audio file to convert"),
}, [dzBox]);
const fileInput = el("input", {
  type: "file", accept: AUDIO_ACCEPT, id: "convert-file", style: "display:none",
  "aria-hidden": "true", tabindex: "-1",
});

/* مستضيف خفي لعارض بيانات الملف (قراءة المدة) */
const probeHost = el("div", { class: "hidden", "aria-hidden": "true" });

/* صندوق التسجيل الصوتي */
const recBtn = el("button", { class: "btn", type: "button", id: "convert-record-btn" }, [
  icon("mic", 16), S("تسجيل من الميكروفون", "Record from mic"),
]);
const recStopBtn = el("button", { class: "btn danger hidden", type: "button", id: "convert-record-stop" }, [
  icon("stop", 16), S("إيقاف التسجيل", "Stop recording"),
]);
const recTimer = el("span", { class: "rec-badge latin hidden", id: "convert-record-timer" }, ["00:00"]);
const recLevelFill = el("span");
const recLevel = el("div", {
  class: "level-bar hidden", id: "convert-record-level",
  style: "flex:1;min-width:130px;max-width:240px",
}, [recLevelFill]);

inputBody.append(
  dropzone,
  fileInput,
  el("div", { class: "row" }, [recBtn, recStopBtn, recTimer, recLevel]),
  el("div", { class: "hint" }, [
    S(
      "بديل عن الملف: سجّل صوتك مباشرة ثم حوّله — يُعامل التسجيل كملف مدخل في نفس المسار.",
      "Instead of a file, record your voice and convert it — the recording feeds the exact same pipeline.",
    ),
  ]),
  probeHost,
);

/* ------------------------------ بطاقة الإعدادات ------------------------------ */

const settingsBody = card("settings", S("إعدادات التحويل", "Conversion Settings"), { id: "convert-settings" }).body;

/* إشعار إعدادات «التحسين الذكي» */
const optBox = el("div");

const SLIDERS = [
  { key: "pitch_shift", ar: "انزياح النغمة", en: "Pitch shift", latin: "semitones", min: -24, max: 24, step: 1, def: 0, id: "cv-pitch" },
  { key: "index_rate", ar: "نسبة الفهرس", en: "Index rate", latin: "0..1", min: 0, max: 1, step: 0.01, def: 0, id: "cv-index" },
  { key: "filter_radius", ar: "نصف قطر المرشح", en: "Filter radius", latin: "0..7", min: 0, max: 7, step: 1, def: 3, id: "cv-filter" },
  { key: "rms_mix_rate", ar: "مزج الشدة (RMS)", en: "RMS mix rate", latin: "0..1", min: 0, max: 1, step: 0.01, def: 0.25, id: "cv-rms" },
  { key: "protect", ar: "حماية السواكن", en: "Protect", latin: "0..0.5", min: 0, max: 0.5, step: 0.01, def: 0.33, id: "cv-protect" },
  { key: "formant_shift", ar: "إزاحة الفورمانت", en: "Formant shift", latin: "semitones", min: -12, max: 12, step: 0.5, def: 0, id: "cv-formant" },
];

const f0Select = f0MethodSelect("rmvpe", "cv-f0");

const srSelect = el("select", { class: "select", id: "cv-out-sr" }, [
  el("option", { value: "", selected: true }, [S("معدل النموذج الأصلي (بدون تغيير)", "Model native (unchanged)")]),
  el("option", { value: "32000" }, ["32 kHz"]),
  el("option", { value: "40000" }, ["40 kHz"]),
  el("option", { value: "44100" }, ["44.1 kHz"]),
  el("option", { value: "48000" }, ["48 kHz"]),
]);

const denoiseCheck = el("input", { type: "checkbox", id: "cv-denoise" });
const normalizeCheck = el("input", { type: "checkbox", id: "cv-normalize", checked: true });
const autoPitchCheck = el("input", { type: "checkbox", id: "cv-auto-pitch" });

const upBar = el("span", { class: "bar", style: "width:0%" });
const upLabel = el("span", {}, ["…"]);
const progressBox = el("div", { class: "hidden" }, [
  el("div", { class: "progress thin" }, [upBar]),
  el("div", { class: "hint" }, [upLabel]),
]);

const convertBtn = el("button", {
  class: "btn primary block lg", type: "button", id: "convert-btn", disabled: true,
}, [icon("play", 17), S("تحويل الملف", "Convert File")]);

/* بناء صفوف المنزلقات */
const sliderRows = {};
for (const def of SLIDERS) {
  const input = el("input", {
    type: "range", id: def.id, min: String(def.min), max: String(def.max),
    step: String(def.step), value: String(def.def),
    "aria-label": `${S(def.ar, def.en)} (${def.latin})`,
  });
  const val = el("span", { class: "slider-val" }, [fmtSliderValue(def.def, def.step)]);
  input.addEventListener("input", () => { val.textContent = fmtSliderValue(input.value, def.step); });
  const row = el("div", { class: "slider-row", id: `row-${def.key}` }, [
    el("div", { class: "stack tight", style: "min-width:0" }, [
      el("label", { for: def.id }, [
        S(def.ar, def.en), " ", el("span", { class: "latin xs muted" }, [def.latin]),
      ]),
      input,
    ]),
    val,
  ]);
  sliderRows[def.key] = { row, input, val, def };
  settingsBody.append(row);
}
const indexRateRow = sliderRows.index_rate.row;

settingsBody.append(
  optBox,
  el("div", { class: "field" }, [
    el("label", { for: "cv-f0" }, [S("طريقة استخراج الطبقة", "f0 extraction method"), " ", el("span", { class: "latin xs muted" }, ["f0 method"])]),
    f0Select,
  ]),
  el("div", { class: "field" }, [
    el("label", { for: "cv-out-sr" }, [S("معدل العينة الناتج", "Output sample rate"), " ", el("span", { class: "latin xs muted" }, ["output SR"])]),
    srSelect,
    el("span", { class: "hint" }, [S("اتركه «بدون تغيير» لإخراج بمعدل النموذج الأصلي.", "Leave it unchanged to output at the model's native rate.")]),
  ]),
  el("div", { class: "row tight" }, [
    el("label", { class: "check" }, [denoiseCheck, el("span", {}, [S("إزالة الضجيج قبل التحويل", "Denoise before conversion")])]),
    el("label", { class: "check" }, [normalizeCheck, el("span", {}, [S("توحيد مستوى الصوت", "Normalize loudness")])]),
    el("label", { class: "check" }, [autoPitchCheck, el("span", {}, [S("نغمة تلقائية", "Auto pitch")])]),
  ]),
  progressBox,
  convertBtn,
);

/* ضع إشعار المحسّن أعلى المنزلقات */
settingsBody.prepend(optBox);

/* ------------------------------ بطاقة النتيجة ------------------------------ */

const resultCard = card("speaker", S("النتيجة والمقارنة", "Result & Comparison"), {
  span: "b-span-12",
  id: "convert-result",
});
resultCard.box.classList.add("hidden");

/* ------------------------------ المحرك (حيّ) ------------------------------ */

function renderEngine(engine) {
  if (!engine) return;
  const model = engine.loaded_model;
  const ready = engine.status === "ready" && Boolean(model);
  state.engineReady = ready;

  const cls = engine.status === "ready" ? "ok"
    : engine.status === "error" ? "bad"
    : ["loading", "busy"].includes(engine.status) ? "warn" : "idle";

  clear(engineBody);
  engineBody.append(el("div", { class: "row" }, [
    el("span", { class: `badge ${cls} dot` }, [ENGINE_LABELS[engine.status] || engine.status || "—"]),
    model
      ? el("span", { class: "badge brand latin" }, [model.name])
      : el("span", { class: "badge idle" }, [S("لا يوجد نموذج محمّل", "No model loaded")]),
    model
      ? el("span", { class: "badge idle latin" }, [`${(model.sample_rate / 1000).toFixed(0)} kHz · ${model.version || "v2"}`])
      : null,
    model
      ? (model.index_path
        ? el("span", { class: "badge ok" }, [S("فهرس الاسترجاع مرفق", "Index attached")])
        : el("span", { class: "badge warn" }, [S("بلا فهرس استرجاع", "No index")]))
      : null,
  ]));

  if (engine.message) {
    engineBody.append(el("div", { class: "small dim latin ltr" }, [engine.message]));
  }

  if (!ready) {
    engineBody.append(el("div", { class: "notice warn" }, [
      icon("alert", 17),
      el("span", {}, [
        S("يتطلب التحويل نموذجًا محمّلًا في المحرك — ", "Conversion requires a model loaded in the engine — "),
        el("a", { href: "/models" }, [S("حمّل نموذجًا أولًا من صفحة النماذج", "load one from the Models page first")]),
        ".",
      ]),
    ]));
  }

  /* إخفاء منزلق نسبة الفهرس عندما لا يملك النموذج فهرسًا */
  indexRateRow.classList.toggle("hidden", !(model && model.index_path));
  updateConvertButton();
}

const offSystem = bus.on("system", (system) => {
  if (!system) return;
  renderEngine({
    status: system.engine,
    message: system.engine_message,
    loaded_model: system.loaded_model,
  });
});

/* ------------------------------ منطقة الإسقاط ------------------------------ */

function renderDropzoneIdle() {
  dzBox.replaceChildren(
    icon("upload", 28),
    el("div", { class: "dz-title" }, [S("اسحب ملفًا صوتيًا هنا أو اضغط للاختيار", "Drop an audio file here or click to browse")]),
    el("div", { class: "dz-hint" }, ["WAV / MP3 / FLAC / OGG / M4A / AAC / OPUS / WebM"]),
  );
}

function renderDropzoneFile(file) {
  const durEl = el("div", { class: "dz-hint" }, [S("جارٍ قراءة المدة…", "Reading duration…")]);
  dzBox.replaceChildren(
    icon("wave", 28),
    el("div", { class: "dz-title latin", style: "word-break:break-all" }, [file.name]),
    el("div", { class: "dz-hint" }, [fmtMB(file.size / 1048576)]),
    durEl,
    el("div", { class: "dz-hint" }, [S("اضغط أو أفلت ملفًا آخر للاستبدال", "Click or drop another file to replace")]),
  );

  /* عارض خفي لقراءة المدة من بيانات الملف */
  clear(probeHost);
  const probe = el("audio", { src: state.fileUrl, preload: "metadata" });
  probe.addEventListener("loadedmetadata", () => {
    state.fileDuration = Number.isFinite(probe.duration) ? probe.duration : null;
    durEl.textContent = state.fileDuration
      ? S(`المدة: ${fmtDuration(state.fileDuration, S)}`, `Duration: ${fmtDuration(state.fileDuration, S)}`)
      : S("تعذّر تحديد المدة", "Could not determine duration");
  });
  probe.addEventListener("error", () => {
    state.fileDuration = null;
    durEl.textContent = S("تعذّرت قراءة البيانات في المتصفح — سيحاول الخادم معالجته.", "Browser could not read the metadata — the server will try anyway.");
  });
  probeHost.append(probe);
}

function selectFile(file) {
  if (state.fileUrl) URL.revokeObjectURL(state.fileUrl);
  state.file = file;
  state.fileDuration = null;
  state.fileUrl = URL.createObjectURL(file);
  renderDropzoneFile(file);
  updateConvertButton();
}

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
  const files = Array.from(ev.dataTransfer?.files || []);
  const audio = files.find((f) => f.type.startsWith("audio") || AUDIO_RE.test(f.name));
  if (audio) selectFile(audio);
  else toast(S("الملف المُسقط ليس ملفًا صوتيًا مدعومًا.", "The dropped file is not a supported audio file."), "error");
});
fileInput.addEventListener("change", () => {
  const f = fileInput.files && fileInput.files[0];
  if (f) selectFile(f);
});

/* ------------------------------ التسجيل من الميكروفون ------------------------------ */

let recorder = null;
let recChunks = [];
let recStream = null;
let recTick = null;
let recCtx = null;
let recRaf = null;
let recStartedAt = 0;
const REC_MIME = (window.MediaRecorder && MediaRecorder.isTypeSupported && MediaRecorder.isTypeSupported("audio/webm"))
  ? "audio/webm" : "";

function mmss(seconds) {
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function teardownRecorder() {
  if (recTick) clearInterval(recTick);
  if (recRaf) cancelAnimationFrame(recRaf);
  if (recCtx) { try { recCtx.close(); } catch { /* ignore */ } }
  if (recStream) recStream.getTracks().forEach((t) => t.stop());
  if (recorder && recorder.state !== "inactive") { try { recorder.stop(); } catch { /* ignore */ } }
  recorder = null; recStream = null; recCtx = null; recRaf = null; recTick = null;
  recBtn.classList.remove("hidden");
  recStopBtn.classList.add("hidden");
  recTimer.classList.add("hidden");
  recLevel.classList.add("hidden");
  recTimer.textContent = "00:00";
  recLevelFill.style.width = "0%";
}

if (recBtn && navigator.mediaDevices && window.MediaRecorder) {
  recBtn.addEventListener("click", async () => {
    if (recorder && recorder.state === "recording") return;
    try {
      recStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (err) {
      toast(S(`تعذّر الوصول إلى الميكروفون: ${err.message}`, `Microphone access failed: ${err.message}`), "error");
      return;
    }
    recChunks = [];
    recorder = new MediaRecorder(recStream, REC_MIME ? { mimeType: REC_MIME } : undefined);
    recorder.ondataavailable = (ev) => { if (ev.data && ev.data.size) recChunks.push(ev.data); };
    recorder.onstop = () => {
      const blob = new Blob(recChunks, { type: recorder.mimeType || "audio/webm" });
      const ext = (recorder.mimeType || "audio/webm").includes("ogg") ? "ogg" : "webm";
      const file = new File([blob], `mic_recording_${Date.now()}.${ext}`, { type: blob.type });
      teardownRecorder();
      selectFile(file);
      toast(S("تم التسجيل — الملف جاهز للتحويل.", "Recording captured — ready to convert."), "ok");
    };
    recorder.start(250);
    recStartedAt = Date.now();

    recBtn.classList.add("hidden");
    recStopBtn.classList.remove("hidden");
    recTimer.classList.remove("hidden");
    recLevel.classList.remove("hidden");

    /* مؤقّت MM:SS */
    recTick = setInterval(() => {
      recTimer.textContent = mmss((Date.now() - recStartedAt) / 1000);
    }, 500);

    /* مقياس ذروة المستوى عبر AnalyserNode */
    recCtx = new (window.AudioContext || window.webkitAudioContext)();
    const src = recCtx.createMediaStreamSource(recStream);
    const analyser = recCtx.createAnalyser();
    analyser.fftSize = 256;
    src.connect(analyser);
    const buf = new Uint8Array(analyser.frequencyBinCount);
    const loop = () => {
      analyser.getByteTimeDomainData(buf);
      let peak = 0;
      for (let i = 0; i < buf.length; i += 1) peak = Math.max(peak, Math.abs(buf[i] - 128));
      recLevelFill.style.width = `${Math.min(100, (peak / 128) * 100)}%`;
      recRaf = requestAnimationFrame(loop);
    };
    loop();
  });

  recStopBtn.addEventListener("click", () => {
    if (recorder && recorder.state === "recording") recorder.stop();
  });
}

/* ------------------------------ الإعدادات: قيم/حفظ/استعادة ------------------------------ */

function fmtSliderValue(value, step) {
  const n = Number(value);
  if (!Number.isFinite(n)) return "—";
  if (step >= 1) return String(Math.round(n));
  if (step >= 0.5) return n.toFixed(1);
  return n.toFixed(2);
}

function setSliderValue(key, value) {
  const s = sliderRows[key];
  if (!s || value === undefined || value === null) return;
  s.input.value = String(value);
  s.val.textContent = fmtSliderValue(s.input.value, s.def.step);
}

function refreshSliderLabels() {
  for (const s of Object.values(sliderRows)) {
    s.val.textContent = fmtSliderValue(s.input.value, s.def.step);
  }
}

function collectSettings() {
  return {
    pitch_shift: Number(sliderRows.pitch_shift.input.value),
    index_rate: Number(sliderRows.index_rate.input.value),
    filter_radius: Number(sliderRows.filter_radius.input.value),
    rms_mix_rate: Number(sliderRows.rms_mix_rate.input.value),
    protect: Number(sliderRows.protect.input.value),
    formant_shift: Number(sliderRows.formant_shift.input.value),
    f0_method: f0Select.value || "rmvpe",
    output_sr: srSelect.value || "",
    denoise: denoiseCheck.checked,
    normalize: normalizeCheck.checked,
    auto_pitch: autoPitchCheck.checked,
  };
}

function saveSettingsNow() {
  saveLocal(CV_PREFS_KEY, collectSettings());
}

function restoreSettings(saved) {
  setSliderValue("pitch_shift", saved.pitch_shift);
  setSliderValue("index_rate", saved.index_rate);
  setSliderValue("filter_radius", saved.filter_radius);
  setSliderValue("rms_mix_rate", saved.rms_mix_rate);
  setSliderValue("protect", saved.protect);
  if (saved.formant_shift !== undefined) setSliderValue("formant_shift", saved.formant_shift);
  if (saved.f0_method && F0_HAS(saved.f0_method)) f0Select.value = saved.f0_method;
  if (saved.output_sr !== undefined) srSelect.value = String(saved.output_sr || "");
  if (saved.denoise !== undefined) denoiseCheck.checked = Boolean(saved.denoise);
  if (saved.normalize !== undefined) normalizeCheck.checked = Boolean(saved.normalize);
  if (saved.auto_pitch !== undefined) autoPitchCheck.checked = Boolean(saved.auto_pitch);
}

function F0_HAS(value) {
  for (const opt of f0Select.options) if (opt.value === value) return true;
  return false;
}

function applyServerDefaults(settingsData) {
  if (!settingsData) return;
  const d = settingsData.defaults || {};
  setSliderValue("pitch_shift", d.pitch_shift);
  setSliderValue("index_rate", d.index_rate);
  setSliderValue("filter_radius", d.filter_radius);
  setSliderValue("rms_mix_rate", d.rms_mix_rate);
  setSliderValue("protect", d.protect);
  setSliderValue("formant_shift", d.formant_shift ?? 0);
  if (d.f0_method && F0_HAS(d.f0_method)) f0Select.value = d.f0_method;
  if (d.denoise !== undefined) denoiseCheck.checked = Boolean(d.denoise);
  if (d.normalize !== undefined) normalizeCheck.checked = d.normalize !== false;
  /* إعدادات المستخدم الأخيرة تتقدّم على افتراضيات الخادم */
  const saved = loadLocal(CV_PREFS_KEY, null);
  if (saved && typeof saved === "object") restoreSettings(saved);
}

/* ------------------------------ إعدادات «التحسين الذكي» ------------------------------ */

function renderOptimizerApplied(applied) {
  clear(optBox);
  if (!applied || !applied.settings) return;
  const s = applied.settings;

  const applyBtn = el("button", { class: "btn primary sm", type: "button" }, [
    icon("check", 14), S("تطبيق الإعدادات المحسّنة", "Apply optimized settings"),
  ]);
  applyBtn.addEventListener("click", () => {
    setSliderValue("pitch_shift", s.pitch_shift);
    setSliderValue("index_rate", s.index_rate);
    setSliderValue("filter_radius", s.filter_radius);
    setSliderValue("rms_mix_rate", s.rms_mix_rate);
    setSliderValue("protect", s.protect);
    if (s.formant_shift !== undefined) setSliderValue("formant_shift", s.formant_shift);
    if (s.f0_method && F0_HAS(s.f0_method)) f0Select.value = s.f0_method;
    refreshSliderLabels();
    toast(S("تم تعبئة المنزلقات بالإعدادات المحسّنة لهذا النموذج.", "Sliders filled with the optimized settings for this model."), "ok");
  });

  let restoreBtn = null;
  if (applied.previous) {
    const p = applied.previous;
    restoreBtn = el("button", { class: "btn ghost sm", type: "button" }, [
      icon("refresh", 14), S("استعادة الإعدادات السابقة", "Restore previous settings"),
    ]);
    restoreBtn.addEventListener("click", () => {
      setSliderValue("pitch_shift", p.pitch_shift);
      setSliderValue("index_rate", p.index_rate);
      setSliderValue("filter_radius", p.filter_radius);
      setSliderValue("rms_mix_rate", p.rms_mix_rate);
      setSliderValue("protect", p.protect);
      if (p.formant_shift !== undefined) setSliderValue("formant_shift", p.formant_shift);
      if (p.f0_method && F0_HAS(p.f0_method)) f0Select.value = p.f0_method;
      refreshSliderLabels();
      toast(S("استُعيدت الإعدادات السابقة.", "Previous settings restored."), "info");
    });
  }

  optBox.append(el("div", { class: "notice info" }, [
    icon("brain", 17),
    el("div", { class: "stack tight", style: "min-width:0" }, [
      el("div", {}, [
        S("يتوفر لهذا النموذج إعدادات محسّنة من «التحسين الذكي» ", "Optimized settings from the AI Optimizer are available for this model "),
        el("span", { class: "latin" }, [`(composite ${fmtNum(applied.scores?.composite ?? 0, 3)})`]),
        ".",
      ]),
      el("div", { class: "row tight" }, [applyBtn, restoreBtn]),
    ]),
  ]));
}

/* ------------------------------ زر التحويل ------------------------------ */

function updateConvertButton() {
  convertBtn.disabled = !(state.file && state.engineReady);
}

convertBtn.addEventListener("click", runConvert);

async function runConvert() {
  if (!state.file) {
    toast(S("اختر ملفًا صوتيًا أولًا.", "Choose an audio file first."), "warn");
    return;
  }

  /* تحقق حيّ من المحرك قبل الإرسال */
  let engine = null;
  try {
    engine = (await get("/convert/settings")).engine;
  } catch (err) {
    toast(err.message, "error");
    return;
  }
  if (!engine || engine.status !== "ready" || !engine.loaded_model) {
    renderEngine(engine);
    toast(S("لا يوجد نموذج محمّل في المحرك — حمّل نموذجًا من صفحة النماذج أولًا.", "No model loaded in the engine — load one from the Models page first."), "error");
    return;
  }

  const cfg = collectSettings();
  const form = new FormData();
  form.append("file", state.file, state.file.name);
  form.append("pitch_shift", String(cfg.pitch_shift));
  form.append("f0_method", cfg.f0_method);
  form.append("index_rate", String(cfg.index_rate));
  form.append("filter_radius", String(cfg.filter_radius));
  form.append("rms_mix_rate", String(cfg.rms_mix_rate));
  form.append("protect", String(cfg.protect));
  form.append("formant_shift", String(cfg.formant_shift));
  /* يُحذف الحقل تمامًا عند «معدل النموذج الأصلي» ليعمل الافتراض من الخادم */
  if (cfg.output_sr) form.append("output_sample_rate", cfg.output_sr);
  form.append("denoise", cfg.denoise ? "true" : "false");
  form.append("normalize", cfg.normalize ? "true" : "false");
  form.append("auto_pitch", cfg.auto_pitch ? "true" : "false");
  saveSettingsNow();

  progressBox.classList.remove("hidden");
  upBar.style.width = "0%";
  upLabel.textContent = S("جارٍ الرفع…", "Uploading…");
  setBusy(convertBtn, true, S("جارٍ التحويل…", "Converting…"));

  try {
    const result = await postFormWithProgress("/convert", form, (frac) => {
      const pct = Math.round(frac * 100);
      upBar.style.width = `${pct}%`;
      upLabel.textContent = frac >= 1
        ? S("المعالجة على الخادم…", "Processing on the server…")
        : S(`رفع الملف ${pct}%`, `Uploading file ${pct}%`);
    });
    upBar.style.width = "100%";
    upLabel.textContent = S("جارٍ جلب الناتج…", "Fetching the result…");
    state.result = result;
    await renderResult(result);
    toast(S("تم التحويل بنجاح.", "Conversion completed successfully."), "ok");
    resultCard.box.scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (err) {
    toast(err.message, "error", 10000);
    if (err.detail && err.detail !== err.message) toast(err.detail, "error", 10000);
  } finally {
    setBusy(convertBtn, false);
    updateConvertButton();
    progressBox.classList.add("hidden");
    upBar.style.width = "0%";
  }
}

/* ------------------------------ النتيجة ------------------------------ */

const SETTINGS_LABELS = {
  pitch_shift: S("النغمة", "Pitch"),
  f0_method: S("طريقة f0", "f0 method"),
  index_rate: S("نسبة الفهرس", "Index rate"),
  filter_radius: S("نصف قطر المرشح", "Filter radius"),
  rms_mix_rate: S("مزج RMS", "RMS mix"),
  protect: S("حماية", "Protect"),
  denoise: S("إزالة الضجيج", "Denoise"),
  normalize: S("توحيد المستوى", "Normalize"),
  formant_shift: S("الفورمانت", "Formant"),
  auto_pitch: S("نغمة تلقائية", "Auto pitch"),
};

function audioRow(labelText, src, subText) {
  return el("div", { class: "audio-row" }, [
    el("div", { class: "audio-label" }, [
      el("span", { class: "row tight", style: "gap:6px" }, [icon("speaker", 14), labelText]),
      subText ? el("span", { class: "latin xs muted" }, [subText]) : null,
    ]),
    el("audio", { controls: true, preload: "metadata", src }),
  ]);
}

function statTile(label, value) {
  return el("div", { class: "tile" }, [
    el("span", { class: "t-label" }, [label]),
    el("span", { class: "t-value", style: "font-size:16px" }, [value]),
  ]);
}

async function renderResult(result) {
  resultCard.box.classList.remove("hidden");
  clear(resultCard.body);
  resultCard.body.append(el("div", { class: "loading-line" }, [
    el("span", { class: "spin" }),
    S("جارٍ جلب الصوت المحوّل…", "Fetching the converted audio…"),
  ]));

  if (state.resultUrl) URL.revokeObjectURL(state.resultUrl);
  let blob;
  try {
    blob = await getBlob(`/convert/results/${encodeURIComponent(result.output_path)}/download`);
  } catch (err) {
    clear(resultCard.body);
    resultCard.body.append(el("div", { class: "notice danger" }, [
      icon("alert", 16),
      el("span", {}, [S(`تعذّر جلب الناتج: ${err.message}`, `Could not fetch the result: ${err.message}`)]),
    ]));
    return;
  }
  state.resultUrl = URL.createObjectURL(blob);

  const outName = `${result.output_path || "converted"}.wav`;
  clear(resultCard.body);
  resultCard.body.append(
    el("div", { class: "grid cols-2" }, [
      audioRow(S("الأصلي", "Original"), state.fileUrl, state.file?.name || ""),
      audioRow(S("المحوّل", "Converted"), state.resultUrl, outName),
    ]),
    el("div", { class: "tiles" }, [
      statTile(S("مدة الملف", "File duration"), fmtDuration(result.duration_s, S)),
      statTile(S("زمن المعالجة", "Processing time"), fmtDuration(result.processing_s, S)),
      statTile(S("معامل الزمن الحقيقي (RTF)", "Realtime factor (RTF)"), fmtNum(result.realtime_factor, 3)),
    ]),
    el("div", { class: "row" }, [
      el("a", { class: "btn primary", href: state.resultUrl, download: outName }, [
        icon("download", 15), S("تنزيل الناتج", "Download result"),
      ]),
    ]),
    el("div", { class: "chip-row" }, Object.entries(SETTINGS_LABELS)
      .filter(([k]) => (result.settings || {})[k] !== undefined)
      .map(([k, label]) => {
        const raw = result.settings[k];
        const value = typeof raw === "boolean"
          ? (raw ? S("نعم", "Yes") : S("لا", "No"))
          : String(raw);
        return el("span", { class: "pchip" }, [`${label}: `, el("span", { class: "latin" }, [value])]);
      })),
    el("div", { class: "card-foot" }, [
      icon("history", 14),
      S("حُفظ هذا التحويل في ", "This conversion was saved to "),
      el("a", { href: "/history" }, [S("سجل التحويلات", "History")]),
      S(" مع كل إعداداته.", " with all its settings."),
    ]),
  );
}

/* ------------------------------ التحميل والتنظيف ------------------------------ */

async function loadSettings() {
  let data = null;
  try {
    data = await get("/convert/settings");
  } catch (err) {
    clear(engineBody);
    engineBody.append(el("div", { class: "notice danger" }, [
      icon("alert", 17),
      el("span", {}, [S(`تعذّر جلب إعدادات التحويل: ${err.message}`, `Could not fetch conversion settings: ${err.message}`)]),
    ]));
    return;
  }
  renderEngine(data.engine);
  applyServerDefaults(data);
  renderOptimizerApplied(data.optimizer_applied);
}

renderDropzoneIdle();
updateConvertButton();
await loadSettings();

window.addEventListener("pagehide", () => {
  offSystem();
  teardownRecorder();
  if (state.fileUrl) URL.revokeObjectURL(state.fileUrl);
  if (state.resultUrl) URL.revokeObjectURL(state.resultUrl);
}, { once: true });
