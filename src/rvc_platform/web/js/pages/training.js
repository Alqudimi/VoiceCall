/* ============================================================
   training.js — صفحة التدريب (MPA)
   ------------------------------------------------------------
   - إعداد تشغيل كامل + تجهيز بيانات بتقدّم مرحلي حي
   - مراقبة حية: الحالة/الدورة/الخسائر + منحنيات SVG لحظية
   - التجارب المحفوظة + نقاط الحفظ + سجل train.log
   - إيقاف / استكمال / تصدير النموذج إلى سجل النماذج
   ============================================================ */

import { S } from "../core/i18n.js";
import { initShell } from "../core/shell.js";
import { get, post, getText, TRAIN_STATES } from "../core/api.js";
import {
  el, clear, icon, fmtNum, fmtMB, fmtPct, fmtTime, clamp, setBusy,
} from "../core/dom.js";
import { toast } from "../core/ui.js";
import { chartShell, lineChart } from "../core/charts.js";

const root = initShell();

/* ------------------------------ ثوابت ------------------------------ */

const NAME_RE = /^[A-Za-z0-9_-]{1,64}$/;
const CHART_KEEP = 300;

const LOSS_KEYS = ["disc", "gen", "mel", "kl", "fm", "lr"];
const LOSS_COLORS = {
  disc: "#f4675a", gen: "#34d39b", mel: "#5aa2e8", kl: "#f5b23c", fm: "#b48ef7", lr: "#8496bd",
};
const LOSS_LABELS = () => ({
  disc: S("مميّز", "Disc"),
  gen: S("مولّد", "Gen"),
  mel: "Mel",
  kl: "KL",
  fm: S("ميزة المطابقة", "Feat-match"),
  lr: S("معدل التعلم", "LR"),
});
const STAGE_LABELS = () => ({
  idle: S("لم يبدأ", "Not started"),
  starting: S("بدء التجهيز", "Starting"),
  preprocess: S("قص وتجهيز الصوت", "Preprocessing"),
  f0: S("استخراج الطبقة (F0)", "Pitch (F0)"),
  features: S("استخراج الميزات", "Feature extraction"),
  index: S("بناء الفهرس", "Index build"),
  done: S("اكتمل التجهيز", "Done"),
  failed: S("فشل", "Failed"),
});

const state = {
  prepareExperiment: "",
  currentExperiment: "",
  lastLossMarker: null,
  history: { disc: [], gen: [], mel: [], kl: [], fm: [], lr: [] },
};

/* ------------------------------ مساعدات ------------------------------ */

function card(ico, title, sub = "", tools = null) {
  const body = el("div", { class: "card-body" });
  const box = el("div", { class: "card" }, [
    el("div", { class: "card-head" }, [
      el("div", { class: "card-title" }, [
        el("span", { class: "card-ico" }, [icon(ico, 17)]),
        el("span", {}, [title]),
        sub ? el("span", { class: "card-sub latin" }, [sub]) : null,
      ]),
      tools ? el("div", { class: "card-tools" }, tools ? [tools] : null) : null,
    ]),
    body,
  ]);
  return { box, body };
}

function field(id, label, control, hint) {
  return el("div", { class: "field" }, [
    el("label", { for: id }, [label]),
    control,
    hint ? el("span", { class: "hint" }, [hint]) : null,
  ]);
}

function trainStateBadge(st) {
  const label = TRAIN_STATES[st] || st || "—";
  const cls = st === "running" || st === "completed" ? "ok"
    : st === "failed" ? "bad"
    : st === "preparing" || st === "stopping" || st === "paused" ? "warn" : "idle";
  return el("span", { class: `badge ${cls} dot` }, [label]);
}

function basePath(p) {
  const s = String(p || "");
  const i = Math.max(s.lastIndexOf("/"), s.lastIndexOf("\\"));
  return i >= 0 ? s.slice(i + 1) : s;
}

/* ------------------------------ رأس الصفحة ------------------------------ */

root.append(
  el("div", { class: "page-head" }, [
    el("div", { class: "page-head-text" }, [
      el("div", { class: "page-title" }, [
        el("span", { class: "title-ico" }, [icon("grad", 22)]),
        S("التدريب", "Training"),
      ]),
      el("div", { class: "page-sub" }, [
        S(
          "جهّز بياناتك، أطلق التدريب وراقب الخسائر لحظيًا — مع نقاط حفظ، وسجل مباشر، وتصدير بنقرة واحدة إلى سجل النماذج.",
          "Prepare your dataset, launch training and watch losses live — with checkpoints, a live log and one-click export to the model registry.",
        ),
      ]),
    ]),
    el("div", { class: "page-actions" }, [
      el("a", { class: "btn ghost sm", href: "/guide" }, [icon("book", 14), S("دليل التدريب", "Training guide")]),
    ]),
  ]),

  el("div", { class: "notice warn" }, [
    icon("alert", 17),
    S(
      "التدريب يحتاج GPU عمليًا — على Colab استخدم سكربت التثبيت الرسمي، وعلى المعالج (CPU) سيكون بطيئًا جدًا.",
      "Training practically requires a GPU — use the official install script on Colab; on CPU it will be extremely slow.",
    ),
  ]),
);

/* ------------------------------ بطاقة الإعداد ------------------------------ */

const expInput = el("input", {
  class: "input ltr", type: "text", id: "tr-exp", placeholder: "my_voice_v1",
  pattern: "[A-Za-z0-9_-]{1,64}",
  title: S("أحرف إنجليزية وأرقام وشرطة فقط", "English letters, digits, dash and underscore only"),
});
const datasetInput = el("input", {
  class: "input ltr", type: "text", id: "tr-dataset", placeholder: "/content/dataset/wavs", dir: "ltr",
});
const srSelect = el("select", { class: "select", id: "tr-sr" }, [
  el("option", { value: "32k" }, ["32 kHz"]),
  el("option", { value: "40k", selected: true }, ["40 kHz"]),
  el("option", { value: "48k" }, ["48 kHz"]),
]);
const speakerInput = el("input", { class: "input", type: "number", id: "tr-speaker", min: "0", max: "109", value: "0" });
const epochsInput = el("input", { class: "input", type: "number", id: "tr-epochs", min: "1", max: "10000", value: "200" });
const batchInput = el("input", { class: "input", type: "number", id: "tr-batch", min: "1", max: "64", value: "6" });
const lrInput = el("input", { class: "input ltr", type: "number", id: "tr-lr", step: "any", value: "0.0001" });
const lrDecayInput = el("input", { class: "input ltr", type: "number", id: "tr-lr-decay", step: "any", value: "0.999875" });
const saveEveryInput = el("input", { class: "input", type: "number", id: "tr-save-every", min: "1", max: "200", value: "10" });
const hfRepoInput = el("input", {
  class: "input ltr", type: "text", id: "tr-hf-repo", placeholder: "username/my-private-voice", dir: "ltr",
});
const valSplitInput = el("input", { class: "input", type: "number", id: "tr-val-split", min: "0", max: "50", step: "1", value: "5" });
const f0MethodSelect = el("select", { class: "select", id: "tr-f0-method" }, [
  el("option", { value: "rmvpe", selected: true }, ["rmvpe"]),
  el("option", { value: "fcpe" }, ["fcpe"]),
  el("option", { value: "pm" }, ["pm"]),
]);

const f0Chk = el("input", { type: "checkbox", id: "tr-f0", checked: true });
const saveBestChk = el("input", { type: "checkbox", id: "tr-save-best", checked: true });
const cleanStartChk = el("input", { type: "checkbox", id: "tr-clean-start" });

const btnPrepare = el("button", { class: "btn", type: "button", id: "tr-prepare" }, [icon("cpu", 15), S("تجهيز البيانات", "Prepare data")]);
const btnStart = el("button", { class: "btn primary", type: "button", id: "tr-start" }, [icon("play", 15), S("بدء التدريب", "Start training")]);

const configCard = card("settings", S("إعداد التدريب", "Training config"), "Config");
configCard.body.append(
  el("div", { class: "form-grid" }, [
    field("tr-exp", S("اسم التجربة", "Experiment name"), expInput,
      S("أحرف إنجليزية/أرقام/_/- فقط (حتى 64 حرفًا).", "English letters, digits, _ and - only (up to 64 chars).")),
    field("tr-dataset", S("مسار مجلد البيانات على الخادم", "Dataset folder path on server"), datasetInput,
      S("مسار مطلق لمجلد التسجيلات الصوتية على جهاز الخادم.", "Absolute path of the recordings folder on the server.")),
    field("tr-sr", S("معدل العينة", "Sample rate"), srSelect),
    field("tr-speaker", S("رقم المتحدث (speaker_id)", "Speaker id (speaker_id)"), speakerInput),
    field("tr-epochs", S("عدد الدورات (epochs)", "Epochs"), epochsInput),
    field("tr-batch", S("حجم الدفعة (batch size)", "Batch size"), batchInput),
    field("tr-lr", S("معدل التعلم (learning rate)", "Learning rate"), lrInput),
    field("tr-lr-decay", S("تضاؤل معدل التعلم (lr_decay)", "LR decay (lr_decay)"), lrDecayInput),
    field("tr-save-every", S("حفظ كل (epochs)", "Save every (epochs)"), saveEveryInput),
    field("tr-hf-repo", S("مستودع Hugging Face خاص (اختياري)", "Private Hugging Face repo (optional)"), hfRepoInput,
      S("الصيغة owner/repository — عرّف HF_TOKEN على خادم التدريب، ولا تضع الرمز هنا.", "Format owner/repository — set HF_TOKEN on the training server; never put the token here.")),
    field("tr-val-split", S("نسبة بيانات التحقق (%)", "Validation split (%)"), valSplitInput,
      S("تُحجز لقياس جودة كل Epoch واختيار أفضل نموذج (موصى به 5).", "Reserved for per-epoch quality and best-model selection (5 recommended).")),
    field("tr-f0-method", S("طريقة استخراج الطبقة (f0)", "Pitch method (f0)"), f0MethodSelect),
  ]),
  el("div", { class: "row" }, [
    el("label", { class: "check", for: "tr-f0" }, [f0Chk, el("span", {}, [S("تدريب بالطبقة (f0)", "Pitch training (f0)")])]),
    el("label", { class: "check", for: "tr-save-best" }, [saveBestChk, el("span", {}, [S("تتبّع أفضل نموذج ورفعه إلى best/", "Track best model & upload to best/")])]),
    el("label", { class: "check", for: "tr-clean-start" }, [cleanStartChk, el("span", {}, [S("إعادة التدريب من البداية", "Clean start (from scratch)")])]),
  ]),
  el("div", { class: "row" }, [btnPrepare, btnStart]),
  el("div", { class: "hint" }, [
    S(
      "«تجهيز البيانات» يعالج مجلد التسجيلات (قص + F0 + ميزات + فهرس)، و«بدء التدريب» يطلق عملية مستقلة على الخادم يمكن إيقافها واستكمالها لاحقًا.",
      "“Prepare data” processes the recordings folder (trim + F0 + features + index); “Start training” launches an independent server process that can be stopped and resumed later.",
    ),
  ]),
);

/* ------------------------------ بطاقة التجهيز ------------------------------ */

const prepCard = card("cpu", S("تجهيز البيانات", "Dataset preparation"), "Prepare");
const prepBody = prepCard.body;

/* ------------------------------ بطاقة المراقبة الحية ------------------------------ */

const monBadge = el("span", { class: "badge idle dot" }, ["—"]);
const monCard = card("chart", S("مراقبة التدريب الحية", "Live training monitor"), "Live", monBadge);

const monEpochLabel = el("span", {}, [S("الدورة", "Epoch") + ": —"]);
const monPctLabel = el("span", { class: "latin" }, ["—"]);
const monBar = el("span", { class: "bar", style: "width:0%" });
const metaRow = el("div", { class: "row tight" });

const lossesBody = el("tbody");
const chartSh = chartShell(230);

const btnStop = el("button", { class: "btn danger", type: "button", id: "tr-stop" }, [icon("stop", 15), S("إيقاف", "Stop")]);
const btnResume = el("button", { class: "btn ghost", type: "button", id: "tr-resume" }, [icon("play", 15), S("استكمال", "Resume")]);
const btnExport = el("button", { class: "btn success", type: "button", id: "tr-export" }, [icon("download", 15), S("تصدير النموذج", "Export model")]);
const monMsg = el("div", { class: "small muted" });

monCard.body.append(
  el("div", { class: "bar-label" }, [monEpochLabel, monPctLabel]),
  el("div", { class: "progress" }, [monBar]),
  metaRow,
  el("div", { class: "table-wrap" }, [
    el("table", { class: "tbl" }, [
      el("thead", {}, [el("tr", {}, [
        el("th", {}, [S("الخسارة (Loss)", "Loss")]),
        el("th", {}, [S("القيمة الحالية", "Current value")]),
      ])]),
      lossesBody,
    ]),
  ]),
  chartSh.wrap,
  el("div", { class: "row" }, [btnStop, btnResume, btnExport]),
  monMsg,
  el("div", { class: "hint" }, [
    S(
      "التصدير ينسخ آخر نقطة حفظ إلى سجل النماذج لتجهيزها للتحويل. الاستكمال يُكمل آخر تجربة (أو التجربة المحددة في القائمة).",
      "Export copies the latest checkpoint into the model registry for conversion. Resume continues the latest (or selected) run.",
    ),
  ]),
);

/* ------------------------------ بطاقة التجارب ------------------------------ */

const runsCard = card("list", S("التجارب المحفوظة", "Saved runs"), "Runs");
const runsBody = runsCard.body;

/* ------------------------------ نقاط الحفظ + السجلات ------------------------------ */

const btnCkptRefresh = el("button", { class: "btn ghost sm", type: "button", id: "tr-ckpt-refresh" }, [icon("refresh", 14), S("تحديث", "Refresh")]);
const ckptCard = card("box", S("نقاط الحفظ", "Checkpoints"), "Checkpoints", btnCkptRefresh);
const ckptBody = ckptCard.body;

const btnLogsRefresh = el("button", { class: "btn ghost sm", type: "button", id: "tr-logs-refresh" }, [icon("refresh", 14), S("تحديث", "Refresh")]);
const logsCard = card("code", S("سجل التدريب", "Training log"), "train.log", btnLogsRefresh);
const logsViewer = el("pre", { class: "log-viewer" }, ["—"]);
logsCard.body.append(
  el("div", { class: "hint" }, [S("آخر 200 سطر — نص خام من الخادم، يُحدَّث تلقائيًا كل 10 ثوانٍ.", "Last 200 lines — raw server text, auto-refreshed every 10 s.")]),
  logsViewer,
);

/* ------------------------------ تركيب الشبكة ------------------------------ */

root.append(
  el("div", { class: "train-grid" }, [configCard.box, prepCard.box]),
  monCard.box,
  runsCard.box,
  el("div", { class: "grid side" }, [ckptCard.box, logsCard.box]),
);

/* ------------------------------ النموذج ------------------------------ */

function formPayload() {
  return {
    experiment_name: expInput.value.trim(),
    dataset_path: datasetInput.value.trim(),
    sample_rate: srSelect.value,
    epochs: Number(epochsInput.value || 200),
    batch_size: Number(batchInput.value || 6),
    learning_rate: Number(lrInput.value || 1e-4),
    lr_decay: Number(lrDecayInput.value || 0.999875),
    save_every_epoch: Number(saveEveryInput.value || 10),
    f0: f0Chk.checked,
    f0_method: f0MethodSelect.value,
    speaker_id: Number(speakerInput.value || 0),
    version: "v2",
  };
}

function validateForm() {
  const payload = formPayload();
  if (!payload.experiment_name) {
    toast(S("أدخل اسم التجربة (أحرف إنجليزية وأرقام و _ و - فقط).", "Enter the experiment name (letters, digits, _ and - only)."), "warn");
    return null;
  }
  if (!NAME_RE.test(payload.experiment_name)) {
    toast(S("اسم التجربة غير صالح — استخدم أحرفًا إنجليزية وأرقامًا وشرطات فقط.", "Invalid experiment name — use English letters, digits and dashes only."), "warn");
    return null;
  }
  if (!payload.dataset_path) {
    toast(S("أدخل مسار مجلد البيانات على الخادم.", "Enter the dataset folder path on the server."), "warn");
    return null;
  }
  return payload;
}

/* ------------------------------ تجهيز البيانات ------------------------------ */

let prepareTimer = null;

function renderPrepare(status) {
  clear(prepBody);
  const stage = status?.stage || "idle";
  const labels = STAGE_LABELS();
  const stageLabel = labels[stage] || stage;
  const frac = Number(status?.fraction || 0);
  const cls = stage === "done" ? "ok" : stage === "failed" ? "bad" : stage === "idle" ? "idle" : "warn";

  prepBody.append(el("div", { class: "row" }, [
    el("span", { class: `badge ${cls} dot` }, [stageLabel]),
    status?.file ? el("span", { class: "latin small dim" }, [status.file]) : null,
  ]));

  if (stage === "idle") {
    prepBody.append(el("div", { class: "hint" }, [
      S("لم يبدأ التجهيز بعد — املأ اسم التجربة والمسار ثم اضغط «تجهيز البيانات».",
        "Preparation has not started — fill in the experiment name and dataset path, then press “Prepare data”."),
    ]));
    return;
  }

  if (stage === "failed") {
    prepBody.append(el("div", { class: "notice danger" }, [
      icon("alert", 16),
      status?.error || S("فشل التجهيز لسبب غير معروف.", "Preparation failed for an unknown reason."),
    ]));
    return;
  }

  prepBody.append(
    el("div", { class: `progress thin${stage === "done" ? "" : " warn"}` }, [
      el("span", { class: "bar", style: `width:${(clamp(frac, 0, 1) * 100).toFixed(1)}%` }),
    ]),
    el("div", { class: "bar-label" }, [
      el("span", {}, [`${stageLabel}${status?.file ? ` — ${status.file}` : ""}`]),
      el("span", { class: "latin" }, [fmtPct(frac)]),
    ]),
  );

  if (stage === "done" && status?.report) {
    const r = status.report;
    const parts = [];
    if (r.n_files != null) parts.push(S(`${fmtNum(r.n_files, 0)} ملف`, `${fmtNum(r.n_files, 0)} files`));
    if (r.total_min != null) parts.push(S(`${fmtNum(r.total_min, 1)} دقيقة صوت`, `${fmtNum(r.total_min, 1)} min audio`));
    if (r.silence_ratio != null) parts.push(S(`نسبة صمت ${fmtPct(r.silence_ratio)}`, `${fmtPct(r.silence_ratio)} silence`));
    prepBody.append(el("div", { class: "notice ok" }, [
      icon("check", 16),
      `${S("اكتمل تجهيز البيانات", "Dataset preparation complete")}${parts.length ? ` — ${parts.join(" · ")}` : ""}`,
    ]));
  }
  if (status?.updated_at) {
    prepBody.append(el("div", { class: "small muted" }, [`${S("آخر تحديث", "Last update")}: ${fmtTime(status.updated_at)}`]));
  }
}

function startPreparePolling() {
  clearInterval(prepareTimer);
  const tick = async () => {
    if (!state.prepareExperiment) { clearInterval(prepareTimer); prepareTimer = null; return; }
    try {
      const status = await get(`/training/prepare/status?experiment=${encodeURIComponent(state.prepareExperiment)}`);
      renderPrepare(status);
      if (status.stage === "done" || status.stage === "failed") {
        clearInterval(prepareTimer);
        prepareTimer = null;
        if (status.stage === "done") toast(S("اكتمل تجهيز البيانات.", "Dataset preparation complete."), "ok");
        else toast(S("فشل تجهيز البيانات — راجع رسالة الخطأ.", "Dataset preparation failed — see the error."), "error");
      }
    } catch (err) {
      toast(err.message, "error");
      clearInterval(prepareTimer);
      prepareTimer = null;
    }
  };
  tick();
  prepareTimer = setInterval(tick, 2000);
}

async function runPrepare() {
  const payload = validateForm();
  if (!payload) return;
  setBusy(btnPrepare, true, S("جارٍ البدء…", "Starting…"));
  try {
    await post("/training/prepare", {
      experiment_name: payload.experiment_name,
      dataset_path: payload.dataset_path,
      sample_rate: payload.sample_rate,
      version: payload.version,
      f0: payload.f0,
      f0_method: payload.f0_method,
      speaker_id: payload.speaker_id,
    });
    state.prepareExperiment = payload.experiment_name;
    state.currentExperiment = payload.experiment_name;
    toast(S("بدأ تجهيز البيانات في الخلفية.", "Dataset preparation started in the background."), "ok");
    startPreparePolling();
  } catch (err) {
    toast(err.message, "error", 10000);
    renderPrepare({ stage: "failed", error: err.message });
  } finally {
    setBusy(btnPrepare, false);
  }
}

/* ------------------------------ بدء / إيقاف / استكمال / تصدير ------------------------------ */

async function runStart() {
  const payload = validateForm();
  if (!payload) return;
  setBusy(btnStart, true, S("جارٍ البدء…", "Starting…"));
  try {
    const res = await post("/training/start", {
      experiment_name: payload.experiment_name,
      dataset_path: payload.dataset_path,
      sample_rate: payload.sample_rate,
      epochs: payload.epochs,
      batch_size: payload.batch_size,
      learning_rate: payload.learning_rate,
      lr_decay: payload.lr_decay,
      save_every_epoch: payload.save_every_epoch,
      save_every_weights: true,
      save_latest: true,
      cache_in_gpu: false,
      preload_base_models: true,
      gpu: null,
      f0: payload.f0,
      f0_method: payload.f0_method,
      version: payload.version,
      speaker_id: payload.speaker_id,
      resume: true,
      clean_start: cleanStartChk.checked,
      save_best: saveBestChk.checked,
      val_split: clamp(Number(valSplitInput.value || 0) / 100, 0, 0.5),
      hf_repo_id: hfRepoInput.value.trim() || null,
    });
    state.currentExperiment = res?.run || payload.experiment_name;
    toast(
      S(`انطلق التدريب (PID ${res?.pid ?? "؟"}) — تجربة ${state.currentExperiment}.`,
        `Training launched (PID ${res?.pid ?? "?"}) — experiment ${state.currentExperiment}.`),
      "ok",
    );
    await loadRuns();
    refreshCheckpoints();
    refreshLogs();
  } catch (err) {
    toast(err.message, "error", 10000);
  } finally {
    setBusy(btnStart, false);
  }
}

async function runStop() {
  setBusy(btnStop, true, S("جارٍ الإيقاف…", "Stopping…"));
  try {
    const res = await post("/training/stop");
    if (res?.running === false && res?.was_pid) toast(S("أُوقف التدريب.", "Training stopped."), "ok");
    else toast(S("لا توجد عملية تدريب نشطة.", "No active training process."), "info");
    await loadRuns();
    pollStatus();
  } catch (err) {
    toast(err.message, "error");
  } finally {
    setBusy(btnStop, false);
  }
}

async function runResume() {
  setBusy(btnResume, true, S("جارٍ الاستكمال…", "Resuming…"));
  try {
    const experiment = state.currentExperiment || "";
    const path = `/training/resume${experiment ? `?experiment=${encodeURIComponent(experiment)}` : ""}`;
    const res = await post(path);
    toast(
      S(`استُكمل التدريب (PID ${res?.pid ?? "؟"}) — ${res?.run || experiment || S("أحدث تجربة", "latest run")}.`,
        `Training resumed (PID ${res?.pid ?? "?"}) — ${res?.run || experiment || "latest run"}.`),
      "ok",
    );
    await loadRuns();
    pollStatus();
  } catch (err) {
    toast(err.message, "error");
  } finally {
    setBusy(btnResume, false);
  }
}

async function runExport() {
  if (!state.currentExperiment) {
    toast(S("حدد تجربة من قائمة التجارب أولًا (أو شغّل تدريبًا).", "Select a run from the list first (or start a training run)."), "warn");
    return;
  }
  setBusy(btnExport, true, S("جارٍ التصدير…", "Exporting…"));
  try {
    const res = await post("/training/export", { experiment: state.currentExperiment, epoch: null });
    toast(
      S(`تم التصدير: ${res?.model_path || "—"}${res?.index_path ? " + فهرس" : ""}`,
        `Exported: ${res?.model_path || "—"}${res?.index_path ? " + index" : ""}`),
      "ok",
    );
    if (res?.registered) {
      toast(
        S(`سُجِّل النموذج «${res.registered.name}» في صفحة النماذج.`, `Model “${res.registered.name}” registered on the Models page.`),
        "ok", 8000,
      );
    }
  } catch (err) {
    toast(err.message, "error", 10000);
  } finally {
    setBusy(btnExport, false);
  }
}

/* ------------------------------ المراقبة الحية ------------------------------ */

let lossChart = null;

function drawChart() {
  const n = Math.max(0, ...LOSS_KEYS.map((k) => state.history[k].length));
  if (!n) {
    if (lossChart) { try { lossChart.destroy(); } catch { /* noop */ } lossChart = null; }
    chartSh.setEmpty(S("لم تُسجَّل قيم خسارة بعد — ابدأ التدريب لرؤية المنحنيات", "No loss values recorded yet — start training to see the curves"));
    return;
  }
  const labels = LOSS_LABELS();
  const xLabels = Array.from({ length: n }, (_, i) => String(i + 1));
  const datasets = LOSS_KEYS
    .filter((k) => state.history[k].length)
    .map((k) => ({
      label: `${labels[k]} (${k})`,
      data: state.history[k].slice(),
      color: LOSS_COLORS[k],
      fill: k !== "lr",
      dashed: k === "lr",
    }));
  if (!lossChart) lossChart = lineChart(chartSh.setHost(), xLabels, datasets, {});
  else lossChart.update(xLabels, datasets);
}

function renderLosses(losses) {
  clear(lossesBody);
  const labels = LOSS_LABELS();
  let any = false;
  for (const k of LOSS_KEYS) {
    if (losses[k] === undefined || losses[k] === null) continue;
    any = true;
    lossesBody.append(el("tr", {}, [
      el("td", {}, [`${labels[k]} — `, el("span", { class: "latin small dim" }, [k])]),
      el("td", { class: "num" }, [fmtNum(losses[k], 6)]),
    ]));
  }
  if (!any) {
    lossesBody.append(el("tr", {}, [
      el("td", { colspan: "2", class: "muted" }, [S("لا توجد قيم خسارة بعد.", "No loss values yet.")]),
    ]));
  }

  /* إلحاق نقطة جديدة عند تقدّم المتدرّب (احتفظ بآخر 300 نقطة لكل مفتاح) */
  const marker = LOSS_KEYS.map((k) => losses[k] ?? "").join("|");
  if (any && marker !== state.lastLossMarker) {
    state.lastLossMarker = marker;
    for (const k of LOSS_KEYS) {
      const v = Number(losses[k]);
      if (losses[k] !== undefined && losses[k] !== null && Number.isFinite(v)) {
        state.history[k].push(v);
        if (state.history[k].length > CHART_KEEP) state.history[k].shift();
      }
    }
    drawChart();
  }
}

function renderMonitor(training) {
  const t = training || {};
  const st = t.state || "idle";

  const badge = trainStateBadge(st);
  monBadge.className = badge.className;
  monBadge.textContent = badge.textContent;

  const total = t.total_epochs || 0;
  const epoch = t.epoch || 0;
  const frac = total > 0 ? clamp(epoch / total, 0, 1) : 0;
  monBar.style.width = `${(frac * 100).toFixed(1)}%`;
  monEpochLabel.textContent = S(`الدورة ${fmtNum(epoch, 0)} / ${fmtNum(total, 0)}`, `Epoch ${fmtNum(epoch, 0)} / ${fmtNum(total, 0)}`);
  monPctLabel.textContent = fmtPct(frac);

  clear(metaRow);
  const best = t.best;
  const metaItems = [
    el("span", { class: "badge idle" }, [S(`الخطوة العامة: ${fmtNum(t.global_step || 0, 0)}`, `global step: ${fmtNum(t.global_step || 0, 0)}`)]),
    t.steps_per_epoch ? el("span", { class: "badge idle" }, [S(`خطوات/دورة: ${fmtNum(t.steps_per_epoch, 0)}`, `steps/epoch: ${fmtNum(t.steps_per_epoch, 0)}`)]) : null,
    t.updated_at ? el("span", { class: "badge idle latin", title: S("آخر تحديث", "Last update") }, [fmtTime(t.updated_at)]) : null,
    best && best.epoch ? el("span", { class: "badge ok" }, [
      S(`أفضل نموذج: E${fmtNum(best.epoch, 0)}`, `Best model: E${fmtNum(best.epoch, 0)}`),
      el("span", { class: "latin" }, [` · ${best.metric || "metric"} ${typeof best.score === "number" ? best.score.toFixed(4) : ""}`]),
    ]) : null,
    t.message && t.message.includes(" ") ? el("span", { class: "badge info" }, [t.message]) : null,
  ];
  for (const node of metaItems) if (node) metaRow.append(node);

  renderLosses(t.latest_losses || {});

  clear(monMsg);
  if (st === "running" || st === "preparing") {
    monMsg.append(S("تحديث تلقائي كل 3 ثوانٍ…", "Auto-refreshes every 3 s…"));
  } else if (t.message && !t.message.includes(" ")) {
    monMsg.append(S(`سياق التجربة الحالية: ${t.message}`, `Current experiment context: ${t.message}`));
  } else if (t.message) {
    monMsg.append(t.message);
  } else {
    monMsg.append(S("لا توجد عملية تدريب حالية.", "No training run in progress."));
  }
}

async function pollStatus() {
  try {
    const status = await get("/training/status");
    renderMonitor(status);
    const msg = status?.message || "";
    /* الخادم يضع اسم مجلد التجربة داخل message */
    if (msg && msg !== state.currentExperiment && !msg.includes(" ")) {
      state.currentExperiment = msg;
      refreshCheckpoints();
      refreshLogs();
    }
  } catch (err) {
    clear(monMsg);
    monMsg.append(el("div", { class: "notice danger", style: "width:100%" }, [icon("alert", 16), err.message]));
  }
}

/* ------------------------------ التجارب ------------------------------ */

let runsSeq = 0;

async function loadRuns() {
  const seq = ++runsSeq;
  try {
    const runs = await get("/training/runs");
    if (seq !== runsSeq) return; /* حلّت محلها دعوة أحدث */
    clear(runsBody);
    if (!Array.isArray(runs) || !runs.length) {
      runsBody.append(el("div", { class: "empty-state" }, [
        icon("history", 28),
        el("div", { class: "es-title" }, [S("لا توجد تجارب محفوظة بعد", "No saved runs yet")]),
        el("div", { class: "es-hint" }, [S("أطلق تدريبًا من بطاقة الإعداد وستظهر تجاربه هنا مع نقاط الحفظ والسجلات.", "Launch a training run from the config card and it will appear here with checkpoints and logs.")]),
      ]));
      return;
    }
    const tbody = el("tbody");
    for (const run of runs) {
      const isCurrent = run.experiment === state.currentExperiment;
      const selectBtn = el("button", {
        class: `btn sm ${isCurrent ? "success" : "ghost"}`, type: "button",
      }, [isCurrent ? S("محددة حاليًا", "Selected") : S("تحديد", "Select")]);
      selectBtn.addEventListener("click", () => selectRun(run.experiment));
      tbody.append(el("tr", {}, [
        el("td", { class: "latin" }, [run.experiment]),
        el("td", { class: "num" }, [String(run.epoch ?? 0)]),
        el("td", { class: "num" }, [String(run.global_step ?? 0)]),
        el("td", { class: "latin small" }, [fmtTime(run.updated_at)]),
        el("td", { class: "latin small" }, [
          run.best && run.best.epoch
            ? `E${run.best.epoch} · ${run.best.metric || ""} ${typeof run.best.score === "number" ? run.best.score.toFixed(4) : ""}`
            : "—",
        ]),
        el("td", {}, [
          run.hf_url
            ? el("a", { href: run.hf_url, target: "_blank", rel: "noopener noreferrer", class: "latin" }, [S("مستودع النموذج", "Model repo")])
            : el("span", { class: "muted" }, ["—"]),
        ]),
        el("td", {}, [
          run.has_checkpoints
            ? el("span", { class: "badge ok" }, [S("نعم", "Yes")])
            : el("span", { class: "badge idle" }, [S("لا", "No")]),
        ]),
        el("td", {}, [selectBtn]),
      ]));
    }
    runsBody.append(el("div", { class: "table-wrap" }, [
      el("table", { class: "tbl" }, [
        el("thead", {}, [el("tr", {}, [
          el("th", {}, [S("التجربة", "Experiment")]),
          el("th", {}, [S("الدورة", "Epoch")]),
          el("th", {}, [S("الخطوة", "Step")]),
          el("th", {}, [S("آخر تحديث", "Last update")]),
          el("th", {}, [S("أفضل نموذج", "Best model")]),
          el("th", {}, ["Hugging Face"]),
          el("th", {}, [S("نقاط حفظ", "Checkpoints")]),
          el("th", {}, [""]),
        ])]),
        tbody,
      ]),
    ]));
    if (!state.currentExperiment) {
      state.currentExperiment = runs[0]?.experiment || "";
      refreshCheckpoints();
      refreshLogs();
    }
  } catch (err) {
    if (seq !== runsSeq) return;
    clear(runsBody);
    runsBody.append(el("div", { class: "notice danger" }, [icon("alert", 16), err.message]));
  }
}

function selectRun(experiment) {
  state.currentExperiment = experiment;
  loadRuns();
  refreshCheckpoints();
  refreshLogs();
  toast(S(`تم تحديد سياق التجربة: ${experiment}`, `Run context selected: ${experiment}`), "info");
}

/* ------------------------------ نقاط الحفظ ------------------------------ */

let ckptSeq = 0;

async function refreshCheckpoints() {
  const seq = ++ckptSeq;
  clear(ckptBody);
  if (!state.currentExperiment) {
    ckptBody.append(el("div", { class: "hint" }, [S("حدد تجربة لعرض نقاط الحفظ.", "Select a run to view its checkpoints.")]));
    return;
  }
  try {
    const list = await get(`/training/runs/${encodeURIComponent(state.currentExperiment)}/checkpoints`);
    if (seq !== ckptSeq) return; /* حلّت محلها دعوة أحدث */
    clear(ckptBody);
    if (!Array.isArray(list) || !list.length) {
      ckptBody.append(el("div", { class: "hint" }, [S("لا توجد نقاط حفظ لهذه التجربة بعد.", "No checkpoints for this run yet.")]));
      return;
    }
    const tbody = el("tbody");
    for (const c of list) {
      const name = basePath(c.path);
      const btn = el("button", { class: "btn sm ghost", type: "button" }, [S("استكمال من هنا", "Resume here")]);
      btn.addEventListener("click", async () => {
        if (!name) { toast(S("لا يمكن تحديد نقطة الحفظ.", "Cannot resolve the checkpoint name."), "warn"); return; }
        setBusy(btn, true, S("جارٍ الاستكمال…", "Resuming…"));
        try {
          await post(`/training/resume?experiment=${encodeURIComponent(state.currentExperiment)}&checkpoint=${encodeURIComponent(name)}`);
          toast(S(`بدأ استكمال التدريب من ${name}.`, `Training resumed from ${name}.`), "ok");
          pollStatus();
        } catch (err) {
          toast(err.message, "error", 10000);
        } finally {
          setBusy(btn, false);
        }
      });
      tbody.append(el("tr", {}, [
        el("td", { class: "latin" }, [c.run_id || "—"]),
        el("td", {}, [el("span", { class: `badge ${String(c.kind).startsWith("G") ? "ok" : "info"}` }, [c.kind])]),
        el("td", { class: "num" }, [String(c.epoch ?? 0)]),
        el("td", { class: "num" }, [String(c.global_step ?? 0)]),
        el("td", { class: "latin small" }, [fmtTime(c.created_at)]),
        el("td", { class: "num" }, [fmtMB(c.size_mb)]),
        el("td", {}, [btn]),
      ]));
    }
    ckptBody.append(el("div", { class: "table-wrap" }, [
      el("table", { class: "tbl" }, [
        el("thead", {}, [el("tr", {}, [
          el("th", {}, [S("المعرّف", "Id")]),
          el("th", {}, [S("النوع", "Kind")]),
          el("th", {}, [S("الدورة", "Epoch")]),
          el("th", {}, [S("الخطوة", "Step")]),
          el("th", {}, [S("التاريخ", "Date")]),
          el("th", {}, [S("الحجم", "Size")]),
          el("th", {}, [S("إجراء", "Action")]),
        ])]),
        tbody,
      ]),
    ]));
  } catch (err) {
    if (seq !== ckptSeq) return;
    clear(ckptBody);
    ckptBody.append(el("div", { class: "hint" }, [err.message]));
  }
}

/* ------------------------------ السجلات ------------------------------ */

async function refreshLogs() {
  if (!state.currentExperiment) {
    logsViewer.textContent = S("حدد تجربة لعرض سجلها.", "Select a run to view its log.");
    return;
  }
  try {
    const text = await getText(`/training/runs/${encodeURIComponent(state.currentExperiment)}/logs?lines=200`);
    logsViewer.textContent = text && text.trim() ? text : S("(السجل فارغ)", "(log is empty)");
    logsViewer.scrollTop = logsViewer.scrollHeight;
  } catch (err) {
    logsViewer.textContent = err.message;
  }
}

/* ------------------------------ الربط ------------------------------ */

btnPrepare.addEventListener("click", runPrepare);
btnStart.addEventListener("click", runStart);
btnStop.addEventListener("click", runStop);
btnResume.addEventListener("click", runResume);
btnExport.addEventListener("click", runExport);
btnCkptRefresh.addEventListener("click", refreshCheckpoints);
btnLogsRefresh.addEventListener("click", refreshLogs);

const monitorTimer = setInterval(pollStatus, 3000);
const logTimer = setInterval(() => {
  if (document.visibilityState === "visible" && state.currentExperiment) refreshLogs();
}, 10000);

window.addEventListener("pagehide", () => {
  clearInterval(prepareTimer);
  clearInterval(monitorTimer);
  clearInterval(logTimer);
  if (lossChart) { try { lossChart.destroy(); } catch { /* noop */ } lossChart = null; }
}, { once: true });

/* ------------------------------ التحميل الأولي ------------------------------ */

renderPrepare({ stage: "idle" });
drawChart();
await Promise.allSettled([pollStatus(), loadRuns()]);
refreshCheckpoints();
refreshLogs();
