/* ============================================================
   forgestream.js — البث اللحظي المتكامل عبر VCClient Forge
   ------------------------------------------------------------
   مايكروفون → AudioWorklet (PCM f32 بمعدل جلسة Forge) → WebSocket
   (/api/vcforge/ws) → خادم VCClient Forge → إطارات محوّلة f32 →
   مقيد ناعم + تخزين امتصاص تذبذب + قياسات وموجات لحظية.

   · كل التخصيص والتحكم: انزياح النغمة، نسبة الفهرس، كسب الدخل،
     حجم الخرج، بوابة الصمت، مرشحي HPF/LPF، طريقة f0، حجم الكتلة،
     جهاز الحوسبة، اختيار الميكروفون والسماعة، البصمة/العزل،
     الإعداد الموصى به للعراقي ومحايد، A/B، دفع للكلام، كتم،
     اختبار المكبر، تسجيل WAV ستيريو، التليمتري الحي، وسجل الأحداث.
   · كل طلبات REST تمر عبر /api/vcforge/api مع Authorization Bearer + ETag.
   ============================================================ */

import { S } from "../core/i18n.js";
import { initShell } from "../core/shell.js";
import {
  API_BASE, bus, get, post, del, getToken, setUnloadGuard,
} from "../core/api.js";
import {
  el, icon, qs, clear, clamp, fmtNum, fmtMs,
  saveLocal, loadLocal, setBusy,
} from "../core/dom.js";
import { toast } from "../core/ui.js";
import { drawSparkline } from "../core/charts.js";
import {
  RingHistory, JitterAdaptor, ConnQuality, QUALITY_LABELS,
  WavRecorder, Scope, fmtKbps, fmtDur, nowClock,
} from "./rt-helpers.js";

const root = initShell();

/* ------------------------------ ثوابت ------------------------------ */

const PROXY = "/vcforge/api";
const PROXY_FETCH = `${API_BASE}${PROXY}`;
const DEFAULT_SR = 48000;
const RECONNECT_MIN_MS = 500;
const RECONNECT_MAX_MS = 8000;
const STATS_EVERY_MS = 1000;
const EVT_KEEP = 40;
const SETTINGS_KEY = "ivs_forgestream_v2";
const CHUNK_SEC_CHOICES = [0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0];
const EXTRA_SEC_CHOICES = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0];
const F0_ESTIMATORS = ["rmvpe", "fcpe"];

const LOCKED_FIELDS = new Set([
  "model_id", "chunk_sec", "pitch_estimator", "extra_frame_sec",
  "compute_device_id", "input_mode",
]);

/* معاملات النبرة والصوت — أشرطة تحديد متزامنة + تطبيق لحظي */
const LIVE_SLIDERS = [
  {
    key: "pitch_shift", id: "pitch",
    label: S("انزياح النغمة", "Pitch Shift"), latin: "semitones",
    min: -24, max: 24, step: 1, def: 0,
    fmt: (v) => `${Math.round(v) > 0 ? "+" : ""}${Math.round(v)}`,
    hint: S(
      "رفع أو خفض طبقة الصوت بأنصاف النغمات. الموجب = صوت أعلى، السالب = أعمق (شريط تحديد فوري).",
      "Raise or lower pitch in semitones. Positive = higher, negative = deeper (live slider).",
    ),
  },
  {
    key: "index_ratio", id: "index",
    label: S("نسبة الفهرس", "Index Ratio"), latin: "0…1",
    min: 0, max: 1, step: 0.01, def: 0.88,
    fmt: (v) => Number(v).toFixed(2),
    hint: S(
      "قوة مزج سمات الصوت العراقي من الفهرس. 0.88 موصى به؛ خفّضه ليبقى أقرب لصوتك الأصلي.",
      "How strongly retrieval index features blend in. 0.88 recommended; lower to stay closer to original voice.",
    ),
  },
  {
    key: "input_gain", id: "ingain",
    label: S("كسب الإدخال (الميكروفون)", "Input Gain"), latin: "0.1…5.0×",
    min: 0.1, max: 5.0, step: 0.05, def: 1.8,
    fmt: (v) => `${Number(v).toFixed(2)}×`,
    hint: S(
      "تضخيم إشارة الميكروفون فعليًا قبل دخولها لخادم Forge — يرفع قوة الاستنساخ ويمنع تقطّع الأصوات الهادئة.",
      "Amplifies mic signal directly before Forge — strengthens cloning output and prevents quiet syllable dropouts.",
    ),
  },
  {
    key: "noise_gate", id: "gate",
    label: S("بوابة الضوضاء / الصمت", "Noise Gate · dB"), latin: "dB",
    min: -70, max: -15, step: 1, def: -52,
    fmt: (v) => `${Math.round(v)} dB`,
    hint: S(
      "الأصوات الأهدأ من هذا المستوى تُحجب تلقائيًا لمنع التقاط الضوضاء المحيطة (-52 dB موصى به لتفادي قص نهايات الكلمات).",
      "Audio quieter than this threshold is gated out automatically (-52 dB recommended to avoid clipping word tails).",
    ),
  },
  {
    key: "high_pass_filter_cutoff", id: "hpf",
    label: S("مرشح الترددات المنخفضة (HPF)", "High-Pass Cutoff"), latin: "Hz",
    min: 20, max: 500, step: 5, def: 100,
    fmt: (v) => `${Math.round(v)} Hz`,
    hint: S(
      "إزالة همهمة التكييف والاهتزازات المنخفضة تحت التردد المحدد.",
      "Removes low-frequency rumble/hum below this cutoff frequency.",
    ),
  },
  {
    key: "low_pass_filter_cutoff", id: "lpf",
    label: S("مرشح الترددات العالية (LPF)", "Low-Pass Cutoff"), latin: "Hz",
    min: 2000, max: 20000, step: 250, def: 12000,
    fmt: (v) => `${Math.round(v)} Hz`,
    hint: S(
      "تخفيف الهسيس والصفير العالي فوق التردد المحدد.",
      "Softens high-frequency hiss above this cutoff frequency.",
    ),
  },
];

const PHASE_BADGE = {
  idle: [S("خامل", "Idle"), "idle"],
  connecting: [S("جارٍ الاتصال", "Connecting"), "info loading"],
  streaming: [S("بث نشط", "Streaming"), "ok"],
  error: [S("خطأ", "Error"), "bad"],
};

/* ------------------------------ الإعدادات والحالة ------------------------------ */

function loadSavedSettings() {
  try { return JSON.parse(loadLocal(SETTINGS_KEY) || "{}") || {}; } catch { return {}; }
}

const saved = loadSavedSettings();

const settings = {
  model_id: saved.model_id || "",
  pitch_shift: saved.pitch_shift ?? 0,
  index_ratio: saved.index_ratio ?? 0.88,
  input_gain: saved.input_gain ?? 1.8,
  output_gain: saved.output_gain ?? 1.8,
  noise_gate: saved.noise_gate ?? -52,
  enable_high_pass_filter: saved.enable_high_pass_filter !== false,
  high_pass_filter_cutoff: saved.high_pass_filter_cutoff ?? 100,
  enable_low_pass_filter: saved.enable_low_pass_filter !== false,
  low_pass_filter_cutoff: saved.low_pass_filter_cutoff ?? 12000,
  chunk_sec: saved.chunk_sec ?? 0.5,
  extra_frame_sec: saved.extra_frame_sec ?? 0.5,
  pitch_estimator: F0_ESTIMATORS.includes(saved.pitch_estimator) ? saved.pitch_estimator : "rmvpe",
  compute_device_id: Number.isFinite(Number(saved.compute_device_id)) ? Number(saved.compute_device_id) : 0,
  pass_through: saved.pass_through === true,
  aec: saved.aec !== false,
  browserNs: saved.browserNs === true,
  monitor: saved.monitor === true,
  pttMode: saved.pttMode === true,
  autoReconnect: saved.autoReconnect !== false,
  _hubSyncedAt: Number(saved._hubSyncedAt || 0),
};

function persistSettings() {
  saveLocal(SETTINGS_KEY, JSON.stringify(settings));
}

const state = {
  phase: "idle",
  forgeUp: false,
  session: null,
  sessionEtag: null,
  forgeSettings: null,
  forgeSettingsEtag: null,
  models: [],
  computeDevices: [],
  running: false,
  muted: false,
  pttHold: false,
  abHold: false,
  abToggle: false,
  recording: false,
  sinkFailed: false,
  zeroVolWarned: false,
  outCtxSuspendedWarned: false,
  ws: null,
  statusWs: null,
  audioCtx: null,
  sourceNode: null,
  workletNode: null,
  workletUrl: null,
  analyserIn: null,
  analyserOut: null,
  inGain: null,
  outGain: null,
  monGain: null,
  limiter: null,
  mediaStream: null,
  scopeIn: null,
  scopeOut: null,
  recorder: null,
  recUrl: null,
  drawRaf: null,
  statsTimer: null,
  reconnectTimer: null,
  reconnectAttempt: 0,
  reconnects: 0,
  quality: new ConnQuality(),
  jitter: null,
  srvHist: new RingHistory(120),
  cliHist: new RingHistory(120),
  pendingChunkTimes: [],
  telemetry: {},
  evtLog: [],
  stats: {
    sentFrames: 0,
    recvFrames: 0,
    sentBytes: 0,
    recvBytes: 0,
    startedAt: 0,
    lastBytesAt: 0,
    lastSentBytes: 0,
    lastRecvBytes: 0,
    rateIn: 0,
    rateOut: 0,
    underruns: 0,
  },
  keyboardOn: false,
};

let playQueue = [];
let playing = false;
let nextPlayTime = 0;
let livePushTimer = null;

/* ------------------------------ أدوات وكيل Forge المصادق عليه ------------------------------ */

function encodeSafe(s) {
  try { return encodeURIComponent(s ?? ""); } catch { return ""; }
}

async function forgeFetch(path, options = {}) {
  const token = getToken();
  const headers = { ...(options.headers || {}) };
  if (token) headers.Authorization = `Bearer ${token}`;
  return fetch(`${PROXY_FETCH}${path}`, {
    ...options,
    headers,
    credentials: "same-origin",
  });
}

async function loadSession() {
  try {
    const res = await forgeFetch("/api/session");
    if (!res.ok) { state.session = null; return null; }
    state.sessionEtag = res.headers.get("etag") || state.sessionEtag;
    state.session = await res.json();
    return state.session;
  } catch {
    state.session = null;
    return null;
  }
}

async function loadModels() {
  try {
    const data = await get(`${PROXY}/api/models`);
    state.models = Array.isArray(data) ? data : [];
  } catch {
    state.models = [];
  }
}

async function loadComputeDevices() {
  try {
    const data = await get(`${PROXY}/api/devices/compute`);
    state.computeDevices = Array.isArray(data) ? data : (data?.devices || []);
  } catch {
    state.computeDevices = [];
  }
}

async function loadForgeSettings() {
  try {
    const res = await forgeFetch("/api/settings");
    if (!res.ok) return null;
    state.forgeSettingsEtag = res.headers.get("etag") || state.forgeSettingsEtag;
    state.forgeSettings = await res.json();
    return state.forgeSettings;
  } catch {
    return null;
  }
}

function buildSnapshotPayload() {
  const base = state.session?.snapshot || {};
  const modelId = ui.model?.value || settings.model_id || base.model_id || state.models[0]?.id || "";
  let hpf = clamp(Number(settings.high_pass_filter_cutoff) || 100, 1, 23000);
  let lpf = clamp(Number(settings.low_pass_filter_cutoff) || 12000, 100, 24000);
  if (hpf >= lpf) lpf = Math.min(24000, hpf + 100);
  return {
    ...base,
    model_id: modelId,
    input_mode: "client",
    compute_device_id: Number(settings.compute_device_id) || 0,
    chunk_sec: Number(settings.chunk_sec) || 0.5,
    extra_frame_sec: Number(settings.extra_frame_sec) || 0.5,
    pitch_estimator: F0_ESTIMATORS.includes(settings.pitch_estimator) ? settings.pitch_estimator : "rmvpe",
    pitch_shift: Math.round(Number(settings.pitch_shift) || 0),
    index_ratio: Number(clamp(Number(settings.index_ratio) || 0, 0, 1).toFixed(2)),
    input_gain: Number(clamp(Number(settings.input_gain) || 1, 0, 10).toFixed(2)),
    output_gain: Number(clamp(Number(settings.output_gain) ?? 1, 0, 10).toFixed(2)),
    noise_gate: Number(clamp(Number(settings.noise_gate) ?? -35, -100, 0).toFixed(1)),
    enable_high_pass_filter: Boolean(settings.enable_high_pass_filter),
    high_pass_filter_cutoff: hpf,
    enable_low_pass_filter: Boolean(settings.enable_low_pass_filter),
    low_pass_filter_cutoff: lpf,
    pass_through: Boolean(settings.pass_through),
    enable_performance_monitor: true,
    realtime_process_status_enabled: true,
    realtime_output_status_enabled: true,
  };
}

/* ------------------------------ بناء الهيكل الكامل ------------------------------ */

function card(ico, title, sub, { id = "", bodyClass = "card-body" } = {}) {
  const body = el("div", { class: bodyClass });
  const box = el("div", { class: "card", id: id || null }, [
    el("div", { class: "card-head" }, [
      el("div", { class: "card-title" }, [
        el("span", { class: "card-ico" }, [icon(ico, 17)]),
        title,
        sub ? el("span", { class: "sub latin" }, [sub]) : null,
      ]),
    ]),
    body,
  ]);
  return { box, body };
}

function buildIntroNotice() {
  return el("div", { class: "notice info" }, [
    icon("mic", 20),
    el("div", {}, [
      el("p", { style: "font-weight:700;margin:0 0 4px" }, [
        S("بث صوتي حي عبر محرك VCClient Forge مع تحكم كامل", "Live voice call powered by VCClient Forge with full customization"),
      ]),
      el("p", { class: "small", style: "margin:0" }, [
        S(
          "اضغط «بدء البث اللحظي» وتكلم في الميكروفون — كل تعديل في النغمة، الفهرس، الكسب، الفلاتر، وبوابة الضوضاء يُطبَّق مباشرةً. ",
          "Press “Start Streaming” and speak — pitch, index, gain, filters, and noise gate apply live cleanly. ",
        ),
        el("span", { class: "muted" }, [
          S("نصيحة: استخدم سماعات رأس لتجنب ارتداد الصوت.", "Tip: use headphones to avoid audio feedback."),
        ]),
      ]),
      el("p", { class: "small muted", style: "margin:6px 0 0" }, [
        S("اختصارات لوحة المفاتيح أثناء البث:", "Keyboard shortcuts while streaming:"),
        " ", el("kbd", { class: "k" }, ["M"]), ` ${S("كتم/إلغاء", "mute/unmute")} · `,
        el("kbd", { class: "k" }, ["B"]), ` ${S("(مع الاستمرار) سماع الأصلي", "(hold) hear original")} · `,
        el("kbd", { class: "k" }, ["Space"]), ` ${S("(مع الاستمرار) دفع للكلام", "(hold) push-to-talk")}`,
      ]),
    ]),
  ]);
}

function buildControlsCard() {
  const { box, body } = card("mic", S("التحكم بالجلسة والأجهزة", "Session & Device Controls"), "Forge Controls", {
    bodyClass: "card-body rt-controls",
  });

  body.append(
    el("div", { class: "row", id: "fs-state", style: "gap:8px;flex-wrap:wrap" }, [
      el("span", { class: "badge idle dot" }, [S("خامل", "Idle")]),
      el("span", { class: "small muted" }, [S("اختر النموذج والإعدادات ثم اضغط بدء البث.", "Select model & options, then press Start.")]),
      el("span", { class: "badge info dot", id: "fs-quality" }, ["—"]),
    ]),

    el("div", { class: "form-grid" }, [
      el("div", { class: "field" }, [
        el("div", { class: "row between", style: "gap:6px" }, [
          el("label", { for: "fs-model" }, [S("نموذج Forge (ONNX)", "Forge model (ONNX)")]),
          el("div", { class: "row tight" }, [
            el("button", {
              class: "btn ghost xs", type: "button", id: "fs-model-refresh",
              title: S("تحديث نماذج Forge", "Refresh Forge models"),
            }, [icon("refresh", 12)]),
            el("a", { class: "btn ghost xs", href: "/modelhub" }, [icon("download", 12), S("تنزيل نماذج", "Model Hub")]),
          ]),
        ]),
        el("select", { class: "select", id: "fs-model" }, [
          el("option", { value: "" }, [S("جارٍ جلب النماذج…", "Loading models…")]),
        ]),
      ]),
      el("div", { class: "field" }, [
        el("label", { for: "fs-compute" }, [S("جهاز الحوسبة (CPU/GPU)", "Compute device")]),
        el("select", { class: "select", id: "fs-compute" }, [
          el("option", { value: "0" }, ["Default (0)"]),
        ]),
      ]),
      el("div", { class: "field" }, [
        el("label", { for: "fs-mic" }, [S("ميكروفون الإدخال", "Input microphone"), " ", el("span", { class: "latin small muted" }, ["Input"])]),
        el("select", { class: "select", id: "fs-mic" }, [
          el("option", { value: "" }, [S("الافتراضي للنظام", "System default")]),
        ]),
      ]),
      el("div", { class: "field" }, [
        el("label", { for: "fs-out" }, [S("جهاز الإخراج", "Output device"), " ", el("span", { class: "latin small muted" }, ["Output"])]),
        el("select", { class: "select", id: "fs-out" }, [
          el("option", { value: "" }, [S("الافتراضي للنظام", "System default")]),
        ]),
      ]),
      el("div", { class: "field" }, [
        el("label", { for: "fs-chunk" }, [S("حجم الكتلة", "Chunk duration"), " ", el("span", { class: "latin small muted" }, ["chunk_sec"])]),
        el("select", { class: "select", id: "fs-chunk" }, CHUNK_SEC_CHOICES.map((v) => el("option", { value: String(v) }, [`${v} s`]))),
        el("span", { class: "hint" }, [S("أقل = زمن استجابة أقل (يحتاج GPU أسرع).", "Lower = lower latency (needs faster GPU).")]),
      ]),
      el("div", { class: "field" }, [
        el("label", { for: "fs-extra" }, [S("سياق إضافي", "Extra context"), " ", el("span", { class: "latin small muted" }, ["extra_frame_sec"])]),
        el("select", { class: "select", id: "fs-extra" }, EXTRA_SEC_CHOICES.map((v) => el("option", { value: String(v) }, [`${v} s`]))),
        el("span", { class: "hint" }, [S("يحسّن استقرار النبرة وتقليل التقطيع.", "Improves pitch stability & continuity.")]),
      ]),
    ]),

    el("div", { class: "field" }, [
      el("label", {}, [S("معلومات الخادم والجلسة", "Server & session info")]),
      el("div", { class: "small muted", id: "fs-info-box" }, ["…"]),
    ]),

    el("div", { class: "rt-btn-row" }, [
      el("button", { class: "btn primary", type: "button", id: "fs-start" }, [
        icon("play", 16), ` ${S("بدء البث اللحظي", "Start streaming")}`,
      ]),
      el("button", { class: "btn ghost hidden", type: "button", id: "fs-rebuild" }, [
        icon("bolt", 15), ` ${S("إعادة بناء الجلسة بالإعدادات الجديدة", "Rebuild session with new settings")}`,
      ]),
    ]),

    el("div", { class: "rt-btn-row" }, [
      el("button", { class: "btn sm", type: "button", id: "fs-mute", "aria-pressed": "false" }, [
        icon("mic", 14), ` ${S("كتم الميكروفون", "Mute mic")}`,
      ]),
      el("button", { class: "btn sm", type: "button", id: "fs-ptt", "aria-pressed": "false" }, [
        icon("play", 14), ` ${S("دفع للكلام", "Push-to-Talk")}`,
      ]),
      el("button", { class: "btn sm ghost", type: "button", id: "fs-ab", "aria-pressed": "false", title: S("استمر بالضغط أو اضغط B", "Hold or press B") }, [
        S("قارن الأصلي ⇄ المحوّل", "A/B Original ⇄ Converted"),
      ]),
      el("button", { class: "btn sm ghost", type: "button", id: "fs-rec", "aria-pressed": "false" }, [
        icon("wave", 14), ` ${S("تسجيل الجلسة (WAV)", "Record session (WAV)")}`,
      ]),
      el("button", { class: "btn sm ghost", type: "button", id: "fs-test-speaker" }, [
        icon("speaker", 14), ` ${S("اختبار المكبر", "Test speaker")}`,
      ]),
    ]),

    el("label", { class: "check" }, [
      el("input", { type: "checkbox", id: "fs-ptt-mode" }),
      ` ${S("وضع «دفع للكلام» — الميكروفون مكتوم إلا أثناء ضغط Space/الزر", "Push-to-Talk mode — mic muted unless Space/button is held")} `,
    ]),
    el("label", { class: "check" }, [
      el("input", { type: "checkbox", id: "fs-autoreconnect", checked: true }),
      ` ${S("إعادة اتصال تلقائية عند الانقطاع", "Auto-reconnect on drop (exponential backoff)")} `,
    ]),

    el("div", { id: "fs-rec-box", class: "hidden" }),
    el("div", { id: "fs-playback-alert", class: "hidden" }),
    el("div", { id: "fs-error-banner", class: "hidden" }),
  );
  return box;
}

function buildParamsCard() {
  const { box, body } = card("ear", S("معاملات النبرة والصوت", "Voice, Tone & DSP Parameters"), "Live sliders", {
    bodyClass: "card-body rt-controls",
  });

  const sliderRows = LIVE_SLIDERS.map((p) => el("div", { class: "stack tight" }, [
    el("div", { class: "row between" }, [
      el("label", { for: `fs-${p.id}` }, [p.label, " ", el("span", { class: "latin small muted" }, [p.latin])]),
      el("span", { class: "row tight" }, [
        el("input", {
          type: "number", class: "input sm", id: `fs-${p.id}-num`, style: "width:84px",
          min: String(p.min), max: String(p.max), step: String(p.step), value: String(settings[p.key]),
        }),
        el("span", { class: "slider-val", id: `fs-${p.id}-val` }, [p.fmt(settings[p.key])]),
      ]),
    ]),
    el("input", {
      type: "range", id: `fs-${p.id}`,
      min: String(p.min), max: String(p.max), step: String(p.step), value: String(settings[p.key]),
    }),
    el("div", { class: "hint" }, [p.hint]),
  ]));

  body.append(
    el("div", { class: "row between" }, [
      el("span", { class: "small muted" }, [S("كل شريط تحديد يُطبَّق لحظيًا على الجلسة الحية.", "Every slider updates the live Forge session immediately.")]),
      el("span", { class: "badge ok", id: "fs-applied", style: "opacity:0;transition:opacity .35s" }, [S("طُبِّقت ✓", "Applied ✓")]),
    ]),
    el("div", { class: "rt-btn-row" }, [
      el("button", { class: "btn sm primary", type: "button", id: "fs-preset-best" }, [
        icon("check", 14), ` ${S("الإعداد الموصى به للعراقي", "Recommended Iraqi preset")}`,
      ]),
      el("button", { class: "btn sm ghost", type: "button", id: "fs-preset-neutral" }, [
        S("محايد", "Neutral"),
      ]),
      el("button", { class: "btn sm ghost", type: "button", id: "fs-save-defaults" }, [
        icon("save", 14), ` ${S("حفظ كافتراضي في Forge", "Save as Forge defaults")}`,
      ]),
    ]),
    ...sliderRows,
    el("div", { class: "stack tight" }, [
      el("div", { class: "row between" }, [
        el("label", { for: "fs-volume" }, [S("حجم الخرج", "Output gain"), " ", el("span", { class: "latin small muted" }, ["Output Gain"])]),
        el("span", { class: "slider-val", id: "fs-volume-val" }, [`${Math.round(settings.output_gain * 100)}%`]),
      ]),
      el("input", { type: "range", id: "fs-volume", min: "0", max: "4", step: "0.05", value: String(settings.output_gain) }),
      el("div", { class: "hint" }, [S("مستوى الصوت الخارج عبر المتصفح (حتى 400% مع تطبيع تلقائي للجهارة ومقيد ناعم لمنع التشويه).", "Browser output level (up to 400% with automatic loudness makeup + soft limiter).")]),
    ]),
    el("div", { class: "field" }, [
      el("label", { for: "fs-f0" }, [S("طريقة استخراج الطبقة (Pitch Estimator)", "Pitch estimator")]),
      el("select", { class: "select", id: "fs-f0" }, [
        el("option", { value: "rmvpe" }, ["rmvpe — " + S("الأدق للعربية", "Best accuracy")]),
        el("option", { value: "fcpe" }, ["fcpe — " + S("أسرع وأخف على المعالج", "Faster / lighter")]),
      ]),
      el("span", { class: "hint" }, [S("تغيير طريقة الطبقة يتطلب إعادة بناء الجلسة.", "Changing pitch estimator rebuilds the session.")]),
    ]),
    el("label", { class: "check" }, [
      el("input", { type: "checkbox", id: "fs-hpf-en", checked: settings.enable_high_pass_filter }),
      ` ${S("تفعيل مرشح الترددات المنخفضة (HPF)", "Enable High-Pass Filter")}`,
    ]),
    el("label", { class: "check" }, [
      el("input", { type: "checkbox", id: "fs-lpf-en", checked: settings.enable_low_pass_filter }),
      ` ${S("تفعيل مرشح الترددات العالية (LPF)", "Enable Low-Pass Filter")}`,
    ]),
    el("label", { class: "check" }, [
      el("input", { type: "checkbox", id: "fs-aec", checked: settings.aec }),
      ` ${S("عزل صدى السماعة (Echo Cancellation — موصى به عند استخدام مكبر)", "Echo cancellation (recommended when using speakers)")}`,
    ]),
    el("label", { class: "check" }, [
      el("input", { type: "checkbox", id: "fs-ns", checked: settings.browserNs }),
      ` ${S("كبت ضوضاء المتصفح (Noise Suppression — أوقفه إذا كان يقطّع الصوت الهادئ)", "Browser noise suppression (keep off if cutting quiet speech)")}`,
    ]),
    el("label", { class: "check" }, [
      el("input", { type: "checkbox", id: "fs-monitor", checked: settings.monitor }),
      ` ${S("سماع صوتك الأصلي مع الصوت المحوّل (Monitor)", "Hear original voice alongside converted voice")}`,
    ]),
    el("label", { class: "check" }, [
      el("input", { type: "checkbox", id: "fs-pass-through", checked: settings.pass_through }),
      ` ${S("تمرير مباشر بدون تحويل في Forge (Pass-Through)", "Forge server Pass-Through (bypass)")}`,
    ]),
  );
  return box;
}

function buildStatusCard() {
  const { box, body } = card("info", S("حالة الجلسة والتليمتري", "Session & Forge Status"), "Session");
  body.id = "fs-status-box";
  return box;
}

function meterRow(baseId, label) {
  return el("div", { class: "meter", id: baseId }, [
    el("span", { class: "meter-label" }, [label, el("span", { class: "latin", id: `${baseId}-db` }, ["-inf dB"])]),
    el("div", { class: "meter-bar" }, [
      el("span", { class: "meter-fill", id: `${baseId}-fill`, style: "width:0%" }),
      el("span", { id: `${baseId}-peak`, style: "position:absolute;top:0;bottom:0;width:2px;border-radius:1px;background:var(--text-1);opacity:0;" }),
    ]),
  ]);
}

function tileEl(id, label) {
  return el("div", { class: "tile" }, [el("span", { class: "t-label" }, [label]), el("span", { class: "t-value", id }, ["—"])]);
}

function buildMetersCard() {
  const { box, body } = card("chart", S("المستويات والموجات والعدادات", "Levels, Scopes & Counters"), "Meters");
  box.classList.add("rt-span-full");
  body.append(
    meterRow("fs-meter-in", S("الدخل (مايكروفون)", "Input (mic)")),
    meterRow("fs-meter-out", S("الخرج (الصوت المحوّل)", "Output (converted)")),
    el("div", { class: "grid cols-3" }, [
      el("div", { class: "stack tight", style: "gap:4px;min-width:0" }, [
        el("span", { class: "small muted" }, [S("موجة الدخل", "Input waveform")]),
        el("canvas", { class: "scope-canvas", id: "fs-wave-in", style: "height:74px" }),
      ]),
      el("div", { class: "stack tight", style: "gap:4px;min-width:0" }, [
        el("span", { class: "small muted" }, [S("موجة الخرج", "Output waveform")]),
        el("canvas", { class: "scope-canvas", id: "fs-wave-out", style: "height:74px" }),
      ]),
      el("div", { class: "stack tight", style: "gap:4px;min-width:0" }, [
        el("span", { class: "small muted" }, [S("طيف الخرج", "Output spectrum")]),
        el("canvas", { class: "scope-canvas", id: "fs-spec-out", style: "height:74px" }),
      ]),
    ]),
    el("div", { class: "tiles" }, [
      tileEl("fs-frames-sent", S("إطارات مُرسلة", "Frames sent")),
      tileEl("fs-frames-recv", S("إطارات مستلمة", "Frames received")),
      tileEl("fs-uptime", S("مدة الجلسة", "Duration")),
      tileEl("fs-bytes", S("معدل البيانات", "Data rate")),
      tileEl("fs-underruns", S("انقطاعات تشغيل", "Underruns")),
      tileEl("fs-tele-proc", S("معالجة Forge", "Forge proc")),
    ]),
  );
  return box;
}

function buildLatencyCard() {
  const { box, body } = card("clock", S("لوحة زمن الاستجابة", "Latency Panel"), "Latency");
  box.classList.add("rt-span-full");
  body.append(
    el("div", { class: "tiles" }, [
      tileEl("fs-cli-min", S("عميل — أدنى", "Client — min")),
      tileEl("fs-cli-avg", S("عميل — متوسط", "Client — avg")),
      tileEl("fs-cli-p95", S("عميل — p95", "Client — p95")),
      tileEl("fs-srv-avg", S("خادم — متوسط", "Forge — avg")),
    ]),
    el("div", { class: "grid cols-2" }, [
      el("div", { class: "spark-box" }, [
        el("div", { class: "bar-label", style: "margin-bottom:4px" }, [S("تأخير الاستجابة (ms)", "Response latency (ms)")]),
        el("canvas", { id: "fs-spark-cli", style: "width:100%;height:46px;display:block" }),
      ]),
      el("div", { class: "spark-box" }, [
        el("div", { class: "bar-label", style: "margin-bottom:4px" }, [S("معالجة Forge (ms)", "Forge processing (ms)")]),
        el("canvas", { id: "fs-spark-srv", style: "width:100%;height:46px;display:block" }),
      ]),
    ]),
    el("div", { class: "notice info", id: "fs-verdict" }, [S("لا توجد قياسات بعد.", "No measurements yet.")]),
  );
  return box;
}

function buildEventsCard() {
  const { box, body } = card("list", S("سجل أحداث الجلسة", "Session Event Log"), "Events");
  body.append(
    el("div", { class: "evlog", id: "fs-evt-box" }, [
      el("p", { class: "muted small", style: "margin:0" }, [S("لا أحداث بعد.", "No events yet.")]),
    ]),
  );
  return box;
}

root.append(
  el("div", { class: "page-head" }, [
    el("div", { class: "page-head-text" }, [
      el("div", { class: "page-title" }, [
        el("span", { class: "title-ico" }, [icon("bolt", 22)]),
        S("البث اللحظي عبر Forge", "Forge Realtime Stream"),
      ]),
      el("div", { class: "page-sub" }, [
        S(
          "تحويل صوتي لحظي مباشر عبر خادم VCClient Forge مع كامل أدوات التحكم والتخصيص والقياس.",
          "Real-time voice streaming powered by VCClient Forge with full customization, DSP sliders, and telemetry.",
        ),
      ]),
    ]),
    el("div", { class: "page-actions" }, [
      el("a", { class: "btn ghost sm", href: "/vcforge" }, [icon("puzzle", 14), S("لوحة وحدة Forge", "Forge unit panel")]),
      el("a", { class: "btn ghost sm", href: "/realtime" }, [icon("wave", 14), S("البث الكلاسيكي", "Classic realtime")]),
    ]),
  ]),
  buildIntroNotice(),
  el("div", { class: "rt-grid" }, [
    buildControlsCard(),
    buildParamsCard(),
    buildStatusCard(),
    buildMetersCard(),
    buildLatencyCard(),
    buildEventsCard(),
  ]),
);

const ui = {
  stateLine: qs("#fs-state"),
  quality: qs("#fs-quality"),
  model: qs("#fs-model"),
  compute: qs("#fs-compute"),
  micSelect: qs("#fs-mic"),
  outSelect: qs("#fs-out"),
  chunkSec: qs("#fs-chunk"),
  extraSec: qs("#fs-extra"),
  infoBox: qs("#fs-info-box"),
  btnStart: qs("#fs-start"),
  btnRebuild: qs("#fs-rebuild"),
  muteBtn: qs("#fs-mute"),
  pttBtn: qs("#fs-ptt"),
  abBtn: qs("#fs-ab"),
  recBtn: qs("#fs-rec"),
  btnTest: qs("#fs-test-speaker"),
  pttMode: qs("#fs-ptt-mode"),
  autoReconnect: qs("#fs-autoreconnect"),
  recBox: qs("#fs-rec-box"),
  playbackAlert: qs("#fs-playback-alert"),
  errorBanner: qs("#fs-error-banner"),
  applied: qs("#fs-applied"),
  presetBest: qs("#fs-preset-best"),
  presetNeutral: qs("#fs-preset-neutral"),
  saveDefaults: qs("#fs-save-defaults"),
  volume: qs("#fs-volume"),
  volumeVal: qs("#fs-volume-val"),
  f0: qs("#fs-f0"),
  hpfEn: qs("#fs-hpf-en"),
  lpfEn: qs("#fs-lpf-en"),
  aec: qs("#fs-aec"),
  ns: qs("#fs-ns"),
  monitor: qs("#fs-monitor"),
  passThrough: qs("#fs-pass-through"),
  statusBox: qs("#fs-status-box"),
  evtBox: qs("#fs-evt-box"),
  verdict: qs("#fs-verdict"),
  waveIn: qs("#fs-wave-in"),
  waveOut: qs("#fs-wave-out"),
  specOut: qs("#fs-spec-out"),
  sparkCli: qs("#fs-spark-cli"),
  sparkSrv: qs("#fs-spark-srv"),
  sliders: {},
};

/* ------------------------------ سجل الأحداث والحالة ------------------------------ */

function logEvt(msg, kind = "info") {
  state.evtLog.unshift({ t: nowClock(), msg, kind });
  if (state.evtLog.length > EVT_KEEP) state.evtLog.length = EVT_KEEP;
  const box = ui.evtBox;
  if (!box) return;
  clear(box);
  for (const e of state.evtLog) {
    box.append(el("div", { class: `evlog-row ${e.kind}` }, [
      el("span", { class: "muted latin", style: "flex-shrink:0" }, [e.t]),
      el("span", {}, [e.msg]),
    ]));
  }
}

function renderPhaseUI() {
  const [label, cls] = PHASE_BADGE[state.phase] || PHASE_BADGE.idle;
  clear(ui.stateLine);
  ui.stateLine.append(
    el("span", { class: `badge ${cls} dot` }, [label]),
    el("span", { class: "small muted" }, [
      state.running
        ? S("البث يعمل عبر خادم Forge — تكلّم الآن.", "Streaming via Forge — speak now.")
        : (state.forgeUp ? S("خادم Forge جاهز.", "Forge server ready.") : S("خادم Forge متوقف.", "Forge server stopped.")),
    ]),
    ui.quality,
  );
  if (state.running || state.phase === "connecting") {
    ui.btnStart.className = "btn danger";
    ui.btnStart.replaceChildren(icon("stop", 16), ` ${S("إيقاف البث", "Stop streaming")}`);
  } else {
    ui.btnStart.className = "btn primary";
    ui.btnStart.replaceChildren(icon("play", 16), ` ${S("بدء البث اللحظي", "Start streaming")}`);
  }
}

function modelName(id) {
  const m = state.models.find((x) => x.id === id);
  return m ? m.name : (id || "—");
}

function kvRow(k, v) {
  return el("div", { class: "kv-row" }, [el("span", { class: "k" }, [k]), el("span", { class: "v" }, [v])]);
}

function renderStatusCard() {
  const sess = state.session;
  clear(ui.infoBox);
  if (!state.forgeUp) {
    ui.infoBox.append(el("span", { class: "bad small" }, [S("خادم Forge غير مشغّل — شغّله من /vcforge", "Forge server down — start via /vcforge")]));
  } else if (sess) {
    ui.infoBox.append(el("span", { class: "latin small" }, [
      `status=${sess.status} · in=${sess.input_sample_rate || DEFAULT_SR}Hz · out=${sess.output_sample_rate || DEFAULT_SR}Hz · mode=${sess.snapshot?.input_mode || "client"}`,
    ]));
  } else {
    ui.infoBox.append(el("span", { class: "small muted" }, [S("متصل بخادم Forge (لا توجد جلسة مبنية بعد)", "Connected to Forge (no session built yet)")]));
  }

  clear(ui.statusBox);
  ui.statusBox.append(el("div", { class: "stack tight" }, [
    kvRow(S("خادم Forge", "Forge server"), state.forgeUp ? S("يعمل", "Running") : S("متوقف", "Stopped")),
    kvRow(S("حالة الجلسة", "Session state"), sess?.status || "stopped"),
    kvRow(S("النموذج النشط", "Active model"), modelName(sess?.snapshot?.model_id || settings.model_id)),
    kvRow(S("مستخرج النغمة", "Pitch estimator"), sess?.snapshot?.pitch_estimator || settings.pitch_estimator),
    kvRow(S("انزياح النغمة / الفهرس", "Pitch / Index"), `${settings.pitch_shift} st · ${Number(settings.index_ratio).toFixed(2)}`),
    kvRow(S("معدل الإدخال / الإخراج", "Sample rates"), `${sess?.input_sample_rate || DEFAULT_SR} / ${sess?.output_sample_rate || DEFAULT_SR} Hz`),
  ]));
}

function checkRebuildNeeded() {
  const snap = state.session?.snapshot;
  if (!snap || state.session?.status !== "running") {
    ui.btnRebuild.classList.add("hidden");
    return false;
  }
  const changed = (
    (ui.model.value && ui.model.value !== snap.model_id)
    || Number(settings.chunk_sec) !== Number(snap.chunk_sec)
    || Number(settings.extra_frame_sec) !== Number(snap.extra_frame_sec)
    || settings.pitch_estimator !== snap.pitch_estimator
    || Number(settings.compute_device_id) !== Number(snap.compute_device_id)
  );
  ui.btnRebuild.classList.toggle("hidden", !changed);
  return changed;
}

/* ------------------------------ مزامنة المعاملات مع Forge ------------------------------ */

function flashApplied() {
  if (!ui.applied) return;
  ui.applied.style.opacity = "1";
  setTimeout(() => { if (ui.applied) ui.applied.style.opacity = "0"; }, 1200);
}

function scheduleLiveSync() {
  if (livePushTimer) clearTimeout(livePushTimer);
  livePushTimer = setTimeout(() => pushLiveSession(), 120);
}

async function pushLiveSession() {
  if (!state.session || state.session.status !== "running") return;
  const payload = buildSnapshotPayload();
  /* حقل مقفل يظل كما في الجلسة الجارية أثناء التعديل الحي فقط */
  const activeSnap = state.session.snapshot || {};
  for (const k of LOCKED_FIELDS) {
    if (k in activeSnap) payload[k] = activeSnap[k];
  }
  const headers = { "Content-Type": "application/json" };
  if (state.sessionEtag) headers["If-Match"] = state.sessionEtag;
  try {
    let res = await forgeFetch("/api/session", { method: "PUT", headers, body: JSON.stringify(payload) });
    if (res.status === 409 || res.status === 412) {
      await loadSession();
      if (state.session?.status !== "running") return;
      const retryHeaders = { "Content-Type": "application/json" };
      if (state.sessionEtag) retryHeaders["If-Match"] = state.sessionEtag;
      res = await forgeFetch("/api/session", { method: "PUT", headers: retryHeaders, body: JSON.stringify(payload) });
    }
    if (res.ok) {
      state.sessionEtag = res.headers.get("etag") || state.sessionEtag;
      state.session = await res.json();
      flashApplied();
      renderStatusCard();
    } else {
      const err = await res.json().catch(() => ({}));
      logEvt(`PUT /api/session → ${res.status}: ${err.message || ""}`, "warn");
    }
  } catch (err) {
    logEvt(`sync error: ${err.message}`, "bad");
  }
}

async function rebuildForgeSession() {
  setBusy(ui.btnRebuild, true, S("جارٍ إعادة البناء…", "Rebuilding…"));
  try {
    await del(`${PROXY}/api/session`).catch(() => {});
    state.session = null;
    state.sessionEtag = null;
    await ensureSessionRunning();
    renderStatusCard();
    checkRebuildNeeded();
    logEvt(S("أُعيد بناء جلسة Forge بالإعدادات الجديدة.", "Rebuilt Forge session cleanly."), "ok");
    toast(S("أُعيد بناء الجلسة وتطبيق الإعدادات الجديدة ✓", "Session rebuilt & applied ✓"), "ok");
  } catch (err) {
    toast(err.message, "error", 9000);
    logEvt(err.message, "bad");
  } finally {
    setBusy(ui.btnRebuild, false);
  }
}

async function saveDefaultsToForge() {
  setBusy(ui.saveDefaults, true, S("جارٍ الحفظ…", "Saving…"));
  try {
    const cur = (await loadForgeSettings()) || {};
    const payload = {
      ...cur,
      model_id: ui.model.value || cur.model_id || settings.model_id || null,
      input_mode: "client",
      compute_device_id: Number(settings.compute_device_id) || 0,
      extra_frame_sec: Number(settings.extra_frame_sec) || 0.5,
      input_gain: Number(settings.input_gain) || 1.0,
      output_gain: Number(settings.output_gain) ?? 1.0,
      noise_gate: Number(settings.noise_gate) ?? -35,
      enable_high_pass_filter: Boolean(settings.enable_high_pass_filter),
      high_pass_filter_cutoff: Number(settings.high_pass_filter_cutoff) || 100,
      enable_low_pass_filter: Boolean(settings.enable_low_pass_filter),
      low_pass_filter_cutoff: Number(settings.low_pass_filter_cutoff) || 12000,
    };
    const headers = { "Content-Type": "application/json" };
    if (state.forgeSettingsEtag) headers["If-Match"] = state.forgeSettingsEtag;
    const res = await forgeFetch("/api/settings", { method: "PUT", headers, body: JSON.stringify(payload) });
    if (!res.ok) {
      const b = await res.json().catch(() => ({}));
      throw new Error(b.message || `PUT /api/settings → ${res.status}`);
    }
    state.forgeSettingsEtag = res.headers.get("etag") || state.forgeSettingsEtag;
    toast(S("حُفظت الإعدادات الافتراضية في Forge ✓", "Saved Forge defaults ✓"), "ok");
    logEvt(S("حُفظت الإعدادات في Forge (settings/vc_conf.json).", "Saved defaults to Forge settings."), "ok");
  } catch (err) {
    toast(err.message, "error", 9000);
  } finally {
    setBusy(ui.saveDefaults, false);
  }
}

/* ------------------------------ توصيل أشرطة التحديد وعناصر الواجهة ------------------------------ */

function setSliderValue(key, raw) {
  const p = LIVE_SLIDERS.find((x) => x.key === key);
  if (!p) return;
  let v = clamp(Number(raw), p.min, p.max);
  if (!Number.isFinite(v)) v = p.def;
  v = Number((Math.round(v / p.step) * p.step).toFixed(4));
  settings[key] = v;
  const refs = ui.sliders[key];
  if (refs) {
    refs.slider.value = String(v);
    refs.num.value = String(v);
    refs.val.textContent = p.fmt(v);
  }
}

function wireControls() {
  for (const p of LIVE_SLIDERS) {
    const slider = qs(`#fs-${p.id}`);
    const num = qs(`#fs-${p.id}-num`);
    const val = qs(`#fs-${p.id}-val`);
    if (!slider || !num || !val) continue;
    ui.sliders[p.key] = { slider, num, val };
    const apply = (raw, from) => {
      let v = clamp(Number(raw), p.min, p.max);
      if (!Number.isFinite(v)) v = p.def;
      v = Number((Math.round(v / p.step) * p.step).toFixed(4));
      if (p.key === "high_pass_filter_cutoff" && v >= settings.low_pass_filter_cutoff) {
        v = Math.max(p.min, settings.low_pass_filter_cutoff - 100);
      }
      if (p.key === "low_pass_filter_cutoff" && v <= settings.high_pass_filter_cutoff) {
        v = Math.min(p.max, settings.high_pass_filter_cutoff + 100);
      }
      settings[p.key] = v;
      if (from !== "slider") slider.value = String(v);
      if (from !== "num") num.value = String(v);
      val.textContent = p.fmt(v);
      if (p.key === "input_gain" && state.inGain && state.audioCtx) {
        state.inGain.gain.setTargetAtTime(clamp(v, 0.05, 5.0), state.audioCtx.currentTime, 0.01);
      }
      persistSettings();
      if (from === "slider") scheduleLiveSync();
      else pushLiveSession();
    };
    slider.addEventListener("input", () => apply(slider.value, "slider"));
    slider.addEventListener("change", () => apply(slider.value, "slider-done"));
    num.addEventListener("change", () => apply(num.value, "num"));
  }

  ui.volume.addEventListener("input", () => {
    settings.output_gain = Number(ui.volume.value);
    ui.volumeVal.textContent = `${Math.round(settings.output_gain * 100)}%`;
    if (state.outGain && state.audioCtx) {
      const target = (state.abHold || state.abToggle) ? 0 : settings.output_gain;
      state.outGain.gain.setTargetAtTime(target, state.audioCtx.currentTime, 0.01);
    }
    if (settings.output_gain > 0.001) {
      state.zeroVolWarned = false;
      renderPlaybackAlert();
    }
    persistSettings();
    scheduleLiveSync();
  });

  ui.f0.value = settings.pitch_estimator;
  ui.f0.addEventListener("change", () => {
    settings.pitch_estimator = ui.f0.value;
    persistSettings();
    if (checkRebuildNeeded()) toast(S("تم تغيير مستخرج النغمة — اضغط «إعادة بناء الجلسة» أو أعد البدء.", "Pitch estimator changed — rebuild session to apply."), "info");
  });

  ui.model.addEventListener("change", () => {
    settings.model_id = ui.model.value;
    persistSettings();
    if (checkRebuildNeeded()) toast(S("تم تغيير النموذج — اضغط «إعادة بناء الجلسة» لتفعيله.", "Model changed — rebuild session to apply."), "info");
  });

  ui.compute.addEventListener("change", () => {
    settings.compute_device_id = Number(ui.compute.value) || 0;
    persistSettings();
    checkRebuildNeeded();
  });

  ui.chunkSec.value = String(settings.chunk_sec);
  ui.chunkSec.addEventListener("change", () => {
    settings.chunk_sec = Number(ui.chunkSec.value) || 0.5;
    persistSettings();
    checkRebuildNeeded();
  });

  ui.extraSec.value = String(settings.extra_frame_sec);
  ui.extraSec.addEventListener("change", () => {
    settings.extra_frame_sec = Number(ui.extraSec.value) || 0.5;
    persistSettings();
    checkRebuildNeeded();
  });

  ui.hpfEn.addEventListener("change", () => { settings.enable_high_pass_filter = ui.hpfEn.checked; persistSettings(); pushLiveSession(); });
  ui.lpfEn.addEventListener("change", () => { settings.enable_low_pass_filter = ui.lpfEn.checked; persistSettings(); pushLiveSession(); });
  ui.passThrough.addEventListener("change", () => { settings.pass_through = ui.passThrough.checked; persistSettings(); pushLiveSession(); });

  ui.aec.addEventListener("change", () => {
    settings.aec = ui.aec.checked;
    persistSettings();
    if (state.running) toast(S("يُطبَّق تغيير عزل الصدى عند إعادة بدء البث.", "AEC change applies when restarting stream."), "info");
  });

  if (ui.ns) {
    ui.ns.addEventListener("change", () => {
      settings.browserNs = ui.ns.checked;
      persistSettings();
      if (state.running) toast(S("يُطبَّق تغيير كبت الضوضاء عند إعادة بدء البث.", "Noise suppression change applies on stream restart."), "info");
    });
  }

  ui.monitor.addEventListener("change", () => {
    settings.monitor = ui.monitor.checked;
    persistSettings();
    if (state.monGain && state.audioCtx) {
      state.monGain.gain.setTargetAtTime((state.abHold || state.abToggle || settings.monitor) ? 1.0 : 0.0, state.audioCtx.currentTime, 0.01);
    }
    if (settings.monitor) toast(S("سماع الدخل مفعّل — يُنصح بسماعات رأس.", "Input monitoring enabled — headphones recommended."), "info");
  });

  ui.pttMode.checked = settings.pttMode;
  ui.pttMode.addEventListener("change", () => {
    settings.pttMode = ui.pttMode.checked;
    persistSettings();
    if (state.running) setMuted(settings.pttMode && !state.pttHold);
  });

  ui.autoReconnect.checked = settings.autoReconnect;
  ui.autoReconnect.addEventListener("change", () => {
    settings.autoReconnect = ui.autoReconnect.checked;
    persistSettings();
  });

  ui.presetBest.addEventListener("click", () => {
    const rec = {
      pitch_shift: 0, index_ratio: 0.88, input_gain: 1.8, output_gain: 1.8,
      noise_gate: -52, high_pass_filter_cutoff: 100, low_pass_filter_cutoff: 12000,
    };
    Object.entries(rec).forEach(([k, v]) => {
      if (k === "output_gain") {
        settings.output_gain = v;
        ui.volume.value = String(v);
        ui.volumeVal.textContent = `${Math.round(v * 100)}%`;
        if (state.outGain && state.audioCtx && !state.abHold && !state.abToggle) {
          state.outGain.gain.setTargetAtTime(v, state.audioCtx.currentTime, 0.01);
        }
      } else {
        setSliderValue(k, v);
      }
    });
    settings.enable_high_pass_filter = true; ui.hpfEn.checked = true;
    settings.enable_low_pass_filter = true; ui.lpfEn.checked = true;
    persistSettings();
    pushLiveSession();
    toast(S("طُبِّق الإعداد الموصى به للعراقي ✓", "Applied recommended Iraqi preset ✓"), "ok");
  });

  ui.presetNeutral.addEventListener("click", () => {
    setSliderValue("pitch_shift", 0);
    setSliderValue("index_ratio", 0.0);
    setSliderValue("input_gain", 1.0);
    setSliderValue("noise_gate", -45);
    persistSettings();
    pushLiveSession();
    toast(S("طُبِّق الإعداد المحايد ✓", "Applied neutral preset ✓"), "info");
  });

  ui.saveDefaults.addEventListener("click", saveDefaultsToForge);
  ui.btnRebuild.addEventListener("click", rebuildForgeSession);
  ui.btnStart.addEventListener("click", () => (state.running ? stopStream() : startStream()));
  ui.btnTest.addEventListener("click", testSpeaker);
  ui.muteBtn.addEventListener("click", () => setMuted(!state.muted));
  ui.recBtn.addEventListener("click", toggleRecording);

  ui.pttBtn.addEventListener("pointerdown", () => setPttHold(true));
  ui.pttBtn.addEventListener("pointerup", () => setPttHold(false));
  ui.pttBtn.addEventListener("pointercancel", () => setPttHold(false));

  ui.abBtn.addEventListener("click", () => {
    state.abToggle = !state.abToggle;
    applyAbGain();
  });

  ui.outSelect.addEventListener("change", () => attachOutputSink());
}

function wireDeviceSelectors() {
  if (!navigator.mediaDevices?.enumerateDevices) return null;
  const refresh = async () => {
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      fillDeviceSelect(ui.micSelect, devices.filter((d) => d.kind === "audioinput"), S("ميكروفون", "Mic"));
      fillDeviceSelect(ui.outSelect, devices.filter((d) => d.kind === "audiooutput"), S("مخرج", "Output"));
    } catch { /* ignore */ }
  };
  refresh();
  navigator.mediaDevices.addEventListener?.("devicechange", refresh);
  return () => navigator.mediaDevices.removeEventListener?.("devicechange", refresh);
}

function fillDeviceSelect(select, list, label) {
  const current = select.value;
  clear(select);
  select.append(el("option", { value: "" }, [S("الافتراضي للنظام", "System default")]));
  for (const d of list) {
    select.append(el("option", { value: d.deviceId }, [d.label || `${label} ${(d.deviceId || "").slice(0, 8)}`]));
  }
  if (current && [...select.options].some((o) => o.value === current)) select.value = current;
}

async function attachOutputSink() {
  if (!state.audioCtx || typeof state.audioCtx.setSinkId !== "function") return;
  try {
    await state.audioCtx.setSinkId(ui.outSelect.value || "");
    state.sinkFailed = false;
  } catch (err) {
    state.sinkFailed = true;
    renderPlaybackAlert();
    logEvt(`setSinkId fallback: ${err.message}`, "warn");
  }
}

/* ------------------------------ أزرار الأداء الحي ------------------------------ */

function setMuted(muted) {
  state.muted = Boolean(muted);
  ui.muteBtn.setAttribute("aria-pressed", state.muted ? "true" : "false");
  ui.muteBtn.classList.toggle("danger", state.muted);
  ui.muteBtn.replaceChildren(
    icon(state.muted ? "micOff" : "mic", 14),
    document.createTextNode(state.muted ? ` ${S("إلغاء الكتم", "Unmute")}` : ` ${S("كتم الميكروفون", "Mute mic")}`),
  );
  logEvt(state.muted ? S("كُتم الميكروفون", "Mic muted") : S("أُلغي الكتم", "Mic unmuted"), state.muted ? "warn" : "ok");
}

function setPttHold(hold) {
  state.pttHold = hold;
  ui.pttBtn.setAttribute("aria-pressed", hold ? "true" : "false");
  ui.pttBtn.classList.toggle("success", hold);
}

function applyAbGain() {
  const hearOriginal = state.abHold || state.abToggle;
  ui.abBtn.setAttribute("aria-pressed", hearOriginal ? "true" : "false");
  ui.abBtn.classList.toggle("primary", hearOriginal);
  ui.abBtn.textContent = hearOriginal
    ? S("الأصلي نشط (اضغط للعودة للمحوّل)", "Original active (click for converted)")
    : S("قارن الأصلي ⇄ المحوّل", "A/B Original ⇄ Converted");
  if (state.audioCtx && state.outGain && state.monGain) {
    const t = state.audioCtx.currentTime;
    state.outGain.gain.setTargetAtTime(hearOriginal ? 0 : settings.output_gain, t, 0.01);
    state.monGain.gain.setTargetAtTime((hearOriginal || settings.monitor) ? 1 : 0, t, 0.01);
  }
}

/* ------------------------------ تسجيل WAV ستيريو + اختبار المكبر ------------------------------ */

function toggleRecording() {
  if (!state.running && !state.recording) {
    toast(S("ابدأ البث أولًا ثم سجّل الجلسة.", "Start streaming before recording."), "warn");
    return;
  }
  if (!state.recording) {
    const inSr = state.audioCtx?.sampleRate || DEFAULT_SR;
    const outSr = state.session?.output_sample_rate || inSr;
    state.recorder = new WavRecorder();
    state.recorder.addTrack("wet", outSr);
    state.recorder.addTrack("dry", inSr);
    state.recording = true;
    ui.recBtn.setAttribute("aria-pressed", "true");
    ui.recBtn.classList.add("danger");
    ui.recBtn.replaceChildren(icon("stop", 14), ` ${S("إيقاف التسجيل وحفظ WAV", "Stop & save WAV")}`);
    logEvt(S("بدأ تسجيل الجلسة (WAV ستيريو: محوّل + أصلي).", "Session WAV recording started."), "ok");
  } else {
    state.recording = false;
    ui.recBtn.setAttribute("aria-pressed", "false");
    ui.recBtn.classList.remove("danger");
    ui.recBtn.replaceChildren(icon("wave", 14), ` ${S("تسجيل الجلسة (WAV)", "Record session (WAV)")}`);
    const blob = state.recorder?.finish();
    state.recorder = null;
    if (!blob) {
      toast(S("التسجيل فارغ — تكلّم أثناء التسجيل أولًا.", "Recording empty — speak while recording."), "warn");
      return;
    }
    if (state.recUrl) URL.revokeObjectURL(state.recUrl);
    state.recUrl = URL.createObjectURL(blob);
    clear(ui.recBox);
    ui.recBox.classList.remove("hidden");
    ui.recBox.append(el("div", { class: "notice ok" }, [
      icon("check", 16),
      el("div", { class: "stack tight", style: "width:100%" }, [
        el("div", { class: "small bold" }, [S("تسجيل الجلسة جاهز (WAV ستيريو)", "Session recording ready (stereo WAV)")]),
        el("audio", { controls: true, src: state.recUrl, style: "width:100%" }),
        el("a", { class: "btn sm primary", href: state.recUrl, download: `forgestream_${Date.now()}.wav` }, [
          icon("download", 14), ` ${S("تنزيل ملف WAV", "Download WAV")}`,
        ]),
      ]),
    ]));
    logEvt(S("حُفظ تسجيل WAV ستيريو بنجاح.", "Saved stereo WAV recording."), "ok");
  }
}

function makeLimiter(ctx) {
  const limiter = ctx.createDynamicsCompressor();
  limiter.threshold.value = -1.5;
  limiter.knee.value = 6;
  limiter.ratio.value = 12;
  limiter.attack.value = 0.003;
  limiter.release.value = 0.15;
  return limiter;
}

function playTestTone(ctx, dest) {
  const sr = ctx.sampleRate;
  const dur = 0.5;
  const n = Math.round(sr * dur);
  const buf = ctx.createBuffer(1, n, sr);
  const data = buf.getChannelData(0);
  for (let i = 0; i < n; i += 1) {
    const t = i / sr;
    const env = Math.min(1, t / 0.03) * Math.max(0, 1 - Math.max(0, t - (dur - 0.05)) / 0.05);
    data[i] = 0.35 * Math.sin(2 * Math.PI * 440 * t) * env;
  }
  const src = ctx.createBufferSource();
  src.buffer = buf;
  src.connect(dest);
  src.start();
}

async function testSpeaker() {
  if (state.audioCtx && state.outGain) {
    if (state.audioCtx.state === "suspended") await state.audioCtx.resume().catch(() => {});
    if (state.audioCtx.state === "running") {
      playTestTone(state.audioCtx, state.outGain);
      toast(S("تعمل نغمة الاختبار عبر نفس مسار الخرج ✓", "Test tone playing through output chain ✓"), "info");
      return;
    }
  }
  const ctx = new (window.AudioContext || window.webkitAudioContext)();
  if (ctx.state === "suspended") await ctx.resume().catch(() => {});
  const g = ctx.createGain();
  g.gain.value = 0.9;
  const lim = makeLimiter(ctx);
  g.connect(lim);
  lim.connect(ctx.destination);
  playTestTone(ctx, g);
  setTimeout(() => ctx.close().catch(() => {}), 1500);
  toast(S("تعمل نغمة الاختبار 440Hz ✓", "Playing 440Hz test tone ✓"), "info");
}

function renderPlaybackAlert() {
  const box = ui.playbackAlert;
  if (!box) return;
  clear(box);
  const issues = [];
  if (state.audioCtx?.state === "suspended") issues.push(S("سياق الصوت معلّق — اضغط زر «تفعيل الصوت»", "Audio context suspended — click Enable Audio"));
  if (settings.output_gain <= 0.001) issues.push(S("حجم الخرج = 0 — ارفعه من المعاملات", "Output gain is 0 — raise slider"));
  if (!issues.length) { box.classList.add("hidden"); return; }
  box.classList.remove("hidden");
  box.append(el("div", { class: "notice warn" }, [
    icon("alert", 16),
    el("div", {}, [
      ...issues.map((t) => el("div", { class: "small" }, [t])),
      state.audioCtx?.state === "suspended"
        ? el("button", {
          class: "btn sm primary mt-2", type: "button",
          onclick: async () => {
            await state.audioCtx.resume().catch(() => {});
            renderPlaybackAlert();
          },
        }, [icon("speaker", 14), ` ${S("تفعيل الصوت", "Enable audio")}`])
        : null,
    ]),
  ]));
}

/* ------------------------------ AudioWorklet & البث ------------------------------ */

const WORKLET_SRC = `
class ForgeCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this._buf = [];
    this._samples = 0;
  }
  process(inputs) {
    const ch = inputs[0]?.[0];
    if (ch) {
      this._buf.push(new Float32Array(ch));
      this._samples += ch.length;
      if (this._samples >= 4096) {
        const merged = new Float32Array(this._samples);
        let o = 0;
        for (const a of this._buf) { merged.set(a, o); o += a.length; }
        this._buf = [];
        this._samples = 0;
        this.port.postMessage(merged.buffer, [merged.buffer]);
      }
    }
    return true;
  }
}
registerProcessor("forge-capture", ForgeCapture);
`;

function showStreamError(msg) {
  if (!ui.errorBanner) return;
  clear(ui.errorBanner);
  ui.errorBanner.classList.remove("hidden");
  ui.errorBanner.append(el("div", { class: "notice bad" }, [
    icon("alert", 16),
    el("span", { class: "small" }, [msg || S("تعذّر بدء البث عبر Forge.", "Could not start Forge stream.")]),
  ]));
}

function clearStreamError() {
  if (!ui.errorBanner) return;
  clear(ui.errorBanner);
  ui.errorBanner.classList.add("hidden");
}

async function ensureSessionRunning() {
  await loadSession();
  if (state.session?.status === "running") {
    if (!checkRebuildNeeded()) return true;
    await del(`${PROXY}/api/session`).catch(() => {});
    state.session = null;
    state.sessionEtag = null;
  }
  const payload = buildSnapshotPayload();
  if (!payload.model_id) {
    throw new Error(S("لا يوجد نموذج مستورد في Forge — افتح /vcforge واضغط «إعداد ودمج وتشغيل الكل».", "No model in Forge catalog — run setup in /vcforge first."));
  }

  for (let attempt = 0; attempt < 2; attempt += 1) {
    await loadSession();
    const headers = { "Content-Type": "application/json" };
    if (state.sessionEtag) headers["If-Match"] = state.sessionEtag;
    const res = await forgeFetch("/api/session", { method: "PUT", headers, body: JSON.stringify(payload) });
    if (res.status !== 202 && res.status !== 200) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.message || err.detail || `PUT /api/session → ${res.status}`);
    }
    state.sessionEtag = res.headers.get("etag") || state.sessionEtag;
    let lastErr = null;
    for (let i = 0; i < 60; i += 1) {
      await new Promise((r) => setTimeout(r, 750));
      await loadSession();
      if (state.session?.status === "running") return true;
      if (state.session?.last_error) {
        lastErr = state.session.last_error.message || "Forge session startup error";
        break;
      }
      if (state.session?.status === "stopped" && i > 1) break;
    }
    if (attempt === 0 && lastErr) {
      await del(`${PROXY}/api/session`).catch(() => {});
      state.session = null;
      state.sessionEtag = null;
      await new Promise((r) => setTimeout(r, 350));
      continue;
    }
    if (lastErr) throw new Error(lastErr);
  }
  throw new Error(S("الجلسة لم تصبح جاهزة خلال المهلة.", "Forge session did not become ready in time."));
}

function wsUrl(path) {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const token = encodeSafe(getToken() || "");
  return `${proto}://${location.host}${path}?token=${token}`;
}

async function startStream() {
  if (state.running || state.phase === "connecting") return;
  clearStreamError();
  if (!navigator.mediaDevices?.getUserMedia) {
    const msg = S("الوصول للميكروفون يتطلب اتصالًا آمنًا (HTTPS أو localhost).", "Microphone capture requires a secure context (HTTPS or localhost).");
    showStreamError(msg);
    toast(msg, "error", 9000);
    return;
  }
  state.phase = "connecting";
  renderPhaseUI();
  setBusy(ui.btnStart, true, S("جارٍ الاتصال…", "Connecting…"));
  setUnloadGuard(S("بث لحظي نشط عبر Forge — المغادرة ستقطع البث", "Live Forge stream active"));

  try {
    const unit = await get("/vcforge/status");
    state.forgeUp = Boolean(unit.forge?.running);
    if (!state.forgeUp) {
      throw new Error(S("خادم Forge غير مشغّل — شغّله من /vcforge أولًا.", "Forge server is stopped — start it on /vcforge first."));
    }
    await loadModels();
    renderModelsSelect();
    await ensureSessionRunning();
    renderStatusCard();
    checkRebuildNeeded();

    const sr = state.session?.input_sample_rate || DEFAULT_SR;
    const audioConstraints = {
      channelCount: 1,
      echoCancellation: settings.aec,
      noiseSuppression: settings.browserNs,
      autoGainControl: false,
    };
    if (ui.micSelect.value) audioConstraints.deviceId = { exact: ui.micSelect.value };

    state.mediaStream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraints });
    state.audioCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: sr });
    if (state.audioCtx.state === "suspended") await state.audioCtx.resume().catch(() => {});

    state.workletUrl = URL.createObjectURL(new Blob([WORKLET_SRC], { type: "application/javascript" }));
    await state.audioCtx.audioWorklet.addModule(state.workletUrl);
    URL.revokeObjectURL(state.workletUrl);
    state.workletUrl = null;

    state.sourceNode = state.audioCtx.createMediaStreamSource(state.mediaStream);
    state.workletNode = new AudioWorkletNode(state.audioCtx, "forge-capture");
    state.analyserIn = state.audioCtx.createAnalyser();
    state.analyserIn.fftSize = 1024;
    state.analyserOut = state.audioCtx.createAnalyser();
    state.analyserOut.fftSize = 1024;

    state.inGain = state.audioCtx.createGain();
    state.inGain.gain.value = clamp(Number(settings.input_gain) || 1.0, 0.05, 5.0);
    state.outGain = state.audioCtx.createGain();
    state.outGain.gain.value = (state.abHold || state.abToggle) ? 0 : settings.output_gain;
    state.monGain = state.audioCtx.createGain();
    state.monGain.gain.value = (state.abHold || state.abToggle || settings.monitor) ? 1 : 0;
    state.limiter = makeLimiter(state.audioCtx);

    /* ربط كسب الدخل قبل المحلّل والـ Worklet + مسار الخرج المحوّل إلى السماعة فعليًا */
    state.sourceNode.connect(state.inGain);
    state.inGain.connect(state.analyserIn);
    state.inGain.connect(state.workletNode);
    state.sourceNode.connect(state.monGain);
    state.monGain.connect(state.limiter);
    state.outGain.connect(state.analyserOut);
    state.analyserOut.connect(state.limiter);
    state.limiter.connect(state.audioCtx.destination);
    await attachOutputSink();

    /* تصفير مبدئي لقناة worklet مع sink صامت كي يستمر AudioWorklet بالعمل */
    const silent = state.audioCtx.createGain();
    silent.gain.value = 0;
    state.workletNode.connect(silent);
    silent.connect(state.audioCtx.destination);

    state.jitter = new JitterAdaptor({ blockSec: Number(settings.chunk_sec) || 0.5, prerollBlocks: 2 });
    await openAudioWS();
    openStatusWS();

    state.running = true;
    state.phase = "streaming";
    state.stats = {
      sentFrames: 0, recvFrames: 0, sentBytes: 0, recvBytes: 0,
      startedAt: Date.now(), lastBytesAt: Date.now(),
      lastSentBytes: 0, lastRecvBytes: 0, rateIn: 0, rateOut: 0, underruns: 0,
    };
    if (settings.pttMode && !state.pttHold) setMuted(true);

    startVisuals();
    bindKeyboard();
    if (state.statsTimer) clearInterval(state.statsTimer);
    state.statsTimer = setInterval(refreshLiveStats, STATS_EVERY_MS);

    renderPhaseUI();
    renderStatusCard();
    renderPlaybackAlert();
    logEvt(S("بدأ البث اللحظي عبر Forge بنجاح.", "Forge realtime stream started."), "ok");
    toast(S("بدأ البث اللحظي عبر Forge — تكلّم الآن 🎤", "Forge stream active — speak now 🎤"), "ok");
  } catch (err) {
    state.phase = "error";
    setUnloadGuard("");
    renderPhaseUI();
    showStreamError(err.message);
    logEvt(err.message, "bad");
    toast(err.message, "error", 9000);
    await teardownAudio();
  } finally {
    setBusy(ui.btnStart, false);
  }
}

function openAudioWS() {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(wsUrl("/api/vcforge/ws"));
    ws.binaryType = "arraybuffer";
    state.ws = ws;
    const timer = setTimeout(() => {
      try { ws.close(); } catch { /* ignore */ }
      reject(new Error(S("انتهت مهلة اتصال WebSocket البث.", "Audio WebSocket timed out.")));
    }, 10000);

    ws.onopen = () => {
      clearTimeout(timer);
      state.reconnectAttempt = 0;
      state.workletNode.port.onmessage = (ev) => {
        const f32 = new Float32Array(ev.data);
        if (state.recording && state.recorder) state.recorder.push("dry", f32);
        const allowSend = ws.readyState === 1 && !state.muted && (!settings.pttMode || state.pttHold);
        if (allowSend) {
          state.pendingChunkTimes.push(performance.now());
          if (state.pendingChunkTimes.length > 64) state.pendingChunkTimes.shift();
          ws.send(ev.data);
          state.stats.sentFrames += 1;
          state.stats.sentBytes += ev.data.byteLength;
        }
      };
      resolve();
    };

    ws.onmessage = (ev) => {
      if (typeof ev.data === "string") {
        try {
          const msg = JSON.parse(ev.data);
          if (msg.type === "error") logEvt(msg.message || "Forge error", "bad");
        } catch { /* ignore */ }
        return;
      }
      const f32 = new Float32Array(ev.data);
      const sentAt = state.pendingChunkTimes.pop();
      state.pendingChunkTimes.length = 0;
      if (sentAt) {
        const rtt = performance.now() - sentAt;
        state.cliHist.push(rtt);
        state.quality.notePong(rtt);
      }
      state.stats.recvFrames += 1;
      state.stats.recvBytes += ev.data.byteLength;
      if (state.recording && state.recorder) state.recorder.push("wet", f32);
      playConvertedChunk(f32);
    };

    ws.onclose = (ev) => {
      if (state.running && settings.autoReconnect) {
        scheduleReconnect();
      } else if (!state.running && ev.code >= 4500) {
        logEvt(`WS ${ev.code}: ${ev.reason || ""}`, "warn");
      }
    };
  });
}

function openStatusWS() {
  try {
    const ws = new WebSocket(wsUrl("/api/vcforge/ws/status"));
    state.statusWs = ws;
    ws.onmessage = (ev) => {
      if (typeof ev.data !== "string") return;
      try {
        const payload = JSON.parse(ev.data);
        state.telemetry = payload?.data || payload || {};
        const procMs = Number(
          state.telemetry.elapsedTime ?? state.telemetry.elapsed ?? state.telemetry.elapsed_ms ?? state.telemetry.process_ms,
        );
        if (Number.isFinite(procMs)) {
          const msVal = procMs < 10 ? procMs * 1000 : procMs;
          state.srvHist.push(msVal);
        }
      } catch { /* ignore */ }
    };
    ws.onclose = () => { state.statusWs = null; };
  } catch { /* optional telemetry */ }
}

function scheduleReconnect() {
  if (state.reconnectTimer || !state.running) return;
  state.reconnectAttempt += 1;
  state.reconnects += 1;
  const delay = Math.min(RECONNECT_MAX_MS, RECONNECT_MIN_MS * (2 ** (state.reconnectAttempt - 1)));
  logEvt(S(`انقطع الاتصال — إعادة المحاولة بعد ${Math.round(delay)}ms`, `Disconnected — retrying in ${Math.round(delay)}ms`), "warn");
  state.reconnectTimer = setTimeout(async () => {
    state.reconnectTimer = null;
    if (!state.running) return;
    try {
      await openAudioWS();
      logEvt(S("أُعيد اتصال WebSocket بنجاح ✓", "WebSocket reconnected ✓"), "ok");
    } catch {
      scheduleReconnect();
    }
  }, delay);
}

let smoothMakeupGain = 1.0;

function shapeOutputChunk(raw, sr, needsFadeIn) {
  const out = new Float32Array(raw.length);
  let sum = 0;
  for (let i = 0; i < raw.length; i += 1) sum += raw[i] * raw[i];
  const rms = Math.sqrt(sum / Math.max(1, raw.length));
  /* رفع تلقائي لطيف عند انخفاض مستوى خام Forge (يحافظ على الصمت دون تضخيم الضوضاء) */
  if (rms > 0.008) {
    const targetGain = clamp(0.14 / rms, 1.0, 2.6);
    smoothMakeupGain = 0.65 * smoothMakeupGain + 0.35 * targetGain;
  } else {
    smoothMakeupGain = 0.85 * smoothMakeupGain + 0.15 * 1.0;
  }
  const g = smoothMakeupGain;
  const fadeSamples = needsFadeIn ? Math.min(raw.length, Math.round(sr * 0.005)) : 0;
  for (let i = 0; i < raw.length; i += 1) {
    let s = raw[i] * g;
    if (s > 0.85 || s < -0.85) s = Math.tanh(s);
    if (i < fadeSamples) s *= i / fadeSamples;
    out[i] = s;
  }
  return out;
}

function playConvertedChunk(f32) {
  if (!state.audioCtx || !state.outGain || !f32.length) return;
  const sr = state.session?.output_sample_rate || state.audioCtx.sampleRate;
  state.jitter?.noteArrival(performance.now());
  playQueue.push({ data: f32, sr });
  if (playQueue.length > 16) playQueue.splice(0, playQueue.length - 16);

  const now = state.audioCtx.currentTime;
  while (playQueue.length) {
    const { data, sr: chunkSr } = playQueue.shift();
    const chunkDur = data.length / chunkSr;
    let needsFadeIn = false;

    if (!playing) {
      playing = true;
      const initLead = Math.min(0.85, Math.max(0.28, chunkDur * 0.90));
      nextPlayTime = now + initLead;
      needsFadeIn = true;
    } else if (nextPlayTime < state.audioCtx.currentTime + 0.004) {
      state.stats.underruns += 1;
      const grew = state.jitter?.noteUnderrun();
      const extraBlocks = Math.min(3, Math.max(0, (state.jitter?.prerollBlocks || 2) - 2));
      const recoverLead = Math.min(0.85, Math.max(0.24, chunkDur * (0.55 + 0.15 * extraBlocks)));
      nextPlayTime = state.audioCtx.currentTime + recoverLead;
      needsFadeIn = true;
      if (grew) {
        logEvt(S(`وسّع مخزن امتصاص التذبذب إلى ${grew} كتل لمنع التقطع.`, `Expanded jitter buffer to ${grew} blocks to prevent chopping.`), "warn");
      }
    }

    const ahead = nextPlayTime - state.audioCtx.currentTime;
    state.jitter?.noteScheduled(ahead);
    const shaped = shapeOutputChunk(data, chunkSr, needsFadeIn);
    const buf = state.audioCtx.createBuffer(1, shaped.length, chunkSr);
    buf.copyToChannel(shaped, 0);
    const src = state.audioCtx.createBufferSource();
    src.buffer = buf;
    if (ahead > Math.max(1.2, 2.4 * chunkDur)) {
      src.playbackRate.value = 1.005;
    } else if (state.jitter && state.jitter.driftCorr !== 1) {
      src.playbackRate.value = clamp(state.jitter.driftCorr, 0.995, 1.005);
    }
    src.connect(state.outGain);
    src.start(nextPlayTime);
    nextPlayTime += chunkDur / src.playbackRate.value;
  }
}

async function stopStream() {
  state.running = false;
  state.phase = "idle";
  setUnloadGuard("");
  unbindKeyboard();
  if (state.reconnectTimer) { clearTimeout(state.reconnectTimer); state.reconnectTimer = null; }
  if (state.statsTimer) { clearInterval(state.statsTimer); state.statsTimer = null; }
  if (state.recording) toggleRecording();
  try { state.ws?.close(1000, "client-stop"); } catch { /* ignore */ }
  try { state.statusWs?.close(1000, "client-stop"); } catch { /* ignore */ }
  state.ws = null;
  state.statusWs = null;
  stopVisuals();
  await teardownAudio();
  playQueue = [];
  playing = false;
  nextPlayTime = 0;
  smoothMakeupGain = 1.0;
  renderPhaseUI();
  renderStatusCard();
  logEvt(S("توقف البث اللحظي.", "Forge stream stopped."), "info");
}

async function teardownAudio() {
  try { state.workletNode?.disconnect(); } catch { /* ignore */ }
  try { state.inGain?.disconnect(); } catch { /* ignore */ }
  try { state.sourceNode?.disconnect(); } catch { /* ignore */ }
  try { state.mediaStream?.getTracks().forEach((t) => t.stop()); } catch { /* ignore */ }
  try { await state.audioCtx?.close(); } catch { /* ignore */ }
  state.workletNode = null; state.sourceNode = null; state.mediaStream = null;
  state.analyserIn = null; state.analyserOut = null;
  state.inGain = null; state.outGain = null; state.monGain = null; state.limiter = null; state.audioCtx = null;
}

/* ------------------------------ المرئيات والمقاييس ------------------------------ */

function startVisuals() {
  state.scopeIn = new Scope(ui.waveIn, { color: "#5aa2e8" });
  state.scopeOut = new Scope(ui.waveOut, { color: "#34d399" });
  state.scopeIn.attach(state.analyserIn);
  state.scopeOut.attach(state.analyserOut);
  const specCtx = ui.specOut?.getContext("2d");
  const loop = () => {
    if (!state.running) return;
    state.scopeIn?.draw();
    state.scopeOut?.draw();
    updateDbMeter(state.analyserIn, "fs-meter-in");
    updateDbMeter(state.analyserOut, "fs-meter-out");
    if (specCtx && state.scopeOut && ui.specOut) {
      const dpr = window.devicePixelRatio || 1;
      const w = ui.specOut.clientWidth || 300;
      const h = ui.specOut.clientHeight || 74;
      if (ui.specOut.width !== Math.round(w * dpr) || ui.specOut.height !== Math.round(h * dpr)) {
        ui.specOut.width = Math.round(w * dpr);
        ui.specOut.height = Math.round(h * dpr);
      }
      specCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
      specCtx.clearRect(0, 0, w, h);
      state.scopeOut.drawSpectrumInto(specCtx, w, h, dpr);
    }
    state.drawRaf = requestAnimationFrame(loop);
  };
  state.drawRaf = requestAnimationFrame(loop);
}

function stopVisuals() {
  if (state.drawRaf) cancelAnimationFrame(state.drawRaf);
  state.drawRaf = null;
}

const meterBuf = new Float32Array(1024);
function updateDbMeter(analyser, baseId) {
  if (!analyser) return;
  analyser.getFloatTimeDomainData(meterBuf);
  let sum = 0;
  for (let i = 0; i < meterBuf.length; i += 1) sum += meterBuf[i] * meterBuf[i];
  const rms = Math.sqrt(sum / meterBuf.length);
  const db = rms > 1e-6 ? 20 * Math.log10(rms) : -80;
  const pct = clamp(((db + 65) / 65) * 100, 0, 100);
  const fill = qs(`#${baseId}-fill`);
  const dbEl = qs(`#${baseId}-db`);
  if (fill) fill.style.width = `${pct.toFixed(1)}%`;
  if (dbEl) dbEl.textContent = db <= -75 ? "-inf dB" : `${db.toFixed(0)} dB`;
}

function refreshLiveStats() {
  const s = state.stats;
  const now = Date.now();
  const dt = Math.max(0.25, (now - s.lastBytesAt) / 1000);
  s.rateIn = (s.sentBytes - s.lastSentBytes) / dt;
  s.rateOut = (s.recvBytes - s.lastRecvBytes) / dt;
  s.lastBytesAt = now;
  s.lastSentBytes = s.sentBytes;
  s.lastRecvBytes = s.recvBytes;

  const setT = (id, v) => { const n = qs(`#${id}`); if (n) n.textContent = v; };
  setT("fs-frames-sent", String(s.sentFrames));
  setT("fs-frames-recv", String(s.recvFrames));
  setT("fs-uptime", s.startedAt ? fmtDur((now - s.startedAt) / 1000) : "—");
  setT("fs-bytes", `${fmtKbps(s.rateIn)} / ${fmtKbps(s.rateOut)}`);
  setT("fs-underruns", String(s.underruns));

  const procVal = state.srvHist.stats()?.avg;
  setT("fs-tele-proc", procVal != null ? fmtMs(procVal) : "—");

  const cliStats = state.cliHist.stats();
  setT("fs-cli-min", cliStats ? fmtMs(cliStats.min) : "—");
  setT("fs-cli-avg", cliStats ? fmtMs(cliStats.avg) : "—");
  setT("fs-cli-p95", cliStats ? fmtMs(cliStats.p95) : "—");
  setT("fs-srv-avg", procVal != null ? fmtMs(procVal) : "—");

  if (ui.sparkCli) drawSparkline(ui.sparkCli, state.cliHist.toArray(), { color: "#5aa2e8" });
  if (ui.sparkSrv) drawSparkline(ui.sparkSrv, state.srvHist.toArray(), { color: "#34d399" });

  const qIdx = state.quality.compute();
  const [qText, qCls] = QUALITY_LABELS[qIdx] || QUALITY_LABELS[1];
  ui.quality.className = `badge ${qCls} dot`;
  ui.quality.textContent = cliStats ? `${fmtMs(cliStats.avg)} · ${qText}` : qText;

  if (cliStats) {
    ui.verdict.className = `notice ${cliStats.p95 < 650 ? "ok" : "warn"}`;
    ui.verdict.textContent = cliStats.p95 < 650
      ? S(`الاستجابة مستقرة (p95 = ${fmtMs(cliStats.p95)}).`, `Latency stable (p95 = ${fmtMs(cliStats.p95)}).`)
      : S(`كمون مرتفع (p95 = ${fmtMs(cliStats.p95)}) — جرّب رفع chunk_sec أو استخدام fcpe.`, `High latency (p95 = ${fmtMs(cliStats.p95)}) — try larger chunk_sec or fcpe.`);
  }
}

/* ------------------------------ اختصارات لوحة المفاتيح ------------------------------ */

function isTyping(t) {
  return t instanceof HTMLInputElement || t instanceof HTMLTextAreaElement || t instanceof HTMLSelectElement;
}

function onKeyDown(ev) {
  if (isTyping(ev.target) || ev.repeat) return;
  if (ev.code === "Space" && settings.pttMode) { ev.preventDefault(); setPttHold(true); }
  else if (ev.key?.toLowerCase() === "m") { setMuted(!state.muted); }
  else if (ev.key?.toLowerCase() === "b") { state.abHold = true; applyAbGain(); }
}

function onKeyUp(ev) {
  if (ev.code === "Space" && settings.pttMode) { setPttHold(false); }
  else if (ev.key?.toLowerCase() === "b") { state.abHold = false; applyAbGain(); }
}

function onBlur() {
  state.pttHold = false;
  state.abHold = false;
  applyAbGain();
}

function bindKeyboard() {
  if (state.keyboardOn) return;
  state.keyboardOn = true;
  window.addEventListener("keydown", onKeyDown);
  window.addEventListener("keyup", onKeyUp);
  window.addEventListener("blur", onBlur);
}

function unbindKeyboard() {
  if (!state.keyboardOn) return;
  state.keyboardOn = false;
  window.removeEventListener("keydown", onKeyDown);
  window.removeEventListener("keyup", onKeyUp);
  window.removeEventListener("blur", onBlur);
}

/* ------------------------------ ملء القوائم والتحميل الأولي ------------------------------ */

function renderModelsSelect() {
  const cur = ui.model.value || settings.model_id || state.session?.snapshot?.model_id || state.forgeSettings?.model_id;
  clear(ui.model);
  if (!state.models.length) {
    ui.model.append(el("option", { value: "" }, [S("لا توجد نماذج في Forge", "No Forge models found")]));
    return;
  }
  for (const m of state.models) {
    ui.model.append(el("option", { value: m.id }, [`${m.name} (${Math.round((m.sample_rate || 40000) / 1000)}kHz)`]));
  }
  ui.model.value = (cur && state.models.some((m) => m.id === cur)) ? cur : state.models[0].id;
  settings.model_id = ui.model.value;
}

function renderComputeSelect() {
  clear(ui.compute);
  if (!state.computeDevices.length) {
    ui.compute.append(el("option", { value: "0" }, ["CPU (Default)"]));
    return;
  }
  for (const d of state.computeDevices) {
    const id = String(d.id ?? d.device_id ?? d.index ?? 0);
    const baseName = d.name || d.device_name || `Device ${id}`;
    const meta = [d.device_type, d.provider !== "cpu" ? d.provider : null].filter(Boolean).join(" · ");
    const vram = d.adapter_ram ? ` · ${(d.adapter_ram / (1024 ** 3)).toFixed(1)} GB` : "";
    const label = meta || vram ? `${baseName} [${meta}${vram}]` : baseName;
    ui.compute.append(el("option", { value: id }, [label]));
  }
  const preferredGpu = state.computeDevices.find(
    (d) => d.device_type === "GPU" || ["cuda", "tensorrt_rtx", "directml"].includes(d.provider),
  );
  let targetId = saved.compute_device_id !== undefined
    ? String(settings.compute_device_id)
    : String(
      state.session?.snapshot?.compute_device_id
      ?? state.forgeSettings?.compute_device_id
      ?? (preferredGpu ? preferredGpu.id : 0),
    );
  if ((targetId === "0" || targetId === "undefined") && preferredGpu && saved.compute_device_id === undefined) {
    targetId = String(preferredGpu.id);
  }
  if ([...ui.compute.options].some((o) => o.value === targetId)) {
    ui.compute.value = targetId;
    settings.compute_device_id = Number(targetId);
  }
}

function syncFromForgeIfClean() {
  const snap = state.session?.snapshot || state.forgeSettings;
  if (!snap) return;
  if (Object.keys(saved).length === 0) {
    if (snap.pitch_shift != null) setSliderValue("pitch_shift", snap.pitch_shift);
    if (snap.index_ratio != null) setSliderValue("index_ratio", snap.index_ratio);
    if (snap.input_gain != null) setSliderValue("input_gain", snap.input_gain);
    if (snap.noise_gate != null) setSliderValue("noise_gate", snap.noise_gate);
    if (snap.high_pass_filter_cutoff != null) setSliderValue("high_pass_filter_cutoff", snap.high_pass_filter_cutoff);
    if (snap.low_pass_filter_cutoff != null) setSliderValue("low_pass_filter_cutoff", snap.low_pass_filter_cutoff);
    if (snap.chunk_sec && CHUNK_SEC_CHOICES.includes(Number(snap.chunk_sec))) {
      settings.chunk_sec = Number(snap.chunk_sec);
      ui.chunkSec.value = String(settings.chunk_sec);
    }
    if (snap.extra_frame_sec && EXTRA_SEC_CHOICES.includes(Number(snap.extra_frame_sec))) {
      settings.extra_frame_sec = Number(snap.extra_frame_sec);
      ui.extraSec.value = String(settings.extra_frame_sec);
    }
    if (snap.pitch_estimator && F0_ESTIMATORS.includes(snap.pitch_estimator)) {
      settings.pitch_estimator = snap.pitch_estimator;
      ui.f0.value = snap.pitch_estimator;
    }
    if (snap.compute_device_id != null && [...ui.compute.options].some((o) => o.value === String(snap.compute_device_id))) {
      settings.compute_device_id = Number(snap.compute_device_id);
      ui.compute.value = String(snap.compute_device_id);
    }
  }
}

wireControls();
const offDev = wireDeviceSelectors();

async function syncForgeModelsFromServer(preferredModelId = null) {
  await Promise.allSettled([loadModels(), loadForgeSettings()]);
  if (preferredModelId && state.models.some((m) => m.id === preferredModelId)) {
    settings.model_id = preferredModelId;
    settings._hubSyncedAt = Date.now() / 1000;
    persistSettings();
  }
  renderModelsSelect();
  checkRebuildNeeded();
}

const fsModelRefresh = qs("#fs-model-refresh");
if (fsModelRefresh) {
  fsModelRefresh.addEventListener("click", async () => {
    setBusy(fsModelRefresh, true);
    try {
      await syncForgeModelsFromServer(null);
      toast(S("تم تحديث قائمة نماذج Forge.", "Forge models refreshed."), "ok");
    } finally {
      setBusy(fsModelRefresh, false);
    }
  });
}

const offModelsUpdated = bus.on("models.updated", async (evt) => {
  if (!state.forgeUp) return;
  await syncForgeModelsFromServer(evt?.forge_model_id || null);
  if (evt?.forge_model_id) {
    toast(S(`تم دمج النموذج "${evt.model_name || ""}" في Forge وتحديده.`, `Model "${evt.model_name || ""}" integrated & selected in Forge.`), "ok");
  }
});

try {
  const [unitRes, hubRes] = await Promise.allSettled([get("/vcforge/status"), get("/model-hub/status")]);
  const unit = unitRes.status === "fulfilled" ? unitRes.value : {};
  const hub = hubRes.status === "fulfilled" ? hubRes.value : null;
  state.forgeUp = Boolean(unit.forge?.running);
  if (state.forgeUp) {
    await Promise.allSettled([loadModels(), loadComputeDevices(), loadForgeSettings(), loadSession()]);
    if (hub?.forge_default_model_id && Number(hub.forge_activated_at || 0) > Number(settings._hubSyncedAt || 0)) {
      settings.model_id = hub.forge_default_model_id;
      settings._hubSyncedAt = Number(hub.forge_activated_at);
      persistSettings();
    }
    renderModelsSelect();
    renderComputeSelect();
    syncFromForgeIfClean();
  }
} catch { /* ignore */ }

renderPhaseUI();
renderStatusCard();
checkRebuildNeeded();

window.addEventListener("pagehide", () => {
  offModelsUpdated();
  offDev?.();
  stopStream();
}, { once: true });
