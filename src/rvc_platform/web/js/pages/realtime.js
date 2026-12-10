/* ============================================================
   realtime.js — صفحة البث اللحظي (نسخة مطوّرة بحثيًا 2025):
   مايكروفون → AudioWorklet (16kHz int16) → WebSocket → محرك RVC
   → PCM محوّل → تشغيل بمخزن امتصاص تذبذب + مرئيات لحظية.

   · مرئي Waveform/Spectrum حي (AnalyserNode + rAF واحد).
   · مخزن امتصاص تذبذب تكيفي (preroll يتوسع عند underruns)
     + تصحيح انزلاق playbackRate (نموذج NetEQ مبسّط).
   · مقيد خرج ناعم (soft limiter) يمنع القطع دون سحق الصوت.
   · إعادة اتصال تلقائية أسّية مع jitter + كشف اتصال ميت (pong).
   · مؤشر جودة اتصال EWMA + hysteresis (أنماط getStats).
   · دفع للكلام Push-to-Talk (Space/زر) + كتم M.
   · مقارنة A/B أصلي⇄محوّل (crossfade 20ms على GainNode).
   · تسجيل الجلسة WAV (قناة محوّل + قناة أصلية = ستيريو) يدويًا.
   · sparkline للكمون (عميل/خادم) + p50/p95 + ميزانية الكتلة.
   · عدادات بايت/معدل/underruns/مدة + سجل أحداث الجلسة.
   · اقتراح حجم كتلة تلقائي من p95 الخادم + حفظ الإعدادات.
   · فشل إذن الميكروفون يُخفَّض بأمان: إشعار خطأ + توست + سجل،
     وتبقى الصفحة كاملة الوظيفة بلا أي انهيار.
   ============================================================ */

import { S } from "../core/i18n.js";
import { initShell } from "../core/shell.js";
import {
  bus, get, post, del, openRealtimeWS, setUnloadGuard, f0MethodSelect, ENGINE_LABELS,
} from "../core/api.js";
import {
  el, icon, qs, clear, clamp, fmtNum, fmtMB, fmtMs,
  saveLocal, loadLocal, removeLocal, setBusy,
} from "../core/dom.js";
import { toast, confirmDialog, openModal } from "../core/ui.js";
import { drawSparkline } from "../core/charts.js";
import {
  WORKLET_CODE, RingHistory, JitterAdaptor, ConnQuality, QUALITY_LABELS,
  WavRecorder, Scope, fmtKbps, fmtDur, nowClock,
} from "./rt-helpers.js";

const INPUT_RATE = 16000;
const STATS_EVERY_MS = 1000;
const PING_EVERY_MS = 4000;
const PUSH_MIN_MS = 60;
const HF_POLL_MS = 2000;
const PONG_TIMEOUT_MS = 20000;
const BLOCK_MS_CHOICES = [60, 80, 100, 128, 160, 200, 250, 320, 400, 500];
const SPEAKER_PROFILE_KEY = "ivs_speaker_profile";
const SETTINGS_KEY = "ivs_rt_settings_v1";
const EVT_KEEP = 40;
const RTT_KEEP = 100;
const PREQUEUE_BLOCKS = 2;

/* كل معاملات النبرة القابلة للتعديل لحظيًا (تُرسل عبر إطار settings) */
const TONE_PARAMS = [
  {
    key: "pitch_shift", id: "pitch",
    label: S("انزياح النغمة", "Pitch Shift"), latin: "semitones",
    min: -24, max: 24, step: 1, def: 0,
    fmt: (v) => String(Math.round(v)),
    hint: S(
      "رفع أو خفض طبقة الصوت بأنصاف النغمات. الموجب = صوت أعلى، السالب = أعمق. جرّب ±12 لتبديل الانطباع الصوتي.",
      "Raise or lower the voice pitch in semitones. Positive = higher, negative = deeper. Try ±12 to flip the vocal impression.",
    ),
  },
  {
    key: "index_rate", id: "index",
    label: S("نسبة الفهرس", "Index Rate"), latin: "0…1",
    min: 0, max: 1, step: 0.01, def: 0.88,
    fmt: (v) => Number(v).toFixed(2),
    hint: S(
      "قوة مزج سمات الصوت العراقي من فهرس الاسترجاع. 0.88 هو الموصى به لنموذج iraqi_voice؛ الخفض يجعل الصوت أقرب لصوتك الأصلي.",
      "How strongly Iraqi voice features blend in from the retrieval index. 0.88 is recommended for the iraqi_voice model; lower it to stay closer to your own voice.",
    ),
  },
  {
    key: "rms_mix_rate", id: "rms",
    label: S("مزج الشدة", "RMS Mix Rate"), latin: "0…1",
    min: 0, max: 1, step: 0.01, def: 0.25,
    fmt: (v) => Number(v).toFixed(2),
    hint: S(
      "1 = الحفاظ على شدة صوتك الأصلية (نبرة إيقاعية كما تتكلم)، 0 = اتباع شدة النموذج المستهدفة.",
      "1 = keep your original loudness envelope (rhythm as you speak), 0 = follow the target model's loudness.",
    ),
  },
  {
    key: "silence_threshold_db", id: "gate",
    label: S("بوابة الصمت (عزل البعيد)", "Silence Gate · dB"), latin: "dB",
    min: -70, max: -20, step: 1, def: -36,
    fmt: (v) => `${Math.round(v)} dB`,
    hint: S(
      "عزل ذكي مع ثبات واستمرار (220ms) لمنع تقطيع الحروف: الأصوات الأهدأ من هذا المستوى تُرفض قبل التحويل. ارفعه (-32..-28) لعزل أشد للمتحدث القريب فقط.",
      "Smart gating with a 220ms hold to avoid chopped phonemes: audio quieter than this level is rejected before conversion. Raise it (-32..-28) for stricter near-speaker-only isolation.",
    ),
  },
];

const PHASE_BADGE = {
  idle: [S("خامل", "Idle"), "idle"],
  connecting: [S("جارٍ الاتصال", "Connecting"), "info loading"],
  streaming: [S("بث نشط", "Streaming"), "ok"],
  error: [S("خطأ", "Error"), "bad"],
};

const GUARD_LABELS = {
  ok: [S("يتحدث الآن — صوت المتحدث موثّق", "Speaking — voice verified"), "ok"],
  silence: [S("صمت / بانتظار المتحدث", "Silence / waiting for speaker"), "idle"],
  noise: [S("تم حجب ضوضاء غير كلامية", "Non-speech noise blocked"), "warn"],
  far_voice: [S("تم حجب صوت بعيد/خافت", "Far / faint voice blocked"), "warn"],
  other_speaker: [S("تم حجب صوت متحدث آخر", "Another speaker blocked"), "bad"],
  self_echo: [S("تم حجب ارتداد/صدى المكبر", "Speaker echo blocked"), "warn"],
};

/* ------------------------------ تهيئة الصفحة ------------------------------ */

const root = initShell();

const saved = loadSavedSettings();
const state = {
  phase: "idle", // idle | connecting | streaming | error
  models: [],
  info: null,
  hf: null,
  blockMs: saved.blockMs || 160,
  modelSr: null,
  settings: {
    pitch_shift: saved.pitch_shift ?? 0,
    index_rate: saved.index_rate ?? 0.88,
    rms_mix_rate: saved.rms_mix_rate ?? 0.25,
    f0_method: saved.f0_method || "rmvpe",
    silence_threshold_db: saved.silence_threshold_db ?? -36,
    strict_isolation: saved.strict_isolation !== false,
    voiceprint_enabled: saved.voiceprint_enabled !== undefined
      ? Boolean(saved.voiceprint_enabled)
      : Boolean(loadSavedProfile()),
    speaker_profile: loadSavedProfile(),
  },
  // client-side live controls
  volume: saved.volume ?? 1.0,
  monitor: saved.monitor === true,
  aec: saved.aec !== false,
  waitForSilence: saved.waitForSilence === true,
  interruptOnSpeak: saved.interruptOnSpeak !== undefined
    ? Boolean(saved.interruptOnSpeak)
    : (saved.speakerGuard === true ? false : true),
  autoReconnect: saved.autoReconnect !== false,
  pttMode: saved.pttMode === true,
  pttHold: false,
  muted: false,
  abHold: false,
  recording: false,
  enrolling: false,
  voiceprints: [],
  activeVoiceprintId: null,
  // live session objects
  ws: null,
  stream: null,
  inCtx: null,
  outCtx: null,
  outGain: null,
  monGain: null,
  micFilter: null,
  micLowpass: null,
  workletNode: null,
  workletUrl: null,
  micSource: null,
  analyserIn: null,
  analyserOut: null,
  recorder: null,
  activeSources: new Set(),
  isPlayingUtterance: false,
  lastBargeInLogAt: 0,
  utt: { speaking: false, lastSpeechAt: 0, readyToFlushAt: 0, chunks: [], preChunk: null, totalSamples: 0 },
  // stats & instrumentation
  quality: new ConnQuality(),
  jitter: null,
  cliHist: new RingHistory(240),
  srvHist: new RingHistory(240),
  pingHist: new RingHistory(240),
  pendingTs: [],
  rttHistory: [],
  blocksSent: 0,
  blocksReceived: 0,
  serverStats: null,
  serverBlocks: 0,
  bytesIn: 0,
  bytesOut: 0,
  rateIn: 0,
  rateOut: 0,
  underruns: 0,
  reconnects: 0,
  startedAt: 0,
  pingSentAt: 0,
  lastBytesAt: 0,
  lastBytesIn: 0,
  lastBytesOut: 0,
  evtLog: [],
  scopeIn: null,
  scopeOut: null,
  drawRaf: null,
  reconnect: { attempts: 0, timer: null, max: 5 },
  statsTimer: null,
  pingTimer: null,
  hfTimer: null,
  lastError: null,
  sessionId: 0,
  userTouched: Object.keys(saved).length > 0, // وجود إعدادات محفوظة = لا تطبيق تلقائي للتوصيات
  modelTouched: false,
  suggested: { dir: 0, val: 0 },
  keyboardOn: false,
};

if (!BLOCK_MS_CHOICES.includes(state.blockMs)) state.blockMs = 160;

/* ------------------------------ بناء الهيكل ------------------------------ */

root.append(
  el("div", { class: "page-head" }, [
    el("div", { class: "page-head-text" }, [
      el("div", { class: "page-title" }, [
        el("span", { class: "title-ico" }, [icon("bolt", 22)]),
        S("البث اللحظي", "Realtime Streaming"),
      ]),
      el("div", { class: "page-sub" }, [
        S(
          "مكالمة صوتية حيّة بمحرك RVC — مايكروفون ← WebAudio ← WebSocket ← محرك التحويل ← تشغيل فوري بمخزن امتصاص تذبذب تكيفي.",
          "A live voice call on the RVC engine — mic → WebAudio → WebSocket → conversion engine → instant playback with an adaptive jitter buffer.",
        ),
      ]),
    ]),
    el("div", { class: "page-actions" }, [
      el("a", { class: "btn ghost sm", href: "/guide" }, [icon("book", 14), S("الدليل", "Guide")]),
    ]),
  ]),

  buildIntroNotice(),
  buildHfCard(),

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
  model: qs("#rt-model"),
  micSelect: qs("#rt-mic"),
  outSelect: qs("#rt-out"),
  blockMs: qs("#rt-blockms"),
  btnStart: qs("#rt-start"),
  stateLine: qs("#rt-state"),
  statusBox: qs("#rt-status-box"),
  hfCard: qs("#rt-hf-card"),
  hfBox: qs("#rt-hf-box"),
  applied: qs("#rt-applied"),
  volume: qs("#rt-volume"),
  volumeVal: qs("#rt-volume-val"),
  monitor: qs("#rt-monitor"),
  aec: qs("#rt-aec"),
  voiceprintEnabled: qs("#rt-voiceprint-enabled"),
  waitSilence: qs("#rt-wait-silence"),
  waitSilenceHint: qs("#rt-wait-silence-hint"),
  interruptOnSpeak: qs("#rt-interrupt-on-speak"),
  interruptHint: qs("#rt-interrupt-hint"),
  strictIsolation: qs("#rt-strict-isolation"),
  autoReconnect: qs("#rt-autoreconnect"),
  pttMode: qs("#rt-ptt-mode"),
  pttBtn: qs("#rt-ptt"),
  muteBtn: qs("#rt-mute"),
  abBtn: qs("#rt-ab"),
  recBtn: qs("#rt-rec"),
  recBox: qs("#rt-rec-box"),
  quality: qs("#rt-quality"),
  evtBox: qs("#rt-evt-box"),
  sparkCli: qs("#rt-spark-cli"),
  sparkSrv: qs("#rt-spark-srv"),
  autoSuggest: qs("#rt-auto-suggest"),
  autoSuggestBtn: qs("#rt-auto-suggest-btn"),
  uptime: qs("#rt-uptime"),
  bytes: qs("#rt-bytes"),
  underruns: qs("#rt-underruns"),
  btnEnroll: qs("#rt-enroll"),
  btnEnrollClear: qs("#rt-enroll-clear"),
  vpSelect: qs("#rt-vp-select"),
  btnVpDelete: qs("#rt-vp-delete"),
  spkBadge: qs("#rt-spk-badge"),
  f0: qs("#rt-f0"),
  blocksSent: qs("#rt-blocks-sent"),
  blocksRecv: qs("#rt-blocks-recv"),
  srvBlocks: qs("#rt-srv-blocks"),
  verdict: qs("#rt-verdict"),
  waveIn: qs("#rt-wave-in"),
  waveOut: qs("#rt-wave-out"),
  specOut: qs("#rt-spec-out"),
  infoBox: qs("#rt-info-box"),
  btnTest: qs("#rt-test-speaker"),
  presetBest: qs("#rt-preset-best"),
  presetNeutral: qs("#rt-preset-neutral"),
  pitch: {}, index: {}, rms: {}, gate: {},
};

/* ------------------------------ عناصر ثابتة ------------------------------ */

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
      el("p", { style: "font-weight:700;margin:0 0 4px" }, [S("مكالمة صوتية حيّة بخامة الصوت العراقي", "A live voice call in the Iraqi voice print")]),
      el("p", { class: "small", style: "margin:0" }, [
        S(
          "اضغط «بدء البث اللحظي» وتكلم في الميكروفون — كل كلمة تُسمع تُحوَّل فورًا وتُبث عبر مكبر الصوت في نفس اللحظة. عدّل أي معامل أثناء الكلام وسيُطبَّق فورًا دون قطع الصوت. ",
          "Press “Start Streaming” and speak into the mic — every word is converted instantly and played through your speakers in real time. Adjust any parameter mid-speech; it applies live without cutting the audio. ",
        ),
        el("span", { class: "muted" }, [S("نصيحة: استخدم سماعات رأس لتجنب ارتداد الصوت المحوّل إلى الميكروفون.", "Tip: use headphones to avoid the converted voice feeding back into the mic.")]),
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

/* بطاقة نموذج HuggingFace: حالة/تنزيل/تقدم — تُرسم ديناميكيًا وتُخفى عند غياب التكامل */
function buildHfCard() {
  const { box, body } = card("cloud", S("نموذج الصوت العراقي — HuggingFace", "Iraqi Voice Model — HuggingFace"), "HF model", { id: "rt-hf-card" });
  box.classList.add("hidden");
  body.id = "rt-hf-box";
  return box;
}

function buildControlsCard() {
  const { box, body } = card("mic", S("التحكم بالجلسة", "Session Controls"), "Controls", { bodyClass: "card-body rt-controls" });

  const blockOpts = BLOCK_MS_CHOICES.map((v) => el("option", { value: String(v) }, [`${v} ms`]));

  body.append(
    el("div", { class: "row", id: "rt-state", style: "gap:8px" }, [
      el("span", { class: "badge idle dot" }, [S("خامل", "Idle")]),
      el("span", { class: "small muted" }, [S("اضغط زر البدء بعد اختيار نموذج f0.", "Pick an f0 model, then press Start.")]),
      el("span", { class: "badge info dot", id: "rt-quality", title: S("جودة الاتصال (RTT منعّم)", "Connection quality (smoothed RTT)") }, ["—"]),
    ]),

    el("div", { class: "form-grid" }, [
      el("div", { class: "field" }, [
        el("div", { class: "row between", style: "gap:6px" }, [
          el("label", { for: "rt-model" }, [S("النموذج (فهرس f0 فقط)", "Model (f0 index only)")]),
          el("div", { class: "row tight" }, [
            el("button", {
              class: "btn ghost xs", type: "button", id: "rt-model-refresh",
              title: S("تحديث قائمة النماذج", "Refresh models"),
            }, [icon("refresh", 12)]),
            el("a", { class: "btn ghost xs", href: "/modelhub" }, [icon("download", 12), S("تنزيل نماذج", "Model Hub")]),
          ]),
        ]),
        el("select", { class: "select", id: "rt-model" }, [
          el("option", { value: "" }, [S("جارٍ جلب النماذج…", "Loading models…")]),
        ]),
      ]),
      el("div", { class: "field" }, [
        el("label", { for: "rt-mic" }, [S("ميكروفون الإدخال", "Input microphone"), " ", el("span", { class: "latin small muted" }, ["Input"])]),
        el("select", { class: "select", id: "rt-mic" }, [
          el("option", { value: "" }, [S("الافتراضي للنظام", "System default")]),
        ]),
      ]),
      el("div", { class: "field" }, [
        el("label", { for: "rt-out" }, [S("جهاز الإخراج", "Output device"), " ", el("span", { class: "latin small muted" }, ["Output"])]),
        el("select", { class: "select", id: "rt-out" }, [
          el("option", { value: "" }, [S("الافتراضي للنظام", "System default")]),
        ]),
      ]),
      el("div", { class: "field" }, [
        el("label", { for: "rt-blockms" }, [S("حجم الكتلة", "Block size"), " ", el("span", { class: "latin small muted" }, ["block ms"])]),
        el("select", { class: "select", id: "rt-blockms" }, blockOpts),
        el("span", { class: "hint" }, [S("أقل = استجابة أسرع (يتطلب GPU أقوى). يُطبَّق عند بدء الجلسة.", "Smaller = faster response (needs a stronger GPU). Applies when the session starts.")]),
      ]),
      el("div", { class: "field" }, [
        el("label", {}, [S("حالة الخادم اللحظي", "Live server info")]),
        el("div", { class: "small muted", id: "rt-info-box" }, ["…"]),
      ]),
    ]),

    el("label", { class: "check" }, [
      el("input", { type: "checkbox", id: "rt-voiceprint-enabled" }),
      ` ${S("تفعيل البصمة الصوتية (قفل التحويل على صوتك فقط)", "Enable voiceprint lock (restrict conversion to your voice)")} `,
      el("span", { class: "latin small muted" }, ["Voiceprint Lock"]),
    ]),
    el("div", { class: "row tight", style: "flex-wrap:wrap" }, [
      el("span", { class: "badge info dot", id: "rt-spk-badge" }, [S("البصمة الصوتية معطّلة", "Voiceprint disabled")]),
      el("button", { class: "btn sm", type: "button", id: "rt-enroll" }, [
        icon("mic", 14), ` ${S("تسجيل بصمة صوتية", "Enroll voiceprint")}`,
      ]),
      el("button", { class: "btn sm ghost", type: "button", id: "rt-enroll-clear" }, [
        icon("trash", 14), ` ${S("إلغاء تحديد البصمة", "Unselect voiceprint")}`,
      ]),
    ]),
    el("div", { class: "row tight", style: "flex-wrap:wrap;align-items:center" }, [
      el("select", { class: "select", id: "rt-vp-select", style: "flex:1;min-width:200px" }, [
        el("option", { value: "" }, [S("— لا توجد بصمة محددة (قفل تلقائي عند التفعيل) —", "— No saved voiceprint selected (auto-lock) —")]),
      ]),
      el("button", {
        class: "btn sm ghost", type: "button", id: "rt-vp-delete",
        disabled: true, title: S("حذف البصمة المحددة نهائيًا من قاعدة البيانات", "Delete selected voiceprint from SQLite"),
      }, [icon("trash", 14), ` ${S("حذف من القاعدة", "Delete saved")}`]),
    ]),

    el("div", { class: "rt-btn-row" }, [
      el("button", { class: "btn primary", type: "button", id: "rt-start", disabled: true }, [
        icon("play", 16), ` ${S("بدء البث اللحظي", "Start streaming")}`,
      ]),
    ]),
    el("div", { class: "rt-btn-row" }, [
      el("button", {
        class: "btn sm", type: "button", id: "rt-mute",
        "aria-pressed": "false", title: S("كتم الميكروفون (M)", "Mute mic (M)"),
      }, [icon("mic", 14), ` ${S("كتم الميكروفون", "Mute mic")}`]),
      el("button", {
        class: "btn sm", type: "button", id: "rt-ptt",
        "aria-pressed": "false", title: S("اضغط مع الاستمرار للتحدث (أو المسافة)", "Hold to speak (or Space)"),
      }, [icon("play", 14), ` ${S("دفع للكلام", "Push-to-Talk")}`]),
      el("button", {
        class: "btn sm ghost", type: "button", id: "rt-ab",
        "aria-pressed": "false", title: S("قارن صوتك الأصلي (B مع الاستمرار)", "Compare your original voice (hold B)"),
      }, [S("قارن الأصلي ⇄ المحوّل", "A/B Original ⇄ Converted")]),
      el("button", {
        class: "btn sm ghost", type: "button", id: "rt-rec",
        "aria-pressed": "false", title: S("تسجيل الجلسة صوتيًا (ستيريو: محوّل + أصلي)", "Record the session (stereo: converted + original)"),
      }, [icon("wave", 14), ` ${S("تسجيل الجلسة", "Record session")}`]),
      el("button", {
        class: "btn sm ghost", type: "button", id: "rt-test-speaker",
        title: S("تشغيل نغمة 440Hz عبر نفس مسار الصوت", "Play a 440Hz tone through the same audio path"),
      }, [icon("speaker", 14), ` ${S("اختبار المكبر", "Test speaker")}`]),
    ]),

    el("label", { class: "check" }, [
      el("input", { type: "checkbox", id: "rt-ptt-mode" }),
      ` ${S("وضع «دفع للكلام» — الميكروفون مكتوم إلا أثناء ضغط المسافة/الزر", "Push-to-Talk mode — mic muted unless Space/button is held")} `,
      el("span", { class: "latin small muted" }, ["Push-to-Talk"]),
    ]),
    el("label", { class: "check" }, [
      el("input", { type: "checkbox", id: "rt-autoreconnect", checked: true }),
      ` ${S("إعادة اتصال تلقائية عند الانقطاع (5 محاولات بتراجع أسّي)", "Auto-reconnect on drop (5 attempts, exponential backoff)")} `,
      el("span", { class: "latin small muted" }, ["Auto-Reconnect"]),
    ]),

    el("div", { id: "rt-rec-box", class: "hidden" }),
    el("div", { id: "rt-playback-alert", class: "hidden" }),
  );
  return box;
}

/* لوحة معاملات النبرة والصوت — كل ما يُمرَّر للمحرك مع تطبيق لحظي */
function buildParamsCard() {
  const { box, body } = card("ear", S("معاملات النبرة والصوت", "Voice & Tone Parameters"), "Voice Parameters · live", { bodyClass: "card-body rt-controls" });

  const rows = TONE_PARAMS.map((p) => el("div", { class: "stack tight" }, [
    el("div", { class: "row between" }, [
      el("label", { for: `rt-${p.id}` }, [p.label, " ", el("span", { class: "latin small muted" }, [p.latin])]),
      el("span", { class: "row tight" }, [
        el("input", {
          type: "number", class: "input sm", id: `rt-${p.id}-num`, style: "width:84px",
          min: String(p.min), max: String(p.max), step: String(p.step), value: String(p.def),
        }),
        el("span", { class: "slider-val", id: `rt-${p.id}-val` }, [p.fmt(p.def)]),
      ]),
    ]),
    el("input", { type: "range", id: `rt-${p.id}`, min: String(p.min), max: String(p.max), step: String(p.step), value: String(p.def) }),
    el("div", { class: "hint" }, [p.hint]),
  ]));

  body.append(
    el("div", { class: "row between" }, [
      el("span", { class: "small muted" }, [S("كل تعديل هنا يُطبَّق على البث فورًا — تابع الكلام وجرّب بحرية.", "Every change here applies to the stream instantly — keep talking and experiment freely.")]),
      el("span", {
        class: "badge ok", id: "rt-applied",
        style: "opacity:0;transition:opacity .35s",
      }, [S("طُبِّقت الإعدادات", "Settings applied")]),
    ]),
    el("div", { class: "rt-btn-row" }, [
      el("button", { class: "btn sm primary", type: "button", id: "rt-preset-best" }, [icon("check", 14), ` ${S("الإعداد الموصى به للعراقي", "Recommended Iraqi preset")}`]),
      el("button", { class: "btn sm ghost", type: "button", id: "rt-preset-neutral" }, [S("محايد", "Neutral")]),
    ]),
    ...rows,
    el("div", { class: "field" }, [
      el("label", { for: "rt-f0" }, [S("طريقة استخراج الطبقة", "f0 extraction method"), " ", el("span", { class: "latin small muted" }, ["f0 method"])]),
      f0MethodSelect(state.settings.f0_method, "rt-f0"),
      el("span", { class: "hint" }, [S("rmvpe الأدق للعربية، fcpe أخف وأسرع، pm للمعالجات الضعيفة. تُطبَّق فورًا على الكتلة التالية.", "rmvpe is most accurate for Arabic, fcpe is lighter and faster, pm for weak CPUs. Applies to the next block.")]),
    ]),
    el("div", { class: "stack tight" }, [
      el("div", { class: "row between" }, [
        el("label", { for: "rt-volume" }, [S("حجم الخرج", "Output gain"), " ", el("span", { class: "latin small muted" }, ["Output Gain"])]),
        el("span", { class: "slider-val", id: "rt-volume-val" }, ["100%"]),
      ]),
      el("input", { type: "range", id: "rt-volume", min: "0", max: "2", step: "0.05", value: "1" }),
      el("div", { class: "hint" }, [S("مستوى صوت مكبر الصوت للصوت المحوّل — يُطبَّق لحظيًا داخل المتصفح دون أي تأخير إضافي، ومقيد بمانع قطع ناعم.", "Output level of the converted voice — applied instantly in the browser with no added delay, guarded by a soft limiter.")]),
    ]),
    el("label", { class: "check" }, [
      el("input", { type: "checkbox", id: "rt-strict-isolation", checked: true }),
      ` ${S("تشديد عزل المتحدث فقط (يمنع استنساخ أي شخص آخر أو ضوضاء أو صدى تلقائيًا)", "Strict speaker isolation (blocks anyone else, noise and echo automatically)")} `,
      el("span", { class: "latin small muted" }, ["Speaker Lock + Speech VAD"]),
    ]),
    el("label", { class: "check" }, [
      el("input", { type: "checkbox", id: "rt-aec", checked: true }),
      ` ${S("عزل الصدى والأصوات البعيدة (مستحسن عند استخدام مكبر الصوت)", "Echo cancellation & far-field suppression (recommended with speakers)")} `,
      el("span", { class: "latin small muted" }, ["AEC + Noise Suppression"]),
    ]),
    el("div", { class: "stack tight" }, [
      el("label", { class: "check" }, [
        el("input", { type: "checkbox", id: "rt-wait-silence" }),
        ` ${S("انتظار انتهاء الكلام وصمت قليل قبل إخراج الصوت المستنسخ", "Wait until speech ends & pause briefly before playing output")} `,
        el("span", { class: "latin small muted" }, ["Turn-End Output"]),
      ]),
      el("div", { class: "hint", id: "rt-wait-silence-hint" }, [""]),
    ]),
    el("div", { class: "stack tight" }, [
      el("label", { class: "check" }, [
        el("input", { type: "checkbox", id: "rt-interrupt-on-speak" }),
        ` ${S("إيقاف الإخراج فورًا عند التحدث أثناء خروج الصوت", "Stop output immediately when speaking during playback")} `,
        el("span", { class: "latin small muted" }, ["Barge-in / Anti-Feedback"]),
      ]),
      el("div", { class: "hint", id: "rt-interrupt-hint" }, [""]),
    ]),
    el("label", { class: "check" }, [
      el("input", { type: "checkbox", id: "rt-monitor" }),
      ` ${S("سماع صوتك الأصلي مع المحوّل ", "Hear your original voice alongside the converted one ")} `,
      el("span", { class: "latin small muted" }, ["Monitor Input"]),
    ]),
  );
  return box;
}

function buildStatusCard() {
  const { box, body } = card("info", S("حالة الجلسة", "Session Status"), "Session");
  body.id = "rt-status-box";
  body.append(el("p", { class: "muted small", style: "margin:0" }, [S("لا توجد جلسة نشطة.", "No active session.")]));
  return box;
}

function buildMetersCard() {
  const { box, body } = card("chart", S("المستويات والعدادات", "Levels & Counters"), "Meters");
  box.classList.add("rt-span-full");
  body.append(
    meterRow("rt-meter-in", S("الدخل (مايكروفون)", "Input (mic)")),
    meterRow("rt-meter-out", S("الخرج (الصوت المحوّل)", "Output (converted)")),
    el("div", { class: "grid cols-3" }, [
      scopeBox("rt-wave-in", S("موجة الدخل", "Input waveform")),
      scopeBox("rt-wave-out", S("موجة الخرج", "Output waveform")),
      scopeBox("rt-spec-out", S("طيف الخرج", "Output spectrum")),
    ]),
    el("div", { class: "tiles" }, [
      tileEl("rt-blocks-sent", S("كتل مُرسلة", "Blocks sent")),
      tileEl("rt-blocks-recv", S("كتل مستلمة", "Blocks received")),
      tileEl("rt-srv-blocks", S("كتل معالجة (خادم)", "Processed (server)")),
      tileEl("rt-uptime", S("مدة الجلسة", "Session duration")),
      tileEl("rt-bytes", S("معدل البيانات", "Data rate")),
      tileEl("rt-underruns", S("انقطاعات تشغيل", "Underruns")),
    ]),
  );
  return box;
}

function buildLatencyCard() {
  const { box, body } = card("clock", S("لوحة زمن الاستجابة", "Latency Panel"), "Latency");
  box.classList.add("rt-span-full");
  body.append(
    el("div", { class: "small muted" }, [
      S(
        "الخادم: زمن استدلال المحرك لكل كتلة. العميل: زمن الذهاب-والإياب حتى جدولة الكتلة للتشغيل (آخر 100 قياس). العتبات: أخضر ≤150ms، كهرماني ≤400ms (ITU G.114).",
        "Server: engine inference time per block. Client: round-trip until the block is scheduled for playback (last 100 samples). Thresholds: green ≤150ms, amber ≤400ms (ITU G.114).",
      ),
    ]),
    el("div", { class: "tiles" }, [
      tileEl("rt-srv-min", S("خادم — أدنى", "Server — min")),
      tileEl("rt-srv-avg", S("خادم — متوسط", "Server — avg")),
      tileEl("rt-srv-p95", S("خادم — p95", "Server — p95")),
      tileEl("rt-srv-max", S("خادم — أقصى", "Server — max")),
      tileEl("rt-srv-bridge", S("جسر النقل", "Bridge overhead")),
    ]),
    el("div", { class: "tiles" }, [
      tileEl("rt-cli-min", S("عميل — أدنى", "Client — min")),
      tileEl("rt-cli-avg", S("عميل — متوسط", "Client — avg")),
      tileEl("rt-cli-p95", S("عميل — p95", "Client — p95")),
    ]),
    el("div", { class: "grid cols-2" }, [
      sparkBox("rt-spark-srv", S("استدلال الخادم لكل كتلة (ms)", "Server inference per block (ms)")),
      sparkBox("rt-spark-cli", S("ذهاب-وإياب العميل (ms)", "Client round-trip (ms)")),
    ]),
    el("div", { class: "row tight hidden", id: "rt-auto-suggest" }, [
      el("span", { class: "small", id: "rt-auto-suggest-txt" }, [""]),
      el("button", { class: "btn sm primary", type: "button", id: "rt-auto-suggest-btn" }, [icon("bolt", 14), ` ${S("طبّق وأعد البدء", "Apply & restart")}`]),
    ]),
    el("div", { class: "notice info", id: "rt-verdict" }, [S("لا توجد قياسات بعد.", "No measurements yet.")]),
  );
  return box;
}

function buildEventsCard() {
  const { box, body } = card("list", S("سجل أحداث الجلسة", "Session Event Log"), "Events");
  body.append(
    el("div", { class: "small muted" }, [
      S("آخر 40 حدثًا: اتصالات، أعطال، إعادة اتصال، انقطاعات تشغيل، وتطبيقات إعدادات.", "Last 40 events: connections, failures, reconnects, underruns and settings applications."),
    ]),
    el("div", { class: "evlog", id: "rt-evt-box" }, [
      el("p", { class: "muted small", style: "margin:0" }, [S("لا أحداث بعد.", "No events yet.")]),
    ]),
  );
  return box;
}

function meterRow(baseId, label) {
  return el("div", { class: "meter", id: baseId }, [
    el("span", { class: "meter-label" }, [
      label,
      el("span", { class: "latin", id: `${baseId}-db` }, ["-inf dB"]),
    ]),
    el("div", { class: "meter-bar" }, [
      el("span", { class: "meter-fill", id: `${baseId}-fill`, style: "width:0%" }),
      el("span", {
        id: `${baseId}-peak`,
        style: "position:absolute;top:0;bottom:0;width:2px;border-radius:1px;background:var(--text-1);opacity:0;",
      }),
    ]),
  ]);
}

function tileEl(id, label) {
  return el("div", { class: "tile" }, [
    el("span", { class: "t-label" }, [label]),
    el("span", { class: "t-value", id }, ["—"]),
  ]);
}

function scopeBox(id, label) {
  return el("div", { class: "stack tight", style: "gap:4px;min-width:0" }, [
    el("span", { class: "small muted" }, [label]),
    el("canvas", { class: "scope-canvas", id, style: "height:74px" }),
  ]);
}

function sparkBox(id, label) {
  return el("div", { class: "spark-box" }, [
    el("div", { class: "bar-label", style: "margin-bottom:4px" }, [label]),
    el("canvas", { id, style: "width:100%;height:46px;display:block" }),
  ]);
}

/* ------------------------------ التوصيل الحي ------------------------------ */

restoreSettingsUI(state, ui);
wireLiveControls(ui, state);
renderSpeakerBadge(state, ui);
const offDeviceChange = wireDeviceSelectors(ui);
ui.outSelect?.addEventListener("change", () => {
  if (state.outCtx) attachOutputSink(state.outCtx, ui, state);
});
ui.btnStart.addEventListener("click", () => {
  if (state.phase === "streaming" || state.phase === "connecting") stopSession(state, ui);
  else startSession(state, ui);
});
ui.btnTest.addEventListener("click", () => testSpeaker(state, ui));

/* تحميل البيانات الأولية: نماذج + معلومات الخادم + حالة HuggingFace */
const rtModelRefreshBtn = qs("#rt-model-refresh");
if (rtModelRefreshBtn) {
  rtModelRefreshBtn.addEventListener("click", async () => {
    setBusy(rtModelRefreshBtn, true);
    try {
      await refreshModels(state, ui);
      toast(S("تم تحديث قائمة النماذج.", "Models list refreshed."), "ok");
    } finally {
      setBusy(rtModelRefreshBtn, false);
    }
  });
}

const offModelsUpdated = bus.on("models.updated", async (evt) => {
  await refreshModels(state, ui);
  if (evt?.system_loaded && evt?.model_name && state.models.some((m) => m.name === evt.model_name)) {
    ui.model.value = evt.model_name;
    ui.btnStart.disabled = state.models.length === 0;
  }
});

await loadAll(state, ui);

/* تنظيف كامل عند مغادرة الصفحة (MPA) */
window.addEventListener("pagehide", () => {
  offModelsUpdated();
  if (offDeviceChange) offDeviceChange();
  if (state.hfTimer) { clearInterval(state.hfTimer); state.hfTimer = null; }
  if (state.reconnect.timer) { clearTimeout(state.reconnect.timer); state.reconnect.timer = null; }
  unbindKeyboard(state);
  teardownSession(state, ui);
  setUnloadGuard(""); // مغادرة الصفحة توقف صريح — بلا حوار
}, { once: true });

/* ============================== تحميل البيانات ============================== */

async function loadAll(state, ui) {
  const [modelsRes, infoRes, hfRes, vpRes] = await Promise.allSettled([
    get("/models"),
    get("/realtime/info"),
    get("/models/hf/status"),
    get("/realtime/voiceprints"),
  ]);

  if (modelsRes.status === "fulfilled") {
    state.models = (Array.isArray(modelsRes.value) ? modelsRes.value : []).filter((m) => m && m.f0 === true);
  } else {
    state.models = [];
  }
  if (infoRes.status === "fulfilled") state.info = infoRes.value;
  state.hf = hfRes.status === "fulfilled" ? hfRes.value : null; // غياب التكامل = إخفاء البطاقة
  if (vpRes.status === "fulfilled" && vpRes.value) {
    syncVoiceprintsUI(state, ui, vpRes.value, { applyActive: true });
  }

  fillModelSelect(state, ui);

  /* تطبيق توصيات الخادم فقط عند أول زيارة (لا إعدادات محفوظة ولا لمس يدوي) */
  if (state.info) {
    if (!state.userTouched) {
      if (state.info.block_ms && BLOCK_MS_CHOICES.includes(Number(state.info.block_ms))) {
        state.blockMs = Number(state.info.block_ms);
        ui.blockMs.value = String(state.blockMs);
      }
      const gateDef = TONE_PARAMS.find((p) => p.id === "gate");
      const gateVal = Number(state.info.silence_threshold_db);
      if (Number.isFinite(gateVal)) {
        const v = clamp(gateVal, gateDef.min, gateDef.max);
        state.settings.silence_threshold_db = v;
        setToneUI(ui, gateDef, v);
      }
      if (state.info.f0_method && hasOption(ui.f0, state.info.f0_method)) {
        state.settings.f0_method = state.info.f0_method;
        ui.f0.value = state.info.f0_method;
      }
      if (state.info.recommended) {
        applyRecommended(state, ui, state.info.recommended, { quiet: true });
      }
    }
    renderInfoLine(state, ui);
    if (!state.modelTouched && state.info.loaded_model?.name
        && state.models.some((m) => m.name === state.info.loaded_model.name)) {
      ui.model.value = state.info.loaded_model.name;
    }
  } else {
    clear(ui.infoBox);
    ui.infoBox.append(el("span", { class: "small" }, [S("تعذّر جلب معلومات الخادم اللحظي.", "Could not fetch realtime server info.")]));
  }

  if (state.hf && !state.modelTouched) {
    const activeLoaded = state.info?.loaded_model?.name;
    const preferred = (activeLoaded && state.models.some((m) => m.name === activeLoaded))
      ? activeLoaded
      : state.hf.default_model;
    if (preferred && state.models.some((m) => m.name === preferred)) ui.model.value = preferred;
  }

  renderHf(state, ui);
  scheduleHfPoll(state, ui);
  ui.btnStart.disabled = state.models.length === 0;
}

function fillModelSelect(state, ui) {
  clear(ui.model);
  if (!state.models.length) {
    ui.model.append(el("option", { value: "" }, [
      S("لا توجد نماذج f0 — نزّل نموذج HuggingFace أعلاه أو ارفع نموذجًا", "No f0 models — download the HuggingFace model above or upload one"),
    ]));
    ui.model.disabled = true;
    ui.btnStart.disabled = true;
    return;
  }
  ui.model.disabled = false;
  for (const m of state.models) {
    ui.model.append(el("option", { value: m.name }, [`${m.name} · ${Math.round(m.sample_rate / 1000)} kHz`]));
  }
  const preferred = state.info?.loaded_model?.name
    || state.info?.default_model
    || (state.hf && state.hf.default_model);
  ui.model.value = (preferred && state.models.some((m) => m.name === preferred))
    ? preferred
    : state.models[0].name;
}

function renderInfoLine(state, ui) {
  const info = state.info;
  clear(ui.infoBox);
  ui.infoBox.append(el("span", { class: "latin small" }, [
    `block ${info.block_ms} ms · crossfade ${info.crossfade_ms} ms · lookback ${info.lookback_ms} ms · f0 ${info.f0_method}`,
  ]));
  if (info.available) {
    ui.infoBox.append(" ", el("span", { class: "badge ok" }, [S("متاح الآن", "Available now")]));
  } else {
    ui.infoBox.append(el("span", { class: "small muted" }, [
      ` — ${S("يتطلب نموذج f0 محمّلًا (سيُحمّل عند البدء)", "requires an f0 model (loaded at start)")}`,
    ]));
  }
}

/* حالة نموذج HuggingFace + تقدم التنزيل */
function renderHf(state, ui) {
  const cardBox = ui.hfCard;
  const box = ui.hfBox;
  if (!cardBox || !box) return;
  if (!state.hf) { cardBox.classList.add("hidden"); return; }
  cardBox.classList.remove("hidden");
  clear(box);
  const hf = state.hf;

  if (hf.model?.present && hf.download?.state !== "downloading") {
    box.append(el("div", { class: "row tight" }, [
      el("span", { class: "badge ok dot" }, [
        S(`النموذج الافتراضي «${hf.local_name}» جاهز`, `Default model “${hf.local_name}” ready`),
      ]),
      hf.index?.present ? el("span", { class: "badge ok" }, [S("الفهرس مرفق", "Index attached")]) : null,
      hf.is_engine_default ? el("span", { class: "badge info" }, [S("محمّل في المحرك", "Loaded in engine")]) : null,
    ]));
    box.append(el("div", { class: "kv" }, [
      kvRow(S("الاسم المحلي", "Local name"), el("span", { class: "latin" }, [hf.local_name || "—"])),
      kvRow(S("حجم النموذج", "Model size"), fmtMB(hf.model?.size_mb)),
      hf.index?.present ? kvRow(S("حجم الفهرس", "Index size"), fmtMB(hf.index.size_mb)) : null,
    ]));
    if (hf.model_url) {
      box.append(el("div", { class: "small muted", style: "word-break:break-all" }, [
        `${S("المصدر", "Source")}: `,
        el("span", { class: "latin ltr" }, [hf.model_url]),
      ]));
    }
    return;
  }

  if (hf.download?.state === "downloading") {
    box.append(el("div", { class: "row tight" }, [
      el("span", { class: "badge info loading dot" }, [S("جارٍ تنزيل النموذج من HuggingFace…", "Downloading the model from HuggingFace…")]),
    ]));
    for (const meta of Object.values(hf.download.files || {})) {
      const total = meta.total_bytes || 0;
      const done = meta.received_bytes || 0;
      const pct = total ? Math.min(100, (done / total) * 100) : 0;
      const statusLabel = {
        pending: S("بانتظار", "pending"),
        downloading: S("ينزّل", "downloading"),
        done: S("اكتمل", "done"),
        skipped: S("موجود مسبقًا", "already present"),
        failed: S("فشل", "failed"),
      }[meta.status] || meta.status;
      box.append(el("div", {}, [
        el("div", { class: "bar-label" }, [
          meta.label || "—",
          el("span", { class: "latin muted" }, [
            `${statusLabel} · ${fmtNum(done / 1048576, 1)} / ${fmtNum(total / 1048576, 1)} MB (${fmtNum(pct, 0)}%)`,
          ]),
        ]),
        el("div", { class: "progress thin" }, [el("span", { class: "bar", style: `width:${pct.toFixed(1)}%` })]),
      ]));
    }
    return;
  }

  if (!hf.token_configured) {
    box.append(el("div", { class: "notice warn" }, [
      icon("key", 17),
      el("div", {}, [
        el("p", { style: "margin:0 0 6px" }, [
          S("النموذج الافتراضي (", "The default model ("),
          el("span", { class: "latin" }, [hf.repo_id]),
          S(") مستودع خاص — أضف توكن الوصول كمتغير بيئة ", ") is a private repo — add the access token as "),
          el("span", { class: "latin" }, ["RVC_HF_TOKEN"]),
          S(" في ملف ", " in "),
          el("span", { class: "latin" }, [".env"]),
          S(" ثم أعد تشغيل الخادم.", " and restart the server."),
        ]),
        el("p", { class: "small muted", style: "margin:0" }, [
          `${S("انسخ القالب", "Copy the template")}: `,
          el("span", { class: "latin" }, ["cp .env.example .env"]),
        ]),
      ]),
    ]));
    return;
  }

  if (hf.download?.state === "error") {
    box.append(el("div", { class: "notice danger" }, [
      icon("alert", 17),
      el("p", { style: "margin:0" }, [`${S("فشل التنزيل", "Download failed")}: ${hf.download.error || S("خطأ غير معروف", "unknown error")}`]),
    ]));
  }

  const btn = el("button", { class: "btn primary", type: "button" }, [
    icon("download", 15), ` ${S("تنزيل نموذج الصوت العراقي الآن", "Download the Iraqi voice model now")}`,
  ]);
  btn.addEventListener("click", async () => {
    setBusy(btn, true);
    try {
      const res = await post("/models/hf/download");
      if (res && res.started) {
        toast(S("بدأ التنزيل في الخلفية — سيعمل شريط التقدم هنا تلقائيًا.", "Download started in the background — the progress bar will appear here automatically."), "ok");
        state.hf = await get("/models/hf/status");
        renderHf(state, ui);
        scheduleHfPoll(state, ui);
      } else {
        toast(res?.message || S("التنزيل قيد التنفيذ بالفعل.", "A download is already in progress."), "warn");
      }
    } catch (err) {
      toast(err.message, "error");
    } finally {
      setBusy(btn, false);
    }
  });
  box.append(el("div", { class: "row tight" }, [btn]));
  if (hf.model_url) {
    box.append(el("div", { class: "small muted", style: "word-break:break-all" }, [
      `${S("المصدر", "Source")}: `,
      el("span", { class: "latin ltr" }, [hf.model_url]),
    ]));
  }
}

function scheduleHfPoll(state, ui) {
  if (state.hfTimer) { clearInterval(state.hfTimer); state.hfTimer = null; }
  const active = state.hf && state.hf.download?.state === "downloading";
  if (!active) return;
  state.hfTimer = setInterval(async () => {
    try {
      state.hf = await get("/models/hf/status");
      renderHf(state, ui);
      if (state.hf.download.state !== "downloading") {
        clearInterval(state.hfTimer);
        state.hfTimer = null;
        if (state.hf.download.state === "ready" || state.hf.model?.present) {
          toast(S("اكتمل تنزيل نموذج الصوت العراقي وأصبح جاهزًا.", "The Iraqi voice model finished downloading and is ready."), "ok");
          await refreshModels(state, ui);
          if (state.hf.default_model && hasOption(ui.model, state.hf.default_model)) {
            ui.model.value = state.hf.default_model;
          }
          ui.btnStart.disabled = state.models.length === 0;
        } else if (state.hf.download.state === "error") {
          toast(`${S("فشل تنزيل النموذج", "Model download failed")}: ${state.hf.download.error || S("خطأ غير معروف", "unknown error")}`, "error", 10000);
        }
      }
    } catch { /* فشل استقصاء عابر — أكمل المحاولة */ }
  }, HF_POLL_MS);
}

async function refreshModels(state, ui) {
  try {
    const models = await get("/models");
    state.models = (Array.isArray(models) ? models : []).filter((m) => m && m.f0 === true);
    const current = ui.model.value;
    fillModelSelect(state, ui);
    if (current && state.models.some((m) => m.name === current)) ui.model.value = current;
  } catch { /* transient */ }
}

/* ============================== التحكم الحي ============================== */

function wireLiveControls(ui, state) {
  for (const p of TONE_PARAMS) {
    const slider = qs(`#rt-${p.id}`);
    const num = qs(`#rt-${p.id}-num`);
    const val = qs(`#rt-${p.id}-val`);
    if (!slider || !num) continue;
    ui[p.id] = { slider, num, val };
    const apply = (raw, from) => {
      state.userTouched = true;
      let v = clamp(Number(raw), p.min, p.max);
      if (Number.isNaN(v)) v = p.def;
      v = Math.round(v / p.step) * p.step;
      v = Number(v.toFixed(4));
      state.settings[p.key] = v;
      if (from !== "slider") slider.value = String(v);
      if (from !== "num") num.value = String(v);
      val.textContent = p.fmt(v);
      pushSettings(state, ui);
      persistSettings(state);
    };
    slider.addEventListener("input", () => apply(slider.value, "slider"));
    num.addEventListener("change", () => apply(num.value, "num"));
  }

  ui.model.addEventListener("change", () => { state.modelTouched = true; });

  ui.f0.addEventListener("change", () => {
    state.userTouched = true;
    state.settings.f0_method = ui.f0.value;
    pushSettings(state, ui);
    persistSettings(state);
  });

  ui.volume.addEventListener("input", () => {
    state.volume = Number(ui.volume.value);
    ui.volumeVal.textContent = `${Math.round(state.volume * 100)}%`;
    if (state.outGain) state.outGain.gain.value = state.volume;
    persistSettings(state);
    if (state.volume > 0.001 && state.zeroVolWarned) {
      state.zeroVolWarned = false;
      const box = qs("#rt-playback-alert");
      if (box && state.outCtx && state.outCtx.state === "running") {
        clear(box);
        box.classList.add("hidden");
      }
    }
  });

  ui.monitor.addEventListener("change", () => {
    state.monitor = ui.monitor.checked;
    if (state.monGain) state.monGain.gain.setTargetAtTime(state.monitor ? 1.0 : 0.0, state.outCtx.currentTime, 0.01);
    if (state.monitor) toast(S("سماع الدخل مفعّل — استخدم سماعات لتجنب الارتداد.", "Input monitoring on — use headphones to avoid feedback."), "info");
    persistSettings(state);
  });

  if (ui.aec) {
    ui.aec.checked = state.aec;
    ui.aec.addEventListener("change", () => {
      state.aec = ui.aec.checked;
      persistSettings(state);
      if (state.phase === "streaming") {
        toast(S("يُطبَّق تغيير عزل الصدى عند إعادة بدء الجلسة.", "Echo-cancellation changes apply on session restart."), "info", 5000);
      }
    });
  }

  if (ui.voiceprintEnabled) {
    ui.voiceprintEnabled.checked = state.settings.voiceprint_enabled;
    ui.voiceprintEnabled.addEventListener("change", () => {
      state.settings.voiceprint_enabled = ui.voiceprintEnabled.checked;
      pushSettings(state, ui);
      persistSettings(state);
      renderSpeakerBadge(state, ui);
    });
  }

  if (ui.waitSilence) {
    ui.waitSilence.checked = state.waitForSilence;
    ui.waitSilence.addEventListener("change", () => {
      state.waitForSilence = ui.waitSilence.checked;
      if (!state.waitForSilence) {
        if (state.utt && state.utt.chunks.length > 0 && state.outCtx) {
          flushUtterance(state, ui);
        } else {
          resetUttState(state);
        }
      } else {
        resetUttState(state);
      }
      renderBehaviorHints(state, ui);
      persistSettings(state);
    });
  }

  if (ui.interruptOnSpeak) {
    ui.interruptOnSpeak.checked = state.interruptOnSpeak;
    ui.interruptOnSpeak.addEventListener("change", () => {
      state.interruptOnSpeak = ui.interruptOnSpeak.checked;
      renderBehaviorHints(state, ui);
      persistSettings(state);
    });
  }

  if (ui.autoReconnect) {
    ui.autoReconnect.checked = state.autoReconnect;
    ui.autoReconnect.addEventListener("change", () => {
      state.autoReconnect = ui.autoReconnect.checked;
      persistSettings(state);
    });
  }

  if (ui.pttMode) {
    ui.pttMode.checked = state.pttMode;
    ui.pttMode.addEventListener("change", () => {
      state.pttMode = ui.pttMode.checked;
      setMuted(state, ui, state.pttMode && !state.pttHold);
      persistSettings(state);
    });
  }

  if (ui.muteBtn) {
    ui.muteBtn.addEventListener("click", () => setMuted(state, ui, !state.muted));
  }
  if (ui.pttBtn) {
    ui.pttBtn.addEventListener("pointerdown", (ev) => {
      if (ev.button !== 0) return;
      try { ui.pttBtn.setPointerCapture?.(ev.pointerId); } catch { /* capture اختياري */ }
      setPttHold(state, ui, true);
    });
    ui.pttBtn.addEventListener("pointerup", () => setPttHold(state, ui, false));
    ui.pttBtn.addEventListener("pointercancel", () => setPttHold(state, ui, false));
  }
  if (ui.abBtn) {
    ui.abBtn.addEventListener("pointerdown", (ev) => {
      if (ev.button !== 0) return;
      try { ui.abBtn.setPointerCapture?.(ev.pointerId); } catch { /* capture اختياري */ }
      setAbHold(state, ui, true);
    });
    ui.abBtn.addEventListener("pointerup", () => setAbHold(state, ui, false));
    ui.abBtn.addEventListener("pointercancel", () => setAbHold(state, ui, false));
  }
  if (ui.recBtn) ui.recBtn.addEventListener("click", () => toggleRecording(state, ui));

  if (ui.strictIsolation) {
    ui.strictIsolation.checked = state.settings.strict_isolation;
    ui.strictIsolation.addEventListener("change", () => {
      state.settings.strict_isolation = ui.strictIsolation.checked;
      pushSettings(state, ui);
      persistSettings(state);
      renderSpeakerBadge(state, ui);
    });
  }

  if (ui.btnEnroll) {
    ui.btnEnroll.addEventListener("click", () => openEnrollModal(state, ui));
  }
  if (ui.btnEnrollClear) {
    ui.btnEnrollClear.addEventListener("click", async () => {
      const ok = await confirmDialog({
        title: S("إلغاء تحديد البصمة الحالية؟", "Unselect current voiceprint?"),
        message: S("سيُزال التحديد النشط (تبقى البصمات المحفوظة في قاعدة البيانات متاحة لإعادة الاستخدام).", "The active voiceprint selection will be cleared (saved voiceprints remain in SQLite for reuse)."),
        confirmText: S("إلغاء التحديد", "Unselect"),
        cancelText: S("إلغاء", "Cancel"),
        danger: true,
      });
      if (!ok) return;
      try { await post("/realtime/voiceprints/deactivate"); } catch { /* ignore */ }
      saveSpeakerProfile(null);
      state.settings.speaker_profile = null;
      state.activeVoiceprintId = null;
      if (ui.vpSelect) ui.vpSelect.value = "";
      if (ui.btnVpDelete) ui.btnVpDelete.disabled = true;
      pushSettings(state, ui);
      renderSpeakerBadge(state, ui);
      toast(S("تم إلغاء تحديد البصمة النشطة.", "Active voiceprint cleared."), "info", 4000);
    });
  }
  if (ui.vpSelect) {
    ui.vpSelect.addEventListener("change", async () => {
      const rawId = ui.vpSelect.value;
      if (!rawId) {
        try { await post("/realtime/voiceprints/deactivate"); } catch { /* ignore */ }
        saveSpeakerProfile(null);
        state.settings.speaker_profile = null;
        state.activeVoiceprintId = null;
        if (ui.btnVpDelete) ui.btnVpDelete.disabled = true;
        pushSettings(state, ui);
        renderSpeakerBadge(state, ui);
        return;
      }
      try {
        const res = await post(`/realtime/voiceprints/${encodeURIComponent(rawId)}/activate`);
        if (res && res.item) {
          state.activeVoiceprintId = res.item.id;
          state.settings.speaker_profile = res.item.profile;
          saveSpeakerProfile(res.item.profile);
          state.settings.voiceprint_enabled = true;
          if (ui.voiceprintEnabled) ui.voiceprintEnabled.checked = true;
          if (ui.btnVpDelete) ui.btnVpDelete.disabled = false;
          persistSettings(state);
          pushSettings(state, ui);
          renderSpeakerBadge(state, ui);
          toast(`${S("تم تفعيل البصمة المحفوظة", "Activated saved voiceprint")}: ${res.item.name}`, "ok", 4000);
        }
      } catch (err) {
        toast(err?.message || S("تعذّر تحميل البصمة من قاعدة البيانات", "Failed to load voiceprint"), "error");
      }
    });
  }
  if (ui.btnVpDelete) {
    ui.btnVpDelete.addEventListener("click", async () => {
      const id = ui.vpSelect ? ui.vpSelect.value : "";
      if (!id) return;
      const ok = await confirmDialog({
        title: S("حذف البصمة من قاعدة البيانات؟", "Delete voiceprint from database?"),
        message: S("سيتم حذف هذه البصمة نهائيًا من قاعدة بيانات SQLite.", "This voiceprint will be permanently deleted from SQLite."),
        confirmText: S("حذف نهائي", "Delete"),
        cancelText: S("إلغاء", "Cancel"),
        danger: true,
      });
      if (!ok) return;
      try {
        await del(`/realtime/voiceprints/${encodeURIComponent(id)}`);
        if (String(state.activeVoiceprintId) === String(id)) {
          saveSpeakerProfile(null);
          state.settings.speaker_profile = null;
          state.activeVoiceprintId = null;
          pushSettings(state, ui);
        }
        await refreshVoiceprints(state, ui);
        renderSpeakerBadge(state, ui);
        toast(S("تم حذف البصمة من قاعدة البيانات.", "Voiceprint deleted from database."), "info", 4000);
      } catch (err) {
        toast(err?.message || S("تعذّر حذف البصمة", "Failed to delete voiceprint"), "error");
      }
    });
  }

  ui.blockMs.addEventListener("change", () => {
    state.blockMs = Number(ui.blockMs.value) || 160;
    persistSettings(state);
    if (state.phase === "streaming" || state.phase === "connecting") {
      toast(S(`حجم الكتلة الجديد (${state.blockMs} ms) سيُطبَّق عند إعادة بدء البث.`, `New block size (${state.blockMs} ms) applies on stream restart.`), "info", 6000);
    }
  });

  ui.presetBest.addEventListener("click", () => {
    const rec = state.hf?.recommended || state.info?.recommended || {
      pitch_shift: 0, index_rate: 0.88, rms_mix_rate: 0.25, f0_method: "rmvpe",
    };
    applyRecommended(state, ui, rec, { quiet: false });
  });
  ui.presetNeutral.addEventListener("click", () => {
    applyRecommended(state, ui, {
      pitch_shift: 0, index_rate: 0, rms_mix_rate: 0,
      f0_method: state.settings.f0_method,
      silence_threshold_db: state.settings.silence_threshold_db,
    }, { quiet: false });
  });
}

/* استعادة كل عناصر الواجهة من الحالة المحفوظة */
function restoreSettingsUI(state, ui) {
  for (const p of TONE_PARAMS) {
    const slider = qs(`#rt-${p.id}`);
    const num = qs(`#rt-${p.id}-num`);
    const val = qs(`#rt-${p.id}-val`);
    if (!slider || !num || !val) continue;
    const v = Number(state.settings[p.key]);
    slider.value = String(v);
    num.value = String(v);
    val.textContent = p.fmt(v);
  }
  if (hasOption(ui.f0, state.settings.f0_method)) ui.f0.value = state.settings.f0_method;
  ui.volume.value = String(state.volume);
  ui.volumeVal.textContent = `${Math.round(state.volume * 100)}%`;
  if (hasOption(ui.blockMs, String(state.blockMs))) ui.blockMs.value = String(state.blockMs);
  if (ui.pttMode) ui.pttMode.checked = state.pttMode;
  if (ui.autoReconnect) ui.autoReconnect.checked = state.autoReconnect;
  if (ui.strictIsolation) ui.strictIsolation.checked = state.settings.strict_isolation;
  if (ui.voiceprintEnabled) ui.voiceprintEnabled.checked = state.settings.voiceprint_enabled;
  if (ui.aec) ui.aec.checked = state.aec;
  if (ui.waitSilence) ui.waitSilence.checked = state.waitForSilence;
  if (ui.interruptOnSpeak) ui.interruptOnSpeak.checked = state.interruptOnSpeak;
  if (ui.monitor) ui.monitor.checked = state.monitor;
  renderBehaviorHints(state, ui);
}

function renderBehaviorHints(state, ui) {
  if (ui.waitSilenceHint) {
    ui.waitSilenceHint.textContent = state.waitForSilence
      ? S(
        "الوضع النشط: لن يبدأ إخراج الصوت المستنسخ إلا بعد أن تنتهي من الكلام وتصمت قليلًا (~600ms).",
        "Active: cloned voice waits until you finish speaking and pause briefly (~600ms).",
      )
      : S(
        "الوضع النشط: إخراج لحظي فوري أثناء الكلام (كما هو معتاد).",
        "Active: instant real-time streaming while speaking (default).",
      );
  }
  if (ui.interruptHint) {
    ui.interruptHint.textContent = state.interruptOnSpeak
      ? S(
        "الوضع النشط: إذا تحدثت أثناء خروج الصوت، يتوقف الإخراج فورًا ويلتقط كلامك الجديد.",
        "Active: speaking during playback stops output immediately and captures your new speech.",
      )
      : S(
        "الوضع النشط: يستمر بإخراج الصوت حتى ينتهي، ويكتم الميكروفون مؤقتًا أثناء الإخراج حتى لا يعيد إدخاله.",
        "Active: output continues to completion while muting the mic so speaker audio is not re-captured.",
      );
  }
}

function setToneUI(ui, p, v) {
  const refs = ui[p.id];
  if (!refs) return;
  refs.slider.value = String(v);
  refs.num.value = String(v);
  refs.val.textContent = p.fmt(v);
}

/* كتم/دفع للكلام/مقارنة A-B: كلها إرسال أصفار أم إشارة + تحكم مكاسب مرئي */
function setMuted(state, ui, muted) {
  state.muted = muted;
  if (ui.muteBtn) {
    ui.muteBtn.setAttribute("aria-pressed", muted ? "true" : "false");
    ui.muteBtn.classList.toggle("danger", muted);
    ui.muteBtn.replaceChildren(
      icon(muted ? "micOff" : "mic", 14),
      document.createTextNode(muted ? ` ${S("إلغاء الكتم", "Unmute")}` : ` ${S("كتم الميكروفون", "Mute mic")}`),
    );
  }
  logEvt(state, ui, muted ? S("كُتم الميكروفون", "Mic muted") : S("أُلغي الكتم", "Mic unmuted"), muted ? "warn" : "ok");
}

function setPttHold(state, ui, hold) {
  if (state.pttHold === hold) return;
  state.pttHold = hold;
  if (ui.pttBtn) {
    ui.pttBtn.setAttribute("aria-pressed", hold ? "true" : "false");
    ui.pttBtn.classList.toggle("success", hold);
  }
}

function setAbHold(state, ui, hold) {
  if (state.abHold === hold) return;
  state.abHold = hold;
  if (ui.abBtn) {
    ui.abBtn.setAttribute("aria-pressed", hold ? "true" : "false");
    ui.abBtn.classList.toggle("primary", hold);
  }
  if (state.outCtx && state.outGain && state.monGain) {
    const t = state.outCtx.currentTime;
    // crossfade 20ms بين المحوّل والأصلي — لا نقرة
    state.outGain.gain.setTargetAtTime(hold ? 0 : state.volume, t, 0.01);
    state.monGain.gain.setTargetAtTime(hold ? 1 : (state.monitor ? 1 : 0), t, 0.01);
  }
}

function applyRecommended(state, ui, rec, { quiet = false } = {}) {
  if (!rec) return;
  for (const p of TONE_PARAMS) {
    if (rec[p.key] === undefined || rec[p.key] === null) continue;
    const v = clamp(Number(rec[p.key]), p.min, p.max);
    state.settings[p.key] = v;
    setToneUI(ui, p, v);
  }
  if (rec.f0_method && hasOption(ui.f0, rec.f0_method)) {
    state.settings.f0_method = rec.f0_method;
    ui.f0.value = rec.f0_method;
  }
  pushSettings(state, ui);
  persistSettings(state);
  if (!quiet) toast(S("طُبِّق الإعداد الموصى به لنموذج الصوت العراقي.", "Recommended preset for the Iraqi voice model applied."), "ok");
}

/* إرسال إطار settings مع خنق خفيف */
function pushSettings(state, ui) {
  if (state.phase === "streaming" && state.ws) {
    state._pushQueued = true;
    if (state._pushTimer) return;
    state._pushTimer = setTimeout(() => {
      state._pushTimer = null;
      if (state._pushQueued && state.phase === "streaming" && state.ws) {
        state._pushQueued = false;
        state.ws.sendText({ type: "settings", settings: settingsPayload(state) });
      }
    }, PUSH_MIN_MS);
  }
}

function settingsPayload(state) {
  return {
    pitch_shift: state.settings.pitch_shift,
    index_rate: state.settings.index_rate,
    f0_method: state.settings.f0_method,
    rms_mix_rate: state.settings.rms_mix_rate,
    silence_threshold_db: state.settings.silence_threshold_db,
    strict_isolation: state.settings.strict_isolation,
    voiceprint_enabled: state.settings.voiceprint_enabled,
    speaker_profile: state.settings.speaker_profile || null,
  };
}

/* حفظ/استعادة الإعدادات (localStorage — مقاوم للحجب) */
function persistSettings(state) {
  saveLocal(SETTINGS_KEY, {
    blockMs: state.blockMs,
    pitch_shift: state.settings.pitch_shift,
    index_rate: state.settings.index_rate,
    rms_mix_rate: state.settings.rms_mix_rate,
    f0_method: state.settings.f0_method,
    silence_threshold_db: state.settings.silence_threshold_db,
    strict_isolation: state.settings.strict_isolation,
    voiceprint_enabled: state.settings.voiceprint_enabled,
    volume: state.volume,
    monitor: state.monitor,
    aec: state.aec,
    waitForSilence: state.waitForSilence,
    interruptOnSpeak: state.interruptOnSpeak,
    autoReconnect: state.autoReconnect,
    pttMode: state.pttMode,
  });
}

function loadSavedSettings() {
  const v = loadLocal(SETTINGS_KEY, null);
  return v && typeof v === "object" ? v : {};
}

/* ============================== لوحة المفاتيح (PTT/Mute/AB) ============================== */

function bindKeyboard(state, ui) {
  if (state.keyboardOn) return;
  state.keyboardOn = true;
  state._kd = (ev) => {
    if (ev.repeat) return;
    if (ev.code === "Space") {
      if (isTypingTarget(ev.target)) return;
      ev.preventDefault();
      setPttHold(state, ui, true);
    } else if (ev.key === "m" || ev.key === "M") {
      if (isTypingTarget(ev.target)) return;
      setMuted(state, ui, !state.muted);
    } else if (ev.code === "KeyB") {
      if (isTypingTarget(ev.target)) return;
      setAbHold(state, ui, true);
    }
  };
  state._ku = (ev) => {
    if (ev.code === "Space") setPttHold(state, ui, false);
    else if (ev.code === "KeyB") setAbHold(state, ui, false);
  };
  state._kb = () => { setPttHold(state, ui, false); setAbHold(state, ui, false); };
  window.addEventListener("keydown", state._kd);
  window.addEventListener("keyup", state._ku);
  window.addEventListener("blur", state._kb);
}

function unbindKeyboard(state) {
  if (!state.keyboardOn) return;
  state.keyboardOn = false;
  window.removeEventListener("keydown", state._kd);
  window.removeEventListener("keyup", state._ku);
  window.removeEventListener("blur", state._kb);
}

function isTypingTarget(t) {
  return t instanceof HTMLInputElement || t instanceof HTMLTextAreaElement
    || t instanceof HTMLSelectElement || t?.isContentEditable
    || (t instanceof HTMLElement && t.closest?.("button"));
}

/* ============================== اختيار الأجهزة ============================== */

function wireDeviceSelectors(ui) {
  if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return null;
  const refresh = async () => {
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      fillSelect(ui.micSelect, devices.filter((d) => d.kind === "audioinput"), S("ميكروفون", "Mic"));
      fillSelect(ui.outSelect, devices.filter((d) => d.kind === "audiooutput"), S("مخرج", "Output"));
    } catch { /* permission not granted yet — default device used */ }
  };
  refresh();
  navigator.mediaDevices.addEventListener?.("devicechange", refresh);
  return () => navigator.mediaDevices.removeEventListener?.("devicechange", refresh);
}

function fillSelect(select, devices, label) {
  if (!select) return;
  const current = select.value;
  const options = [el("option", { value: "" }, [S("الافتراضي للنظام", "System default")])];
  for (const d of devices) {
    const name = d.label || `${label} ${(d.deviceId || "").slice(0, 8)}`;
    options.push(el("option", { value: d.deviceId }, [name]));
  }
  clear(select);
  select.append(...options);
  select.value = options.some((o) => o.value === current) ? current : "";
}

async function attachOutputSink(outCtx, ui, state = null) {
  const deviceId = ui.outSelect ? ui.outSelect.value : "";
  try {
    if (typeof outCtx.setSinkId === "function") {
      await outCtx.setSinkId(deviceId || "");
      if (state) state.sinkFailed = false;
    } else {
      return;
    }
  } catch (err) {
    if (state) state.sinkFailed = true;
    toast(`${S("تعذّر اختيار جهاز الإخراج", "Could not select the output device")} (${err?.message || err}) — ${S("سيستخدم الافتراضي", "falling back to default")}.`, "warn");
    try { await outCtx.setSinkId(""); } catch { /* default already active */ }
  }
}

/* ============================== صحة التشغيل ============================== */

async function testSpeaker(state, ui) {
  /* عند وجود جلسة نشطة: اختبر نفس مسار الصوت (outGain → limiter → destination) */
  if (state.outCtx && state.outGain) {
    const ok = await resumeOutCtx(state, ui);
    if (ok && state.outCtx.state === "running") {
      playTestTone(state.outCtx, state.outGain);
      toast(S("نغمة الاختبار تعمل الآن عبر نفس مسار الصوت — إن لم تسمعها فالمشكلة في جهاز/مستوى الإخراج وليست في البث.", "The test tone is playing through the same audio path — if you can't hear it, the issue is the output device/level, not the stream."), "info", 8000);
      return;
    }
    state.outCtxSuspendedWarned = true;
    renderPlaybackAlert(state, ui);
    toast(S("فشل اختبار المكبر: سياق الصوت معلّق — اضغط زر «تفعيل الصوت» أو انقر بالصفحة أولًا.", "Speaker test failed: audio context suspended — press “Enable audio” or click the page first."), "error", 9000);
    return;
  }
  /* بلا جلسة: سياق مؤقت مستقل بالسلسلة نفسها (مكسب + مقيد ناعم) */
  let ctx = null;
  try { ctx = new AudioContext(); } catch {
    toast(S("تعذّر إنشاء سياق الصوت في هذا المتصفح.", "Cannot create an audio context in this browser."), "error");
    return;
  }
  try { if (ctx.state === "suspended") await ctx.resume(); } catch { /* gesture-bound */ }
  if (ctx.state !== "running") {
    toast(S("سياق الصوت معلّق (سياسة التشغيل التلقائي) — انقر بالصفحة ثم أعد المحاولة.", "Audio context suspended (autoplay policy) — click the page and retry."), "error", 9000);
    try { await ctx.close(); } catch { /* ignore */ }
    return;
  }
  const gain = ctx.createGain();
  gain.gain.value = 0.9;
  const limiter = makeLimiter(ctx);
  gain.connect(limiter);
  limiter.connect(ctx.destination);
  playTestTone(ctx, gain);
  setTimeout(() => { try { ctx.close(); } catch { /* ignore */ } }, 1500);
  toast(S("نغمة الاختبار تعمل الآن (440Hz خلال مقيد الخرج) — إن لم تسمعها فافحص مستوى صوت النظام.", "The test tone is playing (440Hz through the output limiter) — if you can't hear it, check your system volume."), "info", 8000);
}

function makeLimiter(ctx) {
  // مقيد ناعم قبل الوجهة: threshold -6dB، knee صغيرة، ratio 20 (limiter نمطي)
  const limiter = ctx.createDynamicsCompressor();
  limiter.threshold.value = -6;
  limiter.knee.value = 3;
  limiter.ratio.value = 20;
  limiter.attack.value = 0.003;
  limiter.release.value = 0.15;
  return limiter;
}

function playTestTone(ctx, destinationNode) {
  const sr = ctx.sampleRate;
  const dur = 0.5;
  const n = Math.round(sr * dur);
  const buf = ctx.createBuffer(1, n, sr);
  const data = buf.getChannelData(0);
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    const env = Math.min(1, t / 0.03) * Math.max(0, 1 - Math.max(0, t - (dur - 0.05)) / 0.05);
    data[i] = 0.35 * Math.sin(2 * Math.PI * 440 * t) * env;
  }
  const src = ctx.createBufferSource();
  src.buffer = buf;
  src.connect(destinationNode);
  src.start();
}

async function resumeOutCtx(state, ui) {
  const ctx = state.outCtx;
  if (!ctx) return false;
  if (ctx.state === "running") return true;
  try { await ctx.resume(); } catch { /* gesture-bound */ }
  await new Promise((r) => setTimeout(r, 60));
  return ctx.state === "running";
}

async function checkPlaybackHealth(state, ui) {
  const ctx = state.outCtx;
  if (!ctx || state.phase !== "streaming") return;
  if (ctx.state !== "suspended") return;
  const ok = await resumeOutCtx(state, ui);
  if (!ok && !state.outCtxSuspendedWarned) {
    state.outCtxSuspendedWarned = true;
    renderPlaybackAlert(state, ui);
  }
}

function renderPlaybackAlert(state, ui) {
  const box = qs("#rt-playback-alert");
  if (!box) return;
  clear(box);
  box.classList.remove("hidden");
  const ctx = state.outCtx;
  const issues = [];
  if (ctx && ctx.state === "suspended") issues.push(S("سياق الصوت في المتصفح معلّق (autoplay) — اضغط زر «تفعيل الصوت»", "The browser audio context is suspended (autoplay) — press “Enable audio”"));
  if (state.volume <= 0.001) issues.push(S("مستوى حجم الخرج = 0 — ارفعه من لوحة المعاملات", "Output gain is 0 — raise it in the parameters panel"));
  if (state.sinkFailed) issues.push(S("جهاز الإخراج المختار غير صالح — عاد الصوت للجهاز الافتراضي", "The selected output device is invalid — audio fell back to the default device"));
  if (!issues.length) { box.classList.add("hidden"); return; }
  box.append(el("div", { class: "notice warn" }, [
    icon("alert", 17),
    el("div", {}, [
      el("p", { style: "font-weight:700;margin:0 0 4px" }, [S("⚠ الصوت المحوّل لا يُسمع الآن", "⚠ The converted audio is silent right now")]),
      ...issues.map((t) => el("p", { class: "small", style: "margin:2px 0" }, [t])),
      el("button", {
        class: "btn primary sm", type: "button",
        onclick: async () => {
          const ok = await resumeOutCtx(state, ui);
          if (ok) {
            state.outCtxSuspendedWarned = false;
            box.classList.add("hidden");
            toast(S("تفعّل الصوت — أكمل الكلام وستسمع الخامة فورًا.", "Audio enabled — keep talking and you'll hear the output instantly."), "ok");
          } else {
            toast(S("ما زال السياق معلّقًا — انقر في أي مكان بالصفحة ثم أعد المحاولة، أو استخدم متصفحًا آخر.", "The context is still suspended — click anywhere on the page and retry, or try another browser."), "error", 9000);
          }
        },
      }, [icon("speaker", 14), ` ${S("تفعيل الصوت", "Enable audio")}`]),
    ]),
  ]));
}

/* ============================== دورة حياة الجلسة ============================== */

async function startSession(state, ui) {
  if (state.phase === "connecting" || state.phase === "streaming") return;
  const modelName = ui.model.value;
  if (!modelName) {
    toast(S("اختر نموذجًا يدعم f0 أولًا — أو نزّل النموذج الافتراضي من أعلى الصفحة.", "Pick an f0 model first — or download the default model at the top of the page."), "warn");
    return;
  }
  setUnloadGuard(S("بث لحظي نشط — إغلاق الصفحة سيقطع المكالمة", "live stream active — closing the page will drop the call"));
  state.lastError = null;
  state.blocksSent = 0;
  state.blocksReceived = 0;
  state.serverBlocks = 0;
  state.rttHistory = [];
  state.serverStats = null;
  state.sinkFailed = false;
  state.zeroVolWarned = false;
  state.underruns = 0;
  state.reconnects = 0;
  state.reconnect.attempts = 0;
  state.bytesIn = 0; state.bytesOut = 0;
  state.evtLog = [];
  state.cliHist = new RingHistory(240);
  state.srvHist = new RingHistory(240);
  state.pingHist = new RingHistory(240);
  state.quality = new ConnQuality();
  renderEvtBox(state, ui);
  const pbAlert = qs("#rt-playback-alert");
  if (pbAlert) { clear(pbAlert); pbAlert.classList.add("hidden"); }
  if (ui.blocksSent) ui.blocksSent.textContent = "0";
  if (ui.blocksRecv) ui.blocksRecv.textContent = "0";
  if (ui.srvBlocks) ui.srvBlocks.textContent = "0";
  if (ui.underruns) ui.underruns.textContent = "0";
  const sessionId = ++state.sessionId;
  const alive = () => state.sessionId === sessionId && (state.phase === "connecting" || state.phase === "streaming");
  setPhase(state, ui, "connecting", `${S("جارٍ الاتصال والتحميل", "Connecting & loading")} — ${modelName}`);
  logEvt(state, ui, `${S("بدء الجلسة", "Session start")}: ${modelName}`, "info");

  state.outCtx = new AudioContext();
  state.outCtxSuspendedWarned = false;
  state.outCtx.setSinkId?.("")?.catch?.(() => {});
  resumeOutCtx(state, ui);
  if (state.outCtx.state === "suspended") {
    state.outCtx.resume().then(() => checkPlaybackHealth(state, ui)).catch(() => {});
  }
  state.nextTime = 0;
  state.nextTimeMon = 0;
  state.speakerBusyUntil = 0;
  state.isPlayingUtterance = false;
  state.activeSources = new Set();
  resetUttState(state);
  state.outGain = state.outCtx.createGain();
  state.outGain.gain.value = state.volume;
  state.limiter = makeLimiter(state.outCtx);
  state.outGain.connect(state.limiter);
  state.limiter.connect(state.outCtx.destination);
  state.monGain = state.outCtx.createGain();
  state.monGain.gain.value = state.monitor ? 1.0 : 0.0;
  state.monGain.connect(state.outCtx.destination);
  // محللات مرئية (taps): خرج المحوّل من سياق الخرج، ودخل الميكروفون من سياق الدخل
  state.analyserOut = state.outCtx.createAnalyser();
  state.analyserOut.fftSize = 1024;
  state.outGain.connect(state.analyserOut);
  state.scopeOut = new Scope(ui.waveOut, { color: "#34d399" });
  state.scopeOut.attach(state.analyserOut);

  let stream;
  const micId = ui.micSelect ? ui.micSelect.value : "";
  const audioConstraints = {
    echoCancellation: Boolean(state.aec),
    noiseSuppression: Boolean(state.aec),
    autoGainControl: false,
    channelCount: 1,
  };
  if (micId) audioConstraints.deviceId = { exact: micId };
  try {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error(S("المتصفح لا يدعم التقاط الميكروفون", "This browser does not support microphone capture"));
    }
    stream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraints });
  } catch (err) {
    const why = err?.name === "NotAllowedError"
      ? S("الإذن مرفوض من المتصفح", "permission denied by the browser")
      : (err?.message || err?.name || S("خطأ غير معروف", "unknown error"));
    fail(state, ui, `${S("تعذّر الوصول إلى الميكروفون", "Cannot access the microphone")}: ${why}`);
    return;
  }
  if (!alive()) { for (const t of stream.getAudioTracks()) t.stop(); teardownSession(state, ui); return; }
  state.stream = stream;
  state.startedAt = performance.now();
  state.lastBytesAt = performance.now();

  try {
    state.inCtx = new AudioContext({ sampleRate: INPUT_RATE });
  } catch {
    state.inCtx = new AudioContext();
  }
  if (state.inCtx.state === "suspended") { try { await state.inCtx.resume(); } catch { /* gesture-bound */ } }
  if (!alive()) { teardownSession(state, ui); return; }
  const inRate = state.inCtx.sampleRate;

  // محلل الدخل يجب أن ينتمي لسياق الدخل (لا يجوز وصل عقد بين سياقين)
  state.analyserIn = state.inCtx.createAnalyser();
  state.analyserIn.fftSize = 1024;
  state.scopeIn = new Scope(ui.waveIn, { color: "#60a5fa" });
  state.scopeIn.attach(state.analyserIn);

  resumeOutCtx(state, ui);
  await attachOutputSink(state.outCtx, ui, state);
  if (!alive()) { teardownSession(state, ui); return; }

  try {
    state.workletUrl = URL.createObjectURL(new Blob([WORKLET_CODE], { type: "application/javascript" }));
    await state.inCtx.audioWorklet.addModule(state.workletUrl);
    if (!alive()) { teardownSession(state, ui); return; }
    state.workletNode = new AudioWorkletNode(state.inCtx, "ivs-block", {
      processorOptions: { blockMs: state.blockMs },
      numberOfInputs: 1, numberOfOutputs: 0, channelCount: 1,
    });
  } catch (err) {
    fail(state, ui, `${S("تعذّر تشغيل معالج الصوت (AudioWorklet)", "Cannot start the audio processor (AudioWorklet)")}: ${err?.message || err}`);
    return;
  }
  state.micSource = state.inCtx.createMediaStreamSource(stream);
  if (typeof state.inCtx.createBiquadFilter === "function") {
    const hpf = state.inCtx.createBiquadFilter();
    hpf.type = "highpass";
    hpf.frequency.value = 100;
    hpf.Q.value = 0.707;
    const lpf = state.inCtx.createBiquadFilter();
    lpf.type = "lowpass";
    lpf.frequency.value = 7200;
    lpf.Q.value = 0.707;
    state.micFilter = hpf;
    state.micLowpass = lpf;
    state.micSource.connect(hpf);
    hpf.connect(lpf);
    lpf.connect(state.workletNode);
    // محلل الدخل يتغذى من نفس الإشارة المرشّحة
    lpf.connect(state.analyserIn);
  } else {
    state.micFilter = null;
    state.micLowpass = null;
    state.micSource.connect(state.workletNode);
    state.micSource.connect(state.analyserIn);
  }

  const track = stream.getAudioTracks()[0];
  if (track) track.addEventListener("ended", () => {
    if (state.phase === "streaming" || state.phase === "connecting") {
      fail(state, ui, S("انقطع الميكروفون (توقف المسار) — تحقق من الجهاز ثم أعد المحاولة.", "The microphone dropped (track ended) — check the device and retry."));
    }
  });

  state.jitter = new JitterAdaptor({ blockSec: state.blockMs / 1000, prerollBlocks: 2 });

  state.workletNode.port.onmessage = (ev) => {
    const block = ev.data;
    if (!(block instanceof Float32Array)) return;

    const now = performance.now();
    const rms = rmsOf(block);
    const inDb = 20 * Math.log10(rms + 1e-9);
    // كتم يدوي أو وضع PTT دون ضغط: أرسل صمتًا (يحفظ استمرارية الخادم)
    const txSilent = state.muted || (state.pttMode && !state.pttHold);
    const speakerAudible = Boolean(state.outCtx && state.outCtx.currentTime < state.speakerBusyUntil);
    const speakerMuteMic = !state.interruptOnSpeak && speakerAudible;

    // إذا فُعّل إيقاف الإخراج عند التحدث: أوقف أي إخراج جارٍ فورًا عند رصد كلام جديد
    if (state.interruptOnSpeak && !txSilent && inDb >= state.settings.silence_threshold_db) {
      if (state.isPlayingUtterance || (state.waitForSilence && speakerAudible)) {
        stopActivePlayback(state);
        if (now - (state.lastBargeInLogAt || 0) > 800) {
          state.lastBargeInLogAt = now;
          logEvt(state, ui, S("تم إيقاف الإخراج فورًا لبدء كلام جديد", "Output stopped immediately for new speech"), "info");
        }
      }
    }

    let activeBlock = (speakerMuteMic || txSilent) ? new Float32Array(block.length) : block;

    updateMeter(ui, "in", rms);

    // وضع الانتظار حتى انتهاء الكلام وصمت قليل: تتبّع بداية ونهاية الجملة
    if (state.waitForSilence) {
      if (speakerMuteMic || txSilent) {
        if (state.utt.speaking) {
          if (state.utt.chunks.length) flushUtterance(state, ui);
          else resetUttState(state);
        }
      } else {
        const gateDb = state.settings.silence_threshold_db;
        if (!state.utt.speaking) {
          if (inDb >= gateDb) {
            state.utt.speaking = true;
            state.utt.lastSpeechAt = now;
            state.utt.readyToFlushAt = 0;
          }
        } else if (inDb >= gateDb - 4) {
          state.utt.lastSpeechAt = now;
          state.utt.readyToFlushAt = 0;
        } else {
          const silenceMs = now - state.utt.lastSpeechAt;
          const waitMs = Math.max(550, state.blockMs * 2);
          if (silenceMs >= waitMs) {
            if (state.utt.readyToFlushAt === 0) {
              state.utt.readyToFlushAt = now + Math.min(260, state.blockMs);
            }
            if (now >= state.utt.readyToFlushAt || state.pendingTs.length === 0) {
              flushUtterance(state, ui);
            }
          }
        }
      }
    }

    // مسار المراقبة/مقارنة A-B: جدولة الصوت الأصلي عبر monGain
    if ((state.monitor || state.abHold) && state.outCtx && state.monGain && !speakerMuteMic) {
      const ctx = state.outCtx;
      if (ctx.state === "suspended") ctx.resume().catch(() => {});
      const outRate = ctx.sampleRate;
      let mon = activeBlock;
      if (inRate !== outRate) mon = resampleLinear(activeBlock, inRate, outRate);
      const buf = ctx.createBuffer(1, mon.length, outRate);
      buf.copyToChannel(mon, 0);
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.connect(state.monGain);
      const blockSec = buf.duration;
      if (state.nextTimeMon === 0 || state.nextTimeMon < ctx.currentTime + 0.004) {
        state.nextTimeMon = ctx.currentTime + PREQUEUE_BLOCKS * blockSec;
      }
      src.start(state.nextTimeMon);
      state.nextTimeMon += blockSec;
    }

    let pcm = activeBlock;
    if (inRate !== INPUT_RATE) pcm = resampleLinear(activeBlock, inRate, INPUT_RATE);
    if (state.recorder && !txSilent) state.recorder.push("dry", resampleLinear(activeBlock, inRate, state.outCtx.sampleRate));
    const int16 = floatToInt16(pcm);
    if (state.ws && state.ws.readyState() === WebSocket.OPEN) {
      const wsBuffered = state.ws.socket?.bufferedAmount || 0;
      if (wsBuffered > 98304) return;
      state.pendingTs.push(performance.now());
      if (state.pendingTs.length > 8) state.pendingTs.shift();
      state.blocksSent += 1;
      state.bytesOut += int16.byteLength;
      if (ui.blocksSent) ui.blocksSent.textContent = String(state.blocksSent);
      state.ws.sendBinary(int16.buffer);
    }
  };

  bindKeyboard(state, ui);
  openStream(state, ui, modelName, alive);

  // مؤقتات الحياة: إحصاءات كل ثانية، ping كل 5s مع كشف الموت
  state.statsTimer = setInterval(() => {
    if (state.ws && state.phase === "streaming") state.ws.sendText({ type: "stats" });
    renderRates(state, ui);
    if (ui.uptime) ui.uptime.textContent = fmtDur((performance.now() - state.startedAt) / 1000);
  }, STATS_EVERY_MS);
  state.pingTimer = setInterval(() => {
    if (!state.ws || state.phase !== "streaming") return;
    const now = performance.now();
    state.pingSentAt = now;
    state.ws.sendText({ type: "ping", ts: now });
    // مهلة pong: تُقاس منذ آخر pong فعلي أو منذ فتح هذا الاتصال — لا إيجابيات كاذبة
    // عند أول نبضة قبل وصول أول pong (كان الخطأ الأصلي يعيد الاتصال فورًا).
    const anchor = Math.max(state.quality.lastPongAt || 0, state._pongBaseline || 0);
    if (now - anchor > PONG_TIMEOUT_MS) {
      state.quality.notePongTimeout();
      logEvt(state, ui, S("انتهت مهلة النبضة — يُشتبه باتصال ميت", "Ping timed out — dead connection suspected"), "error");
      if (state.autoReconnect) beginReconnect(state, ui, S("انتهت مهلة النبضة (pong)", "Pong timeout"));
    }
  }, PING_EVERY_MS);
  // رسم المرئيات في rAF واحد
  state.drawRaf = requestAnimationFrame(function drawLoop() {
    if (state.phase !== "streaming" && state.phase !== "connecting") return;
    state.scopeIn?.draw();
    state.scopeOut?.draw();
    drawSpectrum(state, ui);
    drawSparkline(ui.sparkCli, Array.from(state.cliHist.toArray()), { budget: state.blockMs, color: "#60a5fa" });
    drawSparkline(ui.sparkSrv, Array.from(state.srvHist.toArray()), { budget: state.blockMs, color: "#34d399" });
    state.drawRaf = requestAnimationFrame(drawLoop);
  });
}

/* فتح WebSocket + كل المعالجات */
function openStream(state, ui, modelName, alive) {
  const ws = openRealtimeWS();
  state.ws = ws;

  ws.onopen = () => {
    // نافذة سماح جديدة لهذا الاتصال: لا يُعتبر الاتصال ميتًا قبل مضي PONG_TIMEOUT_MS
    state._pongBaseline = performance.now();
    ws.sendText({
      type: "start",
      model: modelName,
      settings: settingsPayload(state),
      block_ms: state.blockMs,
    });
  };

  ws.ontext = (msg) => {
    if (!msg || !msg.type) return;
    if (msg.type === "started") {
      if (!alive()) return;
      state.modelSr = msg.sample_rate;
      if (msg.block_ms && BLOCK_MS_CHOICES.includes(Number(msg.block_ms))) {
        state.blockMs = Number(msg.block_ms);
        if (ui.blockMs) ui.blockMs.value = String(state.blockMs);
      }
      setPhase(state, ui, "streaming", `${S("بث نشط", "Streaming")} — ${msg.model || modelName} · ${S("خرج", "output")} ${fmtNum((msg.sample_rate || 0) / 1000, 1)} kHz · ${S("ميزانية", "budget")} ${msg.latency_budget_ms || state.blockMs} ms`);
      toast(S("بدأ البث اللحظي — تكلم في الميكروفون وستسمع صوتك بالخامة العراقية فورًا.", "Live stream started — speak into the mic and hear the Iraqi voice instantly."), "ok");
      ui.model.disabled = true;
      state.reconnect.attempts = 0; // اتصال ناجح → تصفير ميزانية المحاولات
      logEvt(state, ui, `${S("اتصال ناجح — الخادم جاهز", "Connected — server ready")} (${msg.model || modelName})`, "ok");
      const pingNow = performance.now();
      state._pongBaseline = pingNow;
      state.pingSentAt = pingNow;
      ws.sendText({ type: "ping", ts: pingNow });
    } else if (msg.type === "settings_applied") {
      flashApplied(ui);
    } else if (msg.type === "stats") {
      state.serverStats = msg;
      renderServerStats(state, ui, msg);
      renderSpeakerBadge(state, ui, msg);
    } else if (msg.type === "pong") {
      state.serverBlocks = msg.blocks ?? 0;
      if (ui.srvBlocks) ui.srvBlocks.textContent = String(state.serverBlocks);
      const rtt = Number.isFinite(msg.ts)
        ? performance.now() - msg.ts
        : (state.pingSentAt ? performance.now() - state.pingSentAt : 0);
      if (rtt > 0) {
        state.quality.notePong(rtt);
        state.pingHist.push(rtt);
      }
      renderQualityBadge(state, ui);
      renderSpeakerBadge(state, ui, msg);
    } else if (msg.type === "error") {
      fail(state, ui, `${S("خطأ من الخادم", "Server error")}: ${msg.message || S("غير معروف", "unknown")}`);
    }
  };

  ws.onbinary = (buffer) => {
    if (!alive() || !state.outCtx) return;
    const int16 = new Int16Array(buffer);
    if (!int16.length) return;
    state.bytesIn += buffer.byteLength || int16.byteLength;
    let floats = int16ToFloat(int16);
    const ctx = state.outCtx;
    if (ctx.state === "suspended") {
      ctx.resume().then(() => checkPlaybackHealth(state, ui)).catch(() => {});
    }
    const outRate = ctx.sampleRate;
    if (state.modelSr && outRate !== state.modelSr) {
      floats = resampleLinear(floats, state.modelSr, outRate);
    }
    const rms = rmsOf(floats);
    updateMeter(ui, "out", rms);
    if (state.recorder) state.recorder.push("wet", floats);

    const blockSec = floats.length / outRate;
    state.jitter?.noteArrival(performance.now());

    if (state.waitForSilence) {
      if (state.utt.speaking || state.utt.readyToFlushAt > 0 || rms > 0.002) {
        state.utt.chunks.push(floats);
        state.utt.totalSamples += floats.length;
        if (state.utt.totalSamples >= outRate * 45) {
          flushUtterance(state, ui);
        } else if (state.utt.readyToFlushAt > 0 && state.pendingTs.length <= 1) {
          flushUtterance(state, ui);
        }
      } else {
        state.utt.preChunk = rms > 0.0005 ? floats : null;
      }
    } else {
      const skipped = scheduleStreamBlock(state, ui, floats, rms, outRate, blockSec);
      if (skipped) {
        if (state.pendingTs.length) state.pendingTs.shift();
        state.blocksReceived += 1;
        if (ui.blocksRecv) ui.blocksRecv.textContent = String(state.blocksReceived);
        return;
      }
    }

    if (ctx.state === "suspended") checkPlaybackHealth(state, ui);
    if (state.volume <= 0.001 && !state.zeroVolWarned) {
      state.zeroVolWarned = true;
      renderPlaybackAlert(state, ui);
    }

    if (state.pendingTs.length) {
      const sentAt = state.pendingTs.shift();
      const rtt = performance.now() - sentAt;
      state.rttHistory.push(rtt);
      if (state.rttHistory.length > RTT_KEEP) state.rttHistory.shift();
      state.cliHist.push(rtt);
      renderClientStats(state, ui);
      // أبلغ الخادم بالقياس (يُغذّي client_rtt_p95_ms في /realtime/stats)
      if (state.ws && state.ws.readyState() === WebSocket.OPEN && state.blocksReceived % 4 === 0) {
        state.ws.sendText({ type: "rtt", rtt_ms: Math.round(rtt * 10) / 10 });
      }
    }
    state.blocksReceived += 1;
    if (ui.blocksRecv) ui.blocksRecv.textContent = String(state.blocksReceived);
  };

  ws.onclose = (ev) => {
    const code = ev?.code ?? 0;
    const reason = ev?.reason || "";
    if (state.phase === "streaming" || state.phase === "connecting") {
      if (code === 4401) {
        fail(state, ui, S("الرمز غير صالح أو مفقود — أضف الرمز من صفحة الإعدادات ثم أعد المحاولة.", "Invalid or missing token — add it on the Settings page and retry."));
      } else if (state.autoReconnect) {
        beginReconnect(state, ui, `${S("انقطع الاتصال", "Connection lost")} (code ${code})`);
      } else {
        fail(state, ui, `${S("انقطع الاتصال بالخادم", "Server connection lost")} (code ${code}${reason ? ` — ${reason}` : ""}) — ${S("استخدم زر إعادة الاتصال", "use the reconnect button")}.`);
      }
    }
  };
  ws.onerror = () => {
    if (state.phase === "connecting") {
      beginReconnect(state, ui, S("خطأ في اتصال WebSocket", "WebSocket connection error"));
    }
  };
}

function resetUttState(state) {
  state.utt = {
    speaking: false,
    lastSpeechAt: 0,
    readyToFlushAt: 0,
    chunks: [],
    preChunk: null,
    totalSamples: 0,
  };
}

function stopActivePlayback(state) {
  if (state.activeSources) {
    for (const src of state.activeSources) {
      try {
        src.onended = null;
        src.stop();
      } catch { /* already stopped */ }
    }
    state.activeSources.clear();
  }
  state.nextTime = 0;
  state.speakerBusyUntil = 0;
  state.isPlayingUtterance = false;
}

function scheduleStreamBlock(state, ui, floats, rms, outRate, blockSec) {
  const ctx = state.outCtx;
  if (!ctx) return true;

  // تخطي الفائض الصامت إذا تراكم المخزن (تشافي ذاتي للكمون)
  if (state.nextTime > 0 && state.nextTime - ctx.currentTime > Math.max(0.65, 4 * blockSec) && rms < 0.004) {
    return true;
  }

  let needsFadeIn = false;
  if (state.nextTime === 0) {
    state.nextTime = ctx.currentTime + Math.max(0.18, PREQUEUE_BLOCKS * blockSec);
    needsFadeIn = true;
  } else if (state.nextTime < ctx.currentTime + 0.004) {
    // underrun: الفجوة وصلت قبل موعد التشغيل — سجّلها ووسّع الامتصاص
    state.underruns += 1;
    const grew = state.jitter?.noteUnderrun();
    if (ui.underruns) ui.underruns.textContent = String(state.underruns);
    if (grew) logEvt(state, ui, S(`وسّع مخزن الامتصاص إلى ${grew} كتل (underrun)`, `Jitter buffer grew to ${grew} blocks (underrun)`), "warn");
    const gap = ctx.currentTime - state.nextTime;
    state.nextTime = ctx.currentTime + (gap > 0.35
      ? Math.max(0.18, PREQUEUE_BLOCKS * blockSec)
      : Math.max(0.06, 0.75 * blockSec));
    needsFadeIn = true;
  }
  state.jitter?.noteScheduled(state.nextTime - ctx.currentTime);
  if (needsFadeIn) {
    const fadeSamples = Math.min(floats.length, Math.round(outRate * 0.004));
    for (let i = 0; i < fadeSamples; i++) floats[i] *= i / fadeSamples;
  }

  const audioBuffer = ctx.createBuffer(1, floats.length, outRate);
  audioBuffer.copyToChannel(floats, 0);
  const src = ctx.createBufferSource();
  src.buffer = audioBuffer;
  // تصحيح انزلاق تدريجي (drift): playbackRate محدود ±0.5%
  if (state.jitter && state.jitter.driftCorr !== 1) {
    src.playbackRate.value = clamp(state.jitter.driftCorr, 0.995, 1.005);
  }
  src.connect(state.outGain);
  if (state.activeSources) {
    state.activeSources.add(src);
    src.onended = () => state.activeSources?.delete(src);
  }
  src.start(state.nextTime);
  if (rms > 0.012 && state.volume > 0.02) {
    state.speakerBusyUntil = Math.max(state.speakerBusyUntil, state.nextTime + blockSec + 0.14);
  }
  state.nextTime += blockSec;
  return false;
}

function flushUtterance(state, ui) {
  const ctx = state.outCtx;
  const parts = [];
  if (state.utt?.preChunk) parts.push(state.utt.preChunk);
  if (state.utt?.chunks?.length) parts.push(...state.utt.chunks);
  resetUttState(state);
  if (!ctx || !state.outGain || !parts.length) return;

  const outRate = ctx.sampleRate;
  const totalLen = parts.reduce((acc, c) => acc + c.length, 0);
  if (!totalLen) return;
  const merged = new Float32Array(totalLen);
  let off = 0;
  for (const c of parts) {
    merged.set(c, off);
    off += c.length;
  }

  // اقتطاع الصمت الزائد من البداية والنهاية مع هامش أمان 20ms
  let firstIdx = -1;
  let lastIdx = -1;
  let peak = 0;
  for (let i = 0; i < merged.length; i++) {
    const a = Math.abs(merged[i]);
    if (a > peak) peak = a;
    if (a >= 0.0018) {
      if (firstIdx === -1) firstIdx = i;
      lastIdx = i;
    }
  }
  if (firstIdx === -1 || peak < 0.004) return;
  const pad = Math.round(outRate * 0.02);
  const lo = Math.max(0, firstIdx - pad);
  const hi = Math.min(merged.length, lastIdx + 1 + pad);
  const trimmed = merged.slice(lo, hi);
  if (trimmed.length < Math.round(outRate * 0.04)) return;

  const fadeIn = Math.min(trimmed.length, Math.round(outRate * 0.005));
  const fadeOut = Math.min(trimmed.length, Math.round(outRate * 0.012));
  for (let i = 0; i < fadeIn; i++) trimmed[i] *= i / fadeIn;
  for (let i = 0; i < fadeOut; i++) trimmed[trimmed.length - 1 - i] *= i / fadeOut;

  const audioBuffer = ctx.createBuffer(1, trimmed.length, outRate);
  audioBuffer.copyToChannel(trimmed, 0);
  const src = ctx.createBufferSource();
  src.buffer = audioBuffer;
  src.connect(state.outGain);
  if (!state.activeSources) state.activeSources = new Set();
  state.activeSources.add(src);
  state.isPlayingUtterance = true;
  src.onended = () => {
    state.activeSources?.delete(src);
    if (!state.activeSources || state.activeSources.size === 0) {
      state.isPlayingUtterance = false;
    }
  };
  const startAt = Math.max(ctx.currentTime + 0.02, state.nextTime || 0);
  src.start(startAt);
  state.nextTime = startAt + audioBuffer.duration;
  state.speakerBusyUntil = Math.max(state.speakerBusyUntil, state.nextTime + 0.14);
}

/* إعادة اتصال أسّية مع jitter (نمط قياسي: base 500ms → max 8s) */
function beginReconnect(state, ui, why) {
  if (state.reconnect.timer) return;
  if (state.reconnect.attempts >= state.reconnect.max) {
    fail(state, ui, `${why} — ${S("نفدت محاولات إعادة الاتصال", "reconnect attempts exhausted")} (${state.reconnect.max}).`);
    return;
  }
  state.reconnect.attempts += 1;
  state.reconnects += 1;
  const attempt = state.reconnect.attempts;
  const base = Math.min(500 * 2 ** (attempt - 1), 8000);
  const delay = base * (0.5 + Math.random() * 0.5);
  setPhase(state, ui, "connecting", `${why} — ${S("إعادة اتصال", "reconnect")} ${attempt}/${state.reconnect.max} ${S("خلال", "in")} ${Math.round(delay / 100) / 10}s`);
  logEvt(state, ui, `${why} — ${S("محاولة", "attempt")} ${attempt}/${state.reconnect.max}`, "warn");
  // أغلق القديم وصفّر الجدولة، أبقِ الميكروفون يعمل
  if (state.ws) { try { state.ws.close(); } catch { /* ignore */ } state.ws = null; }
  state.pendingTs = [];
  stopActivePlayback(state);
  resetUttState(state);
  state.pingSentAt = 0;
  state.reconnect.timer = setTimeout(() => {
    state.reconnect.timer = null;
    if (state.phase !== "connecting") return;
    const modelName = ui.model.value;
    const sessionId = state.sessionId;
    const alive = () => state.sessionId === sessionId && (state.phase === "connecting" || state.phase === "streaming");
    openStream(state, ui, modelName, alive);
  }, delay);
}

/** وميض هادئ بدل التوست المتكرر */
function flashApplied(ui) {
  const node = ui.applied;
  if (!node) return;
  node.style.opacity = "1";
  clearTimeout(node._t);
  node._t = setTimeout(() => { node.style.opacity = "0"; }, 900);
}

/** clean stop (user action or cleanup) — no error UI. */
function stopSession(state, ui) {
  finishRecording(state, ui);
  teardownSession(state, ui);
  setPhase(state, ui, "idle", S("أُوقفت الجلسة.", "Session stopped."));
}

/** stop + show bilingual error with reconnect button. */
function fail(state, ui, message) {
  finishRecording(state, ui);
  teardownSession(state, ui);
  state.lastError = message;
  setPhase(state, ui, "error", message);
  logEvt(state, ui, message, "error");
  toast(message, "error", 9000);
}

/** closes everything without touching the phase UI. */
function teardownSession(state, ui) {
  setUnloadGuard("");
  state.sessionId = (state.sessionId || 0) + 1;
  if (state._pushTimer) { clearTimeout(state._pushTimer); state._pushTimer = null; }
  state._pushQueued = false;
  if (state.reconnect.timer) { clearTimeout(state.reconnect.timer); state.reconnect.timer = null; }
  if (state.statsTimer) { clearInterval(state.statsTimer); state.statsTimer = null; }
  if (state.pingTimer) { clearInterval(state.pingTimer); state.pingTimer = null; }
  if (state.drawRaf) { cancelAnimationFrame(state.drawRaf); state.drawRaf = null; }
  if (state.ws) {
    const ws = state.ws;
    ws.onclose = null; ws.ontext = null; ws.onbinary = null; ws.onerror = null;
    ws.close();
    state.ws = null;
  }
  if (state.micSource) { try { state.micSource.disconnect(); } catch { /* ignore */ } state.micSource = null; }
  if (state.micFilter) { try { state.micFilter.disconnect(); } catch { /* ignore */ } state.micFilter = null; }
  if (state.micLowpass) { try { state.micLowpass.disconnect(); } catch { /* ignore */ } state.micLowpass = null; }
  if (state.workletNode) { try { state.workletNode.disconnect(); } catch { /* ignore */ } state.workletNode = null; }
  if (state.stream) { for (const t of state.stream.getAudioTracks()) t.stop(); state.stream = null; }
  if (state.inCtx) { try { state.inCtx.close(); } catch { /* ignore */ } state.inCtx = null; }
  stopActivePlayback(state);
  resetUttState(state);
  if (state.outCtx) { try { state.outCtx.close(); } catch { /* ignore */ } state.outCtx = null; }
  state.outGain = null;
  state.monGain = null;
  state.limiter = null;
  state.analyserIn = null;
  state.analyserOut = null;
  state.scopeIn?.stop(); state.scopeIn = null;
  state.scopeOut?.stop(); state.scopeOut = null;
  if (state.workletUrl) { URL.revokeObjectURL(state.workletUrl); state.workletUrl = null; }
  state.pendingTs = [];
  state.nextTime = 0;
  state.nextTimeMon = 0;
  state.modelSr = null;
  unbindKeyboard(state);
  ui.model.disabled = state.models.length === 0;
  resetMeters(ui);
}

/* ============================== واجهة الطور ============================== */

function setPhase(state, ui, phase, message) {
  state.phase = phase;
  const [label, cls] = PHASE_BADGE[phase] || [phase, "idle"];
  clear(ui.stateLine);
  ui.stateLine.append(
    el("span", { class: `badge ${cls} dot` }, [label]),
    el("span", { class: "small muted" }, [message || ""]),
    ui.quality,
  );
  ui.btnStart.replaceChildren();
  if (phase === "streaming" || phase === "connecting") {
    ui.btnStart.append(icon("stop", 16), document.createTextNode(` ${S("إيقاف البث", "Stop stream")}`));
    ui.btnStart.classList.remove("primary");
    ui.btnStart.classList.add("danger");
  } else {
    ui.btnStart.append(icon("play", 16), document.createTextNode(` ${S("بدء البث اللحظي", "Start streaming")}`));
    ui.btnStart.classList.add("primary");
    ui.btnStart.classList.remove("danger");
  }
  ui.btnStart.disabled = state.models.length === 0;
  renderStatusBox(state, ui);
}

function kvRow(k, v, cls = "") {
  return el("div", { class: "kv-row" }, [
    el("span", { class: "k" }, [k]),
    el("span", { class: `v ${cls}` }, [v]),
  ]);
}

function renderStatusBox(state, ui) {
  const box = ui.statusBox;
  clear(box);
  if (state.phase === "error") {
    const reconnect = el("button", { class: "btn primary", type: "button" }, [icon("refresh", 15), ` ${S("إعادة الاتصال", "Reconnect")}`]);
    reconnect.addEventListener("click", () => startSession(state, ui));
    box.append(
      el("div", { class: "notice danger" }, [
        icon("alert", 17),
        el("p", { style: "margin:0;font-weight:700" }, [state.lastError || S("خطأ غير معروف.", "Unknown error.")]),
      ]),
      el("div", { class: "row tight" }, [
        reconnect,
        el("a", { class: "btn ghost", href: "/settings" }, [S("الإعدادات والرمز", "Settings & token")]),
      ]),
    );
    return;
  }
  if (state.phase === "streaming" || state.phase === "connecting") {
    const engine = state.serverStats?.engine_status;
    box.append(el("div", { class: "kv" }, [
      kvRow(S("معدل خرج النموذج", "Model output rate"), el("span", { class: "latin" }, [`${fmtNum((state.modelSr || 0) / 1000, 1)} kHz`])),
      kvRow(S("حجم الكتلة", "Block size"), el("span", { class: "latin" }, [`${state.blockMs} ms`])),
      kvRow(S("طريقة f0", "f0 method"), el("span", { class: "latin" }, [state.settings.f0_method])),
      kvRow(S("نسبة الفهرس", "Index rate"), el("span", { class: "latin" }, [Number(state.settings.index_rate).toFixed(2)])),
      kvRow(S("حجم الخرج", "Output gain"), el("span", { class: "latin" }, [`${Math.round(state.volume * 100)}%`])),
      kvRow(S("حالة محرك الجلسة", "Session engine"), el("span", { class: "latin" }, [engine ? (ENGINE_LABELS[engine] || engine) : "—"])),
      kvRow(S("إعادة اتصال / انقطاعات", "Reconnects / underruns"), el("span", { class: "latin" }, [`${state.reconnects} / ${state.underruns}`])),
    ]));
    return;
  }
  box.append(el("p", { class: "muted small", style: "margin:0" }, [
    state.phase === "connecting" ? S("جارٍ تجهيز الجلسة…", "Preparing the session…") : S("لا توجد جلسة نشطة.", "No active session."),
  ]));
}

/* ============================== المقاييس والمعدلات ============================== */

function updateMeter(ui, which, rms) {
  const base = which === "in" ? "rt-meter-in" : "rt-meter-out";
  const db = 20 * Math.log10(rms + 1e-9);
  const norm = clamp((db + 60) / 60, 0, 1);
  const fill = document.getElementById(`${base}-fill`);
  const dbEl = document.getElementById(`${base}-db`);
  const peak = document.getElementById(`${base}-peak`);
  if (fill) fill.style.width = `${(norm * 100).toFixed(1)}%`;
  if (dbEl) dbEl.textContent = db <= -60 ? "-inf dB" : `${fmtNum(db, 1)} dB`;
  if (peak) {
    peak.style.insetInlineStart = `${(norm * 100).toFixed(1)}%`;
    peak.style.opacity = norm > 0.02 ? "0.7" : "0";
  }
}

function resetMeters(ui) {
  for (const base of ["rt-meter-in", "rt-meter-out"]) {
    const fill = document.getElementById(`${base}-fill`);
    const peak = document.getElementById(`${base}-peak`);
    const db = document.getElementById(`${base}-db`);
    if (fill) fill.style.width = "0%";
    if (peak) { peak.style.opacity = "0"; peak.style.insetInlineStart = "0%"; }
    if (db) db.textContent = "-inf dB";
  }
  for (const id of ["rt-blocks-sent", "rt-blocks-recv", "rt-srv-blocks", "rt-uptime", "rt-bytes", "rt-underruns"]) {
    const node = document.getElementById(id);
    if (node) node.textContent = "—";
  }
}

function renderRates(state, ui) {
  const now = performance.now();
  const dt = Math.max(0.001, (now - state.lastBytesAt) / 1000);
  state.rateOut = (state.bytesOut - state.lastBytesOut) / dt;
  state.rateIn = (state.bytesIn - state.lastBytesIn) / dt;
  state.lastBytesAt = now;
  state.lastBytesIn = state.bytesIn;
  state.lastBytesOut = state.bytesOut;
  if (ui.bytes) {
    ui.bytes.textContent = `↑ ${fmtKbps(state.rateOut)} · ↓ ${fmtKbps(state.rateIn)}`;
  }
}

/* ============================== شارة الجودة ============================== */

function renderQualityBadge(state, ui) {
  const badge = ui.quality;
  if (!badge) return;
  const lvl = state.quality.compute();
  const [txt, cls] = QUALITY_LABELS[lvl] || ["—", "info"];
  const rtt = state.quality.rttEwma;
  badge.className = `badge ${cls} dot`;
  badge.textContent = rtt != null ? `${txt} · RTT ~${fmtMs(rtt)}` : txt;
}

/* ============================== لوحات الكمون ============================== */

function renderServerStats(state, ui, msg) {
  const srv = msg.server || {};
  if (Number.isFinite(Number(srv.avg_ms))) state.srvHist.push(Number(srv.avg_ms));
  const set = (id, v) => {
    const node = document.getElementById(id);
    if (node) node.textContent = v;
  };
  set("rt-srv-min", fmtMs(srv.min_ms));
  set("rt-srv-avg", fmtMs(srv.avg_ms));
  set("rt-srv-p95", fmtMs(srv.p95_ms));
  set("rt-srv-max", fmtMs(srv.max_ms));
  set("rt-srv-bridge", fmtMs(msg.bridge_overhead_ms));
  if (typeof msg.blocks === "number") {
    state.serverBlocks = msg.blocks;
    if (ui.srvBlocks) ui.srvBlocks.textContent = String(msg.blocks);
  }
  maybeSuggestBlockMs(state, ui, srv);
  if (state.phase === "streaming") renderStatusBox(state, ui);
  renderVerdict(state, ui, srv);
}

function renderClientStats(state, ui) {
  const h = state.rttHistory.slice();
  if (!h.length) return;
  const stats = miniStats(h);
  const set = (id, v) => {
    const node = document.getElementById(id);
    if (node) node.textContent = v;
  };
  set("rt-cli-min", fmtMs(stats.min));
  set("rt-cli-avg", fmtMs(stats.avg));
  set("rt-cli-p95", fmtMs(stats.p95));
  renderVerdict(state, ui, state.serverStats?.server || null);
}

/** اقتراح حجم كتلة من p95 الخادم (نمط adaptive: >0.85 الميزانية → ارفع) */
function maybeSuggestBlockMs(state, ui, srv) {
  const p95 = Number(srv?.p95_ms);
  if (!Number.isFinite(p95) || state.phase !== "streaming") return;
  const ratio = p95 / state.blockMs;
  let dir = 0, target = state.blockMs;
  if (ratio > 0.85 && state.blockMs < 500) {
    dir = 1;
    target = BLOCK_MS_CHOICES.find((v) => v > state.blockMs) || state.blockMs;
  } else if (ratio < 0.4 && state.blockMs > 80) {
    dir = -1;
    target = [...BLOCK_MS_CHOICES].reverse().find((v) => v < state.blockMs) || state.blockMs;
  }
  const box = ui.autoSuggest;
  const txt = ui.autoSuggest ? ui.autoSuggest.querySelector("#rt-auto-suggest-txt") : null;
  if (!dir || target === state.blockMs || target === state.suggested.val) { return; }
  state.suggested = { dir, val: target };
  box?.classList.remove("hidden");
  if (txt) txt.textContent = dir > 0
    ? S(
      `استدلال الخادم p95 (${fmtMs(p95)}) يقترب من ميزانية الكتلة (${state.blockMs} ms) — يُقترح رفع حجم الكتلة إلى ${target} ms لسلاسة أفضل.`,
      `Server p95 inference (${fmtMs(p95)}) is close to the block budget (${state.blockMs} ms) — consider raising the block size to ${target} ms for smoother audio.`,
    )
    : S(
      `استدلال الخادم p95 (${fmtMs(p95)}) أدنى بكثير من الميزانية (${state.blockMs} ms) — يمكن خفض حجم الكتلة إلى ${target} ms لتقليص الكمون.`,
      `Server p95 inference (${fmtMs(p95)}) is well below the budget (${state.blockMs} ms) — you can lower the block size to ${target} ms to cut latency.`,
    );
  const btn = ui.autoSuggestBtn;
  if (btn && !btn.dataset.wired) {
    btn.dataset.wired = "1";
    btn.addEventListener("click", () => {
      state.blockMs = state.suggested.val;
      if (ui.blockMs) ui.blockMs.value = String(state.blockMs);
      persistSettings(state);
      box?.classList.add("hidden");
      if (state.phase === "streaming" || state.phase === "connecting") {
        toast(S(`سيُطبَّق حجم الكتلة ${state.blockMs} ms مع إعادة بدء البث…`, `Applying ${state.blockMs} ms blocks and restarting the stream…`), "info", 5000);
        stopSession(state, ui);
        startSession(state, ui);
      } else {
        toast(S(`سيُطبَّق حجم الكتلة ${state.blockMs} ms عند بدء البث.`, `Block size ${state.blockMs} ms will apply when the stream starts.`), "info", 5000);
      }
    });
  }
}

function renderVerdict(state, ui, srv) {
  const box = ui.verdict;
  if (!box) return;
  const budget = state.blockMs || 160;
  const clientAvg = state.rttHistory.length ? miniStats(state.rttHistory).avg : null;
  const serverAvg = Number.isFinite(Number(srv?.avg_ms)) ? Number(srv.avg_ms) : null;
  if (clientAvg === null && serverAvg === null) {
    box.className = "notice info";
    box.replaceChildren(icon("info", 16), S("لا توجد قياسات بعد.", "No measurements yet."));
    return;
  }
  const totalAvg = clientAvg ?? serverAvg;
  const good = totalAvg < budget;
  const parts = [];
  if (clientAvg !== null) parts.push(`${S("متوسط مسار العميل", "Client path avg")} ${fmtMs(clientAvg)}`);
  if (serverAvg !== null) parts.push(`${S("متوسط استدلال الخادم", "Server inference avg")} ${fmtMs(serverAvg)}`);
  box.className = `notice ${good ? "ok" : "warn"}`;
  box.replaceChildren(
    icon(good ? "check" : "alert", 16),
    el("span", {}, [
      `${parts.join(" · ")} — ${good
        ? S(`ضمن ميزانية الكتلة (${budget} ms)`, `within the block budget (${budget} ms)`)
        : S(`يتجاوز ميزانية الكتلة (${budget} ms) — سيتراكم التأخير تدريجيًا`, `exceeds the block budget (${budget} ms) — delay will accumulate gradually`)}`,
    ]),
  );
}

function miniStats(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const n = sorted.length;
  return {
    min: sorted[0],
    max: sorted[n - 1],
    avg: sorted.reduce((a, b) => a + b, 0) / n,
    p95: sorted[Math.min(n - 1, Math.floor(0.95 * (n - 1)))],
  };
}

/* ============================== الطيف ============================== */

function drawSpectrum(state, ui) {
  const cv = ui.specOut;
  if (!cv || !state.analyserOut) return;
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth || 300, h = cv.clientHeight || 70;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
    cv.width = Math.round(w * dpr);
    cv.height = Math.round(h * dpr);
  }
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  state.scopeOut?.drawSpectrumInto(ctx, w, h, dpr);
}

/* ============================== سجل الأحداث ============================== */

function logEvt(state, ui, text, kind = "info") {
  if (!ui.evtBox) return;
  state.evtLog.push({ t: nowClock(), text, kind });
  if (state.evtLog.length > EVT_KEEP) state.evtLog.shift();
  renderEvtBox(state, ui);
}

function renderEvtBox(state, ui) {
  const box = ui.evtBox;
  if (!box) return;
  clear(box);
  if (!state.evtLog.length) {
    box.append(el("p", { class: "muted small", style: "margin:0" }, [S("لا أحداث بعد.", "No events yet.")]));
    return;
  }
  for (const e of state.evtLog.slice().reverse()) {
    box.append(el("div", { class: `evlog-row ${e.kind}` }, [
      el("span", { class: "ev-time" }, [e.t]),
      el("span", {}, [e.text]),
    ]));
  }
  box.scrollTop = 0;
}

/* ============================== التسجيل ============================== */

function toggleRecording(state, ui) {
  if (state.recording) { finishRecording(state, ui); return; }
  if (!state.outCtx) {
    toast(S("ابدأ البث أولًا ثم فعّل التسجيل.", "Start the stream first, then enable recording."), "warn");
    return;
  }
  state.recorder = new WavRecorder();
  state.recorder.addTrack("wet", state.outCtx.sampleRate);
  state.recorder.addTrack("dry", state.outCtx.sampleRate);
  state.recording = true;
  if (ui.recBtn) {
    ui.recBtn.setAttribute("aria-pressed", "true");
    ui.recBtn.classList.add("danger");
    ui.recBtn.replaceChildren(icon("stop", 14), document.createTextNode(` ${S("إيقاف التسجيل", "Stop recording")}`));
  }
  if (ui.recBox) {
    ui.recBox.classList.remove("hidden");
    clear(ui.recBox);
    ui.recBox.append(el("span", { class: "rec-badge" }, [S("التسجيل جارٍ — ستيريو (محوّل/أصلي)", "Recording — stereo (converted/original)")]));
  }
  logEvt(state, ui, S("بدأ تسجيل الجلسة (ستيريو)", "Session recording started (stereo)"), "info");
}

function finishRecording(state, ui) {
  if (!state.recording) return;
  state.recording = false;
  const rec = state.recorder;
  state.recorder = null;
  if (ui.recBtn) {
    ui.recBtn.setAttribute("aria-pressed", "false");
    ui.recBtn.classList.remove("danger");
    ui.recBtn.replaceChildren(icon("wave", 14), document.createTextNode(` ${S("تسجيل الجلسة", "Record session")}`));
  }
  if (ui.recBox && rec && !rec.empty) {
    // يُعبأ بعد إنشاء الملف أدناه
  } else if (ui.recBox) {
    clear(ui.recBox);
    ui.recBox.classList.add("hidden");
  }
  if (!rec || rec.empty) {
    toast(S("لا عينات صوتية للجلسة — لم يُنشأ ملف.", "No audio samples for this session — no file created."), "warn");
    return;
  }
  try {
    const blob = rec.finish();
    const url = URL.createObjectURL(blob);
    if (ui.recBox) {
      ui.recBox.classList.remove("hidden");
      clear(ui.recBox);
      ui.recBox.append(el("div", { class: "audio-row" }, [
        el("div", { class: "audio-label" }, [
          el("span", [S("تسجيل الجلسة", "Session recording")]),
          el("span", { class: "latin muted" }, [`${fmtDur(rec.seconds)} · ${(blob.size / 1048576).toFixed(1)} MB`]),
        ]),
        el("a", { class: "btn sm primary", href: url, download: `realtime-session-${Date.now()}.wav` }, [
          icon("download", 14), ` ${S("تنزيل WAV", "Download WAV")}`,
        ]),
      ]));
    }
    logEvt(state, ui, `${S("اكتمل التسجيل", "Recording finished")} (${fmtDur(rec.seconds)})`, "ok");
    toast(S("اكتمل تسجيل الجلسة — جاهز للتنزيل.", "Session recording finished — ready to download."), "ok");
  } catch (err) {
    toast(`${S("فشل إنشاء ملف التسجيل", "Failed to build the recording file")}: ${err?.message || err}`, "error");
  }
}

/* ============================== أدوات DSP ============================== */

function rmsOf(floats) {
  let sum = 0;
  for (let i = 0; i < floats.length; i++) sum += floats[i] * floats[i];
  return Math.sqrt(sum / Math.max(1, floats.length));
}

function int16ToFloat(int16) {
  const out = new Float32Array(int16.length);
  for (let i = 0; i < int16.length; i++) out[i] = int16[i] / 32768;
  return out;
}

function floatToInt16(floats) {
  const out = new Int16Array(floats.length);
  for (let i = 0; i < floats.length; i++) {
    const v = clamp(floats[i], -1, 1);
    out[i] = v < 0 ? v * 32768 : v * 32767;
  }
  return out;
}

function resampleLinear(floats, fromRate, toRate) {
  if (fromRate === toRate) return floats;
  const outLen = Math.max(1, Math.round(floats.length * toRate / fromRate));
  const out = new Float32Array(outLen);
  const step = fromRate / toRate;
  for (let i = 0; i < outLen; i++) {
    const pos = i * step;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const a = floats[idx] ?? 0;
    const b = floats[idx + 1] ?? a;
    out[i] = a + (b - a) * frac;
  }
  return out;
}

/* ============================== بصمة صوت المتحدث ============================== */

function loadSavedProfile() {
  return loadLocal(SPEAKER_PROFILE_KEY, null);
}

function saveSpeakerProfile(profile) {
  if (profile) saveLocal(SPEAKER_PROFILE_KEY, profile);
  else removeLocal(SPEAKER_PROFILE_KEY);
}

function renderSpeakerBadge(state, ui, liveMsg = null) {
  const badge = ui.spkBadge;
  if (!badge) return;
  if (state.enrolling) {
    badge.className = "badge info loading dot";
    badge.textContent = S("تكلّم بصوتك الطبيعي قرب الميكروفون (3 ثوانٍ)…", "Speak naturally near the mic (3 seconds)…");
    return;
  }
  if (!state.settings.strict_isolation) {
    badge.className = "badge warn dot";
    badge.textContent = S("العزل الصارم معطّل", "Strict isolation off");
    return;
  }
  if (!state.settings.voiceprint_enabled) {
    badge.className = "badge idle dot";
    badge.textContent = S("البصمة الصوتية معطّلة", "Voiceprint disabled");
    return;
  }
  if (state.phase === "streaming" && liveMsg && liveMsg.guard_status) {
    const [txt, cls] = GUARD_LABELS[liveMsg.guard_status] || [S("نشط", "Active"), "info"];
    badge.className = `badge ${cls} dot`;
    badge.textContent = txt;
    return;
  }
  if (state.settings.speaker_profile) {
    const f0 = state.settings.speaker_profile.f0_hz ? ` · ${Math.round(state.settings.speaker_profile.f0_hz)} Hz` : "";
    badge.className = "badge ok dot";
    badge.textContent = `${S("بصمة صوتك محفوظة", "Your voiceprint is saved")}${f0} — ${S("مقفول عليك فقط", "locked to you only")}`;
  } else {
    badge.className = "badge info dot";
    badge.textContent = S("قفل تلقائي على أول متحدث قريب (أو سجّل بصمتك)", "Auto-lock on the first near speaker (or enroll your voiceprint)");
  }
}

function int16ToBase64(int16) {
  const bytes = new Uint8Array(int16.buffer, int16.byteOffset, int16.byteLength);
  let bin = "";
  for (let i = 0; i < bytes.length; i += 0x8000) {
    bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  }
  return btoa(bin);
}

function syncVoiceprintsUI(state, ui, data, { applyActive = false } = {}) {
  const items = Array.isArray(data?.items) ? data.items : [];
  state.voiceprints = items;
  const active = data?.active || items.find((x) => x.is_active) || null;
  state.activeVoiceprintId = active ? active.id : null;

  if (ui.vpSelect) {
    clear(ui.vpSelect);
    ui.vpSelect.append(el("option", { value: "" }, [
      S("— لا توجد بصمة محددة (قفل تلقائي عند التفعيل) —", "— No saved voiceprint selected (auto-lock) —"),
    ]));
    for (const item of items) {
      const f0Txt = item.f0_hz ? ` · ${Math.round(item.f0_hz)} Hz` : "";
      ui.vpSelect.append(el("option", { value: String(item.id) }, [`${item.name}${f0Txt}`]));
    }
    ui.vpSelect.value = active ? String(active.id) : "";
  }
  if (ui.btnVpDelete) {
    ui.btnVpDelete.disabled = !active;
  }

  if (applyActive) {
    if (active && active.profile) {
      state.settings.speaker_profile = active.profile;
      saveSpeakerProfile(active.profile);
      if (state.settings.voiceprint_enabled === false && loadLocal(SETTINGS_KEY, null)?.voiceprint_enabled === undefined) {
        state.settings.voiceprint_enabled = true;
        if (ui.voiceprintEnabled) ui.voiceprintEnabled.checked = true;
      }
    }
    renderSpeakerBadge(state, ui);
  }
}

async function refreshVoiceprints(state, ui, { applyActive = false } = {}) {
  try {
    const data = await get("/realtime/voiceprints");
    syncVoiceprintsUI(state, ui, data, { applyActive });
  } catch { /* transient */ }
}

function openEnrollModal(state, ui) {
  if (state.enrolling) return;
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    toast(S("المتصفح لا يدعم التقاط الميكروفون.", "This browser does not support microphone capture."), "error");
    return;
  }

  let modalClosed = false;
  let activeCleanup = null;
  let step = 1; // 1 = record, 2 = confirm, 3 = saved
  let candidateProfile = null;
  let candidateF0 = 0;

  const defaultName = S(`بصمة #${(state.voiceprints?.length || 0) + 1}`, `Voiceprint #${(state.voiceprints?.length || 0) + 1}`);
  const nameInput = el("input", {
    type: "text", class: "input", id: "vp-modal-name",
    value: defaultName, placeholder: S("اسم البصمة (مثلاً: صوتي الأساسي)", "Voiceprint name (e.g. My voice)"),
  });
  const stepBadge = el("span", { class: "badge info dot" }, [
    S("الخطوة 1 من 2 — تسجيل البصمة", "Step 1 of 2 — Record voiceprint"),
  ]);
  const timerEl = el("span", { class: "slider-val latin", style: "font-size:1.1rem;min-width:74px" }, ["3.0 s"]);
  const hzEl = el("span", { class: "badge info latin" }, ["— Hz"]);
  const dbEl = el("span", { class: "badge idle latin" }, ["-inf dB"]);
  const barEl = el("span", { class: "bar", style: "width:0%" });
  const canvas = el("canvas", {
    class: "scope-canvas",
    style: "width:100%;height:120px;display:block;border-radius:8px;background:rgba(15,23,42,0.45)",
  });
  const statusBox = el("div", { class: "notice info" }, [
    icon("mic", 17),
    el("span", {}, [
      S("اضغط «بدء تسجيل البصمة» ثم تكلّم بصوتك الطبيعي قرب الميكروفون لمدة 3 ثوانٍ.", "Press “Start Recording” and speak naturally near the microphone for 3 seconds."),
    ]),
  ]);

  const btnPrimary = el("button", { class: "btn primary", type: "button" }, [
    icon("mic", 15), ` ${S("بدء تسجيل البصمة (3 ثوانٍ)", "Start Recording (3 s)")}`,
  ]);
  const btnSecondary = el("button", { class: "btn ghost hidden", type: "button" }, [
    icon("refresh", 14), ` ${S("إعادة التسجيل من البداية", "Re-record from start")}`,
  ]);
  const btnCloseModal = el("button", { class: "btn ghost", type: "button" }, [S("إغلاق", "Close")]);

  const body = el("div", { class: "stack" }, [
    el("div", { class: "row between", style: "flex-wrap:wrap;gap:8px" }, [
      stepBadge,
      el("div", { class: "row tight" }, [hzEl, dbEl, timerEl]),
    ]),
    el("div", { class: "field" }, [
      el("label", { for: "vp-modal-name" }, [S("اسم البصمة المحفوظة (لإعادة الاستخدام لاحقًا)", "Voiceprint label (for future reuse)")]),
      nameInput,
    ]),
    el("div", { class: "stack tight" }, [
      el("div", { class: "row between" }, [
        el("span", { class: "small muted" }, [S("الترددات المباشرة (80 Hz – 4.5 kHz)", "Live frequency spectrum (80 Hz – 4.5 kHz)")]),
        el("span", { class: "small muted" }, [S("العداد", "Countdown")]),
      ]),
      canvas,
      el("div", { class: "progress thin" }, [barEl]),
    ]),
    statusBox,
    el("div", { class: "modal-actions", style: "justify-content:flex-start;gap:8px;margin-top:4px" }, [
      btnPrimary,
      btnSecondary,
      btnCloseModal,
    ]),
  ]);

  const closeModal = openModal(body, {
    title: S("تسجيل وتأكيد البصمة الصوتية", "Voiceprint Enrollment & Verification"),
    wide: true,
    onClose: () => {
      modalClosed = true;
      state.enrolling = false;
      if (ui.btnEnroll) ui.btnEnroll.disabled = false;
      if (activeCleanup) { activeCleanup(); activeCleanup = null; }
      renderSpeakerBadge(state, ui);
    },
  });

  btnCloseModal.addEventListener("click", () => closeModal());

  function setStatus(kind, text) {
    statusBox.className = `notice ${kind}`;
    statusBox.replaceChildren(
      icon(kind === "ok" ? "check" : (kind === "danger" || kind === "warn" ? "alert" : "info"), 17),
      el("span", {}, [text]),
    );
  }

  function resetVisuals(seconds) {
    timerEl.textContent = `${seconds.toFixed(1)} s`;
    barEl.style.width = "0%";
    hzEl.textContent = "— Hz";
    dbEl.textContent = "-inf dB";
    const c = canvas.getContext("2d");
    if (c) c.clearRect(0, 0, canvas.width, canvas.height);
  }

  async function runCapture(durationMs) {
    let stream = null;
    let ctx = null;
    let worklet = null;
    let workletUrl = null;
    let analyser = null;
    let rafId = null;
    let done = false;

    const cleanup = () => {
      done = true;
      if (rafId) { cancelAnimationFrame(rafId); rafId = null; }
      if (worklet) { try { worklet.disconnect(); } catch { /* ignore */ } worklet = null; }
      if (stream) { for (const t of stream.getAudioTracks()) t.stop(); stream = null; }
      if (ctx) { try { ctx.close(); } catch { /* ignore */ } ctx = null; }
      if (workletUrl) { URL.revokeObjectURL(workletUrl); workletUrl = null; }
    };
    activeCleanup = cleanup;

    try {
      const micId = ui.micSelect ? ui.micSelect.value : "";
      const audioConstraints = {
        echoCancellation: Boolean(state.aec),
        noiseSuppression: Boolean(state.aec),
        autoGainControl: false,
        channelCount: 1,
      };
      if (micId) audioConstraints.deviceId = { exact: micId };
      stream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraints });
      if (modalClosed) return null;

      try { ctx = new AudioContext({ sampleRate: INPUT_RATE }); } catch { ctx = new AudioContext(); }
      if (ctx.state === "suspended") await ctx.resume();
      workletUrl = URL.createObjectURL(new Blob([WORKLET_CODE], { type: "application/javascript" }));
      await ctx.audioWorklet.addModule(workletUrl);
      if (modalClosed) return null;

      worklet = new AudioWorkletNode(ctx, "ivs-block", {
        processorOptions: { blockMs: 160 },
        numberOfInputs: 1, numberOfOutputs: 0, channelCount: 1,
      });
      analyser = ctx.createAnalyser();
      analyser.fftSize = 2048;
      analyser.smoothingTimeConstant = 0.65;

      const src = ctx.createMediaStreamSource(stream);
      if (typeof ctx.createBiquadFilter === "function") {
        const hpf = ctx.createBiquadFilter();
        hpf.type = "highpass";
        hpf.frequency.value = 80;
        const lpf = ctx.createBiquadFilter();
        lpf.type = "lowpass";
        lpf.frequency.value = 7200;
        src.connect(hpf);
        hpf.connect(lpf);
        lpf.connect(analyser);
        lpf.connect(worklet);
      } else {
        src.connect(analyser);
        src.connect(worklet);
      }

      const chunks = [];
      const inRate = ctx.sampleRate;
      const startedAt = performance.now();
      const freqBins = new Uint8Array(analyser.frequencyBinCount);
      const timeData = new Float32Array(analyser.fftSize);
      const binHz = inRate / analyser.fftSize;

      const drawFrame = () => {
        if (done || modalClosed) return;
        const elapsed = performance.now() - startedAt;
        const remain = Math.max(0, (durationMs - elapsed) / 1000);
        const pct = Math.min(100, (elapsed / durationMs) * 100);
        timerEl.textContent = `${remain.toFixed(1)} s`;
        barEl.style.width = `${pct.toFixed(1)}%`;

        analyser.getByteFrequencyData(freqBins);
        analyser.getFloatTimeDomainData(timeData);
        const rms = rmsOf(timeData);
        const db = 20 * Math.log10(rms + 1e-9);
        dbEl.textContent = db <= -60 ? "-inf dB" : `${fmtNum(db, 1)} dB`;

        const minBin = Math.max(1, Math.floor(80 / binHz));
        const maxBin = Math.min(freqBins.length - 1, Math.ceil(4500 / binHz));
        let peakBin = minBin;
        let peakAmp = 0;
        for (let b = minBin; b <= maxBin; b++) {
          if (freqBins[b] > peakAmp) {
            peakAmp = freqBins[b];
            peakBin = b;
          }
        }
        hzEl.textContent = peakAmp > 25 ? `${Math.round(peakBin * binHz)} Hz` : "— Hz";

        const dpr = window.devicePixelRatio || 1;
        const w = canvas.clientWidth || 480;
        const h = canvas.clientHeight || 120;
        if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
          canvas.width = Math.round(w * dpr);
          canvas.height = Math.round(h * dpr);
        }
        const g = canvas.getContext("2d");
        g.setTransform(dpr, 0, 0, dpr, 0, 0);
        g.clearRect(0, 0, w, h);

        const bars = 48;
        const bw = w / bars;
        const stepBins = Math.max(1, (maxBin - minBin) / bars);
        for (let i = 0; i < bars; i++) {
          const b0 = Math.floor(minBin + i * stepBins);
          const b1 = Math.max(b0 + 1, Math.floor(minBin + (i + 1) * stepBins));
          let mx = 0;
          for (let b = b0; b < b1 && b <= maxBin; b++) if (freqBins[b] > mx) mx = freqBins[b];
          const v = mx / 255;
          const bh = Math.max(3, v * (h - 16));
          const isPeakBar = peakBin >= b0 && peakBin < b1 && peakAmp > 25;
          g.fillStyle = isPeakBar ? "#34d399" : "#60a5fa";
          g.globalAlpha = isPeakBar ? 0.95 : 0.72;
          g.fillRect(i * bw + 1.5, h - bh - 4, Math.max(2, bw - 3), bh);
        }
        g.globalAlpha = 1;

        rafId = requestAnimationFrame(drawFrame);
      };
      rafId = requestAnimationFrame(drawFrame);

      await new Promise((resolve) => {
        const timer = setTimeout(resolve, durationMs + 80);
        worklet.port.onmessage = (ev) => {
          if (done || modalClosed) { clearTimeout(timer); resolve(); return; }
          if (!(ev.data instanceof Float32Array)) return;
          let blk = ev.data;
          if (inRate !== INPUT_RATE) blk = resampleLinear(blk, inRate, INPUT_RATE);
          chunks.push(blk);
        };
      });

      if (modalClosed) return null;
      barEl.style.width = "100%";
      timerEl.textContent = "0.0 s";
      const total = chunks.reduce((a, b) => a + b.length, 0);
      const merged = new Float32Array(total);
      let off = 0;
      for (const c of chunks) { merged.set(c, off); off += c.length; }
      return floatToInt16(merged);
    } finally {
      cleanup();
      activeCleanup = null;
    }
  }

  function enterStep1() {
    step = 1;
    candidateProfile = null;
    candidateF0 = 0;
    stepBadge.className = "badge info dot";
    stepBadge.textContent = S("الخطوة 1 من 2 — تسجيل البصمة", "Step 1 of 2 — Record voiceprint");
    btnPrimary.classList.remove("hidden");
    btnPrimary.disabled = false;
    btnPrimary.replaceChildren(icon("mic", 15), document.createTextNode(` ${S("بدء تسجيل البصمة (3 ثوانٍ)", "Start Recording (3 s)")}`));
    btnSecondary.classList.add("hidden");
    resetVisuals(3.0);
    setStatus("info", S("اضغط «بدء تسجيل البصمة» ثم تكلّم بصوتك الطبيعي قرب الميكروفون لمدة 3 ثوانٍ.", "Press “Start Recording” and speak naturally near the microphone for 3 seconds."));
  }

  function enterStep2() {
    step = 2;
    stepBadge.className = "badge warn dot";
    stepBadge.textContent = S("الخطوة 2 من 2 — تأكيد البصمة", "Step 2 of 2 — Confirm voiceprint");
    btnPrimary.classList.remove("hidden");
    btnPrimary.disabled = false;
    btnPrimary.replaceChildren(icon("check", 15), document.createTextNode(` ${S("بدء تأكيد البصمة (2.5 ثانية)", "Confirm Voiceprint (2.5 s)")}`));
    btnSecondary.classList.remove("hidden");
    resetVisuals(2.5);
    const f0Note = candidateF0 ? ` (${Math.round(candidateF0)} Hz)` : "";
    setStatus("info", S(`تم التقاط البصمة المبدئية${f0Note}. الآن اضغط «بدء تأكيد البصمة» وتكلّم مرة أخرى للتحقق قبل الحفظ.`, `Initial voiceprint captured${f0Note}. Press “Confirm Voiceprint” and speak again to verify before saving.`));
  }

  btnSecondary.addEventListener("click", () => {
    if (activeCleanup) activeCleanup();
    enterStep1();
  });

  btnPrimary.addEventListener("click", async () => {
    if (state.enrolling) return;
    state.enrolling = true;
    if (ui.btnEnroll) ui.btnEnroll.disabled = true;
    btnPrimary.disabled = true;
    btnSecondary.disabled = true;
    renderSpeakerBadge(state, ui);

    try {
      if (step === 1) {
        setStatus("info", S("جارٍ تسجيل بصمتك الآن… تكلّم بصوت واضح قرب الميكروفون.", "Recording your voiceprint… speak clearly near the microphone."));
        const int16 = await runCapture(3000);
        if (!int16 || modalClosed) return;
        setStatus("info", S("جارٍ تحليل البصمة الصوتية…", "Analyzing voiceprint…"));
        const res = await post("/realtime/enroll", { pcm_b64: int16ToBase64(int16) });
        if (modalClosed) return;
        candidateProfile = res.profile;
        candidateF0 = res.f0_hz || 0;
        enterStep2();
      } else if (step === 2 && candidateProfile) {
        setStatus("info", S("جارٍ التقاط صوت التأكيد… تكلّم مرة أخرى الآن.", "Capturing confirmation speech… speak again now."));
        const int16 = await runCapture(2500);
        if (!int16 || modalClosed) return;
        setStatus("info", S("جارٍ مطابقة البصمة…", "Matching voiceprint…"));
        const verify = await post("/realtime/enroll/verify", {
          pcm_b64: int16ToBase64(int16),
          profile: candidateProfile,
        });
        if (modalClosed) return;
        const pct = Math.round((verify.score || 0) * 100);
        if (!verify.matched) {
          setStatus("warn", `${verify.message || S("لم تتطابق البصمة الصوتية.", "Voiceprint did not match.")} (${S("نسبة التطابق", "Match")}: ${pct}%). ${S("اضغط «بدء تأكيد البصمة» للمحاولة مجددًا أو أعد التسجيل.", "Retry confirmation or re-record.")}`);
          btnPrimary.disabled = false;
          btnSecondary.disabled = false;
          return;
        }

        const vpName = (nameInput.value || "").trim() || defaultName;
        const savedRes = await post("/realtime/voiceprints", {
          name: vpName,
          profile: candidateProfile,
          activate: true,
        });
        if (modalClosed) return;
        const item = savedRes?.item;
        state.activeVoiceprintId = item?.id ?? null;
        state.settings.speaker_profile = item?.profile || candidateProfile;
        saveSpeakerProfile(state.settings.speaker_profile);
        state.settings.voiceprint_enabled = true;
        if (ui.voiceprintEnabled) ui.voiceprintEnabled.checked = true;
        persistSettings(state);
        pushSettings(state, ui);
        await refreshVoiceprints(state, ui);

        step = 3;
        stepBadge.className = "badge ok dot";
        stepBadge.textContent = S("تم تأكيد وحفظ البصمة في قاعدة البيانات", "Voiceprint verified & saved");
        btnPrimary.classList.add("hidden");
        btnSecondary.classList.add("hidden");
        setStatus("ok", `${S("تطابقت البصمة بنسبة", "Matched at")} ${pct}% ${S("وتم حفظها دائمًا في SQLite باسم", "and saved permanently in SQLite as")} «${item?.name || vpName}».`);
        logEvt(state, ui, `${S("تأكيد وحفظ بصمة صوتية", "Verified & saved voiceprint")}: ${item?.name || vpName} (${pct}%)`, "ok");
        toast(`${S("تم تأكيد وحفظ بصمتك في قاعدة البيانات", "Your voiceprint was verified and saved to SQLite")} (${pct}%).`, "ok", 5000);
      }
    } catch (err) {
      if (!modalClosed) {
        setStatus("danger", `${S("تعذّر إتمام العملية", "Operation failed")}: ${err?.message || err?.name || S("خطأ غير معروف", "unknown error")}`);
        btnPrimary.disabled = false;
        btnSecondary.disabled = false;
      }
    } finally {
      state.enrolling = false;
      if (ui.btnEnroll) ui.btnEnroll.disabled = false;
      btnSecondary.disabled = false;
      if (step !== 3) btnPrimary.disabled = false;
      renderSpeakerBadge(state, ui);
    }
  });
}

/* ============================== أدوات صغيرة ============================== */

function hasOption(select, value) {
  if (!select) return false;
  return Array.from(select.options || []).some((o) => o.value === String(value));
}
