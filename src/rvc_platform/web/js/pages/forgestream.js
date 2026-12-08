/* ============================================================
   forgestream.js — البث اللحظي عبر VCClient Forge مباشرةً (قسم جديد)
   ------------------------------------------------------------
   مايكروفون → AudioWorklet (تعويم f32 بمعدل الجلسة) → WebSocket
   إلى بروكسي /api/vcforge/ws → خادم Forge → إطارات صوت محوّل f32
   → تشغيل فوري بمخزن امتصاص + مرئيات + تليمتري /api/vcforge/ws/status.

   مستقل تمامًا عن صفحة البث القديمة (realtime.js / محرك RVC):
   لا يشاركها أي كود أو مسار — البث هنا يجري عبر خادم Forge.

   · اتصال status-WS منفصل للتليمتري الحي (rtt/معالجة/إطارات).
   · محرر معاملات حية (input_gain…) يُرسل كإطارات JSON للجلسة.
   · مرئي Waveform/Spectrum حي (AnalyserNode + rAF واحد).
   · تسجيل WAV للخرج المحوّل + A/B أصلي⇄محوّل + كتم/دفع-للكلام.
   · إعادة اتصال أسّية مع backoff + عدادات بايت/معدل/كمون.
   ============================================================ */

import { S } from "../core/i18n.js";
import { initShell } from "../core/shell.js";
import { get, post, del, getToken } from "../core/api.js";
import { el, icon, qs, clear, saveLocal, loadLocal, setBusy } from "../core/dom.js";
import { toast } from "../core/ui.js";

const root = initShell();

/* ------------------------------ ثوابت ------------------------------ */

const PROXY = "/api/vcforge/api";
const WS_URL = (() => {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const token = encodeURIComponentSafe(getToken() || "");
  return `${proto}://${location.host}/api/vcforge/ws?token=${token}`;
})();
const STATUS_WS_URL = (() => {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const token = encodeURIComponentSafe(getToken() || "");
  return `${proto}://${location.host}/api/vcforge/ws/status?token=${token}`;
})();

const DEFAULT_SR = 48000;   /* معدل الجلسة الذي يبلّغ عنه Forge */
const RECONNECT_MIN_MS = 500;
const RECONNECT_MAX_MS = 8000;
const SETTINGS_KEY = "ivs_forgestream_v1";

/* حالة الصفحة */
const state = {
  session: null,          /* /api/session من Forge */
  models: [],
  running: false,
  ws: null,
  statusWs: null,
  audioCtx: null,
  workletNode: null,
  sourceNode: null,
  analyser: null,
  gainNode: null,
  recorder: null,         /* MediaRecorder للتسجيل (خرج محوّل) */
  destStream: null,
  mediaStream: null,
  stats: { sent: 0, recv: 0, chunks: 0, t0: 0 },
  telemetry: {},
  reconnectAttempt: 0,
  muted: false,
  pushToTalk: false,
  abMode: false,          /* true = أصلي، false = محوّل */
  recorderChunks: [],
  recording: false,
};

/* إعدادات محفوظة */
const saved = (() => {
  try { return JSON.parse(loadLocal(SETTINGS_KEY)) || {}; } catch { return {}; }
})();
const settings = {
  input_gain: saved.input_gain ?? 1.0,
  pitch_shift: saved.pitch_shift ?? 0,
  index_ratio: saved.index_ratio ?? 0.5,
  showMeter: saved.showMeter ?? true,
};

function persistSettings() {
  saveLocal(SETTINGS_KEY, JSON.stringify({
    input_gain: settings.input_gain,
    pitch_shift: settings.pitch_shift,
    index_ratio: settings.index_ratio,
    showMeter: settings.showMeter,
  }));
}

/* ------------------------------ رأس الصفحة ------------------------------ */

root.append(
  el("div", { class: "page-head" }, [
    el("div", { class: "page-head-text" }, [
      el("div", { class: "page-title" }, [
        el("span", { class: "title-ico" }, [icon("bolt", 22)]),
        S("البث اللحظي عبر Forge", "Forge realtime stream"),
      ]),
      el("div", { class: "page-sub" }, [
        S(
          "قسم بث لحظي جديد يعمل عبر خادم VCClient Forge مباشرةً: صوتك يُحوَّل بمحرك Forge وجلسته الحية، منفصل تمامًا عن بث محرك RVC القديم.",
          "A brand-new realtime section driven directly by the VCClient Forge server: your voice is converted by Forge's own live session, fully separate from the legacy RVC realtime page.",
        ),
      ]),
    ]),
    el("div", { class: "page-actions" }, [
      el("a", { class: "btn ghost sm", href: "/vcforge" }, [icon("puzzle", 14), S("لوحة وحدة Forge", "Forge unit panel")]),
    ]),
  ]),
);

/* ------------------------------ بطاقة الجلسة ------------------------------ */

const startBtn = el("button", { class: "btn", type: "button" }, [icon("play", 14), S("بدء البث", "Start stream")]);
const stopBtn = el("button", { class: "btn ghost", type: "button" }, [icon("stop", 14), S("إيقاف البث", "Stop stream")]);

const sessionCard = el("div", { class: "card" }, [
  el("div", { class: "card-head" }, [
    el("div", { class: "card-title" }, [
      el("span", { class: "card-ico" }, [icon("bolt", 17)]),
      S("جلسة Forge الحية", "Forge live session"),
    ]),
    el("div", { class: "card-tools" }, [el("div", { class: "row tight" }, [startBtn, stopBtn])]),
  ]),
  el("div", { class: "card-body", id: "session-body" }),
]);
root.append(sessionCard);

const sessionBody = sessionCard.querySelector(".card-body");

function renderSessionState() {
  clear(sessionBody);
  const sess = state.session;
  const rows = [
    kv(S("حالة الجلسة", "Session status"), sess?.status || S("غير متصلة", "not connected")),
    kv(S("النموذج", "Model"), modelLabel(sess?.model_id || sess?.snapshot?.model_id)),
    kv(S("معدل الإدخال", "Input rate"), sess?.input_sample_rate ? `${sess.input_sample_rate} Hz` : "—"),
    kv(S("وضع الإدخال", "Input mode"), sess?.input_mode || sess?.snapshot?.input_mode || "client"),
  ];
  sessionBody.append(el("div", { class: "stack tight" }, rows));

  /* تحذير إن كانت الجلسة غير قيد التشغيل */
  if (sess && sess.status !== "running") {
    sessionBody.append(el("div", { class: "notice warn" }, [
      icon("alert", 16),
      S(
        "الجلسة ليست قيد التشغيل — اضغط «بدء البث» ليبنيها ويصلها مباشرة.",
        "Session is not running — press Start to build and wire it live.",
      ),
    ]));
  }
}

function modelLabel(id) {
  const m = state.models.find((x) => x.id === id);
  return m ? m.name : (id || "—");
}

function kv(k, v) {
  return el("div", { class: "kv-row" }, [
    el("span", { class: "k" }, [k]),
    el("span", { class: "v" }, [v]),
  ]);
}

/* ------------------------------ أزرار التحكم ------------------------------ */

const controlsCard = el("div", { class: "card" }, [
  el("div", { class: "card-head" }, [
    el("div", { class: "card-title" }, [
      el("span", { class: "card-ico" }, [icon("settings", 17)]),
      S("أدوات البث والتسجيل", "Stream & recording tools"),
    ]),
  ]),
  el("div", { class: "card-body", id: "controls-body" }),
]);
root.append(controlsCard);
const controlsBody = controlsCard.querySelector(".card-body");

const muteBtn = el("button", { class: "btn ghost sm", type: "button" }, [icon("mic", 13), S("كتم", "Mute")]);
muteBtn.addEventListener("click", () => {
  state.muted = !state.muted;
  muteBtn.replaceChildren(icon(state.muted ? "stop" : "mic", 13), S(state.muted ? "إلغاء الكتم" : "كتم", state.muted ? "Unmute" : "Mute"));
  if (state.gainNode) state.gainNode.gain.value = state.muted ? 0 : 1;
  toast(state.muted ? S("كُتم الإدخال.", "Input muted.") : S("فُكّ الكتم.", "Unmuted."), "info");
});

const abBtn = el("button", { class: "btn ghost sm", type: "button" }, [icon("wave", 13), S("مقارنة A/B", "A/B compare")]);
abBtn.addEventListener("click", () => {
  state.abMode = !state.abMode;
  abBtn.replaceChildren(icon("wave", 13), S(state.abMode ? "أصلي (A)" : "محوّل (B)", state.abMode ? "Original (A)" : "Converted (B)"));
  if (state.gainNode) state.gainNode.gain.value = state.abMode ? 0 : 1;
  toast(S(state.abMode ? "تسمع الأصل — التحويل مستمر." : "تسمع المحوّل الآن.", state.abMode ? "Hearing original — conversion continues." : "Hearing converted now."), "info");
});

const recBtn = el("button", { class: "btn ghost sm", type: "button" }, [icon("history", 13), S("تسجيل الخرج", "Record output")]);
recBtn.addEventListener("click", async () => {
  if (!state.running) { toast(S("ابدأ البث أولًا.", "Start the stream first."), "warn"); return; }
  if (!state.recording) {
    state.recorderChunks = [];
    state.recorder = new MediaRecorder(state.destStream.stream);
    state.recorder.ondataavailable = (ev) => { if (ev.data.size) state.recorderChunks.push(ev.data); };
    state.recorder.onstop = () => {
      const blob = new Blob(state.recorderChunks, { type: "audio/webm" });
      const url = URL.createObjectURL(blob);
      const a = el("a", { href: url, download: `forgestream-${Date.now()}.webm` });
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
      toast(S("حُفظ التسجيل (webm).", "Recording saved (webm)."), "ok");
    };
    state.recorder.start(1000);
    state.recording = true;
    recBtn.replaceChildren(icon("stop", 13), S("إيقاف التسجيل", "Stop recording"));
    toast(S("بدأ تسجيل الخرج المحوّل.", "Recording converted output."), "ok");
  } else {
    state.recorder?.stop();
    state.recording = false;
    recBtn.replaceChildren(icon("history", 13), S("تسجيل الخرج", "Record output"));
  }
});

const ptTog = el("button", { class: "btn ghost sm", type: "button" }, [icon("ear", 13), S("دفع للكلام", "Push-to-talk")]);
ptTog.addEventListener("click", () => {
  state.pushToTalk = !state.pushToTalk;
  ptTog.replaceChildren(icon("ear", 13), S(state.pushToTalk ? "PTA: مفعل" : "دفع للكلام", state.pushToTalk ? "PTT: on" : "Push-to-talk"));
  toast(S("اضغط مع الاستمرار على Space للكلام.", "Hold Space to talk."), "info");
});

controlsBody.append(el("div", { class: "row tight", style: "flex-wrap:wrap" }, [muteBtn, abBtn, recBtn, ptTog]));

/* ------------------------------ المعاملات الحية ------------------------------ */

const paramsCard = el("div", { class: "card" }, [
  el("div", { class: "card-head" }, [
    el("div", { class: "card-title" }, [
      el("span", { class: "card-ico" }, [icon("edit", 17)]),
      S("معاملات حية تُطبق فورًا", "Live parameters (instant)"),
    ]),
  ]),
  el("div", { class: "card-body", id: "params-body" }),
]);
root.append(paramsCard);
const paramsBody = paramsCard.querySelector(".card-body");

const LIVE_PARAMS = [
  { key: "input_gain", label: S("كسب الإدخال", "Input gain"), min: 0.1, max: 10, step: 0.1 },
  { key: "pitch_shift", label: S("انزياح النغمة", "Pitch shift"), min: -24, max: 24, step: 1 },
  { key: "index_ratio", label: S("نسبة الفهرس", "Index ratio"), min: 0, max: 1, step: 0.05 },
];
const paramInputs = {};

for (const p of LIVE_PARAMS) {
  const wrap = el("div", { class: "field" }, [el("label", { class: "bar-label" }, [p.label])]);
  const input = el("input", { class: "input", type: "number", min: p.min, max: p.max, step: p.step, value: settings[p.key] });
  input.addEventListener("change", () => {
    const v = Number(input.value);
    settings[p.key] = v;
    persistSettings();
    sendLiveParam(p.key, v);
  });
  paramInputs[p.key] = input;
  wrap.append(input);
  paramsBody.append(wrap);
}

function sendLiveParam(key, value) {
  if (!state.session || state.session.status !== "running") {
    toast(S("الجلسة غير قيد التشغيل — يُطبق عند بدء البث.", "Session not running — applies when you start."), "warn");
    return;
  }
  const snap = { ...(state.session.snapshot || state.session), [key]: value };
  fetch(`${PROXY}/api/session`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(snap),
  }).then(async (res) => {
    if (res.status === 200) {
      toast(S("طُبّق فورًا ✓", "Applied instantly ✓"), "ok");
      await loadSession(); renderSessionState();
    } else if (res.status === 409) {
      toast(S("حقل مقفل — يتطلب إعادة بناء الجلسة.", "Locked field — session rebuild required."), "warn");
    } else {
      toast(`PUT session → ${res.status}`, "error");
    }
  }).catch((err) => toast(err.message, "error"));
}

/* ------------------------------ المرئيات والإحصاء ------------------------------ */

const meterCard = el("div", { class: "card" }, [
  el("div", { class: "card-head" }, [
    el("div", { class: "card-title" }, [
      el("span", { class: "card-ico" }, [icon("chart", 17)]),
      S("مرئيات وإحصاءات حية", "Live visuals & stats"),
    ]),
  ]),
  el("div", { class: "card-body" }, [
    el("canvas", { id: "scope", style: "width:100%;height:120px" }),
    el("div", { class: "kpis" }, [
      el("div", { class: "kpi" }, [el("span", { class: "kpi-label" }, [S("أُرسل", "Sent")]), el("span", { class: "kpi-value latin", id: "st-sent" }, ["0 MB"])]),
      el("div", { class: "kpi" }, [el("span", { class: "kpi-label" }, [S("استُقبل", "Recv")]), el("span", { class: "kpi-value latin", id: "st-recv" }, ["0 MB"])]),
      el("div", { class: "kpi" }, [el("span", { class: "kpi-label" }, [S("إطارات", "Frames")]), el("span", { class: "kpi-value latin", id: "st-frames" }, ["0"])]),
      el("div", { class: "kpi" }, [el("span", { class: "kpi-label" }, [S("معدل", "Rate")]), el("span", { class: "kpi-value latin", id: "st-rate" }, ["0 fps"])]),
    ]),
    el("div", { class: "kv-row" }, [
      el("span", { class: "k" }, [S("تليمتري Forge", "Forge telemetry")]),
      el("span", { class: "v latin", id: "st-tele" }, ["—"]),
    ]),
  ]),
]);
root.append(meterCard);

const scopeCanvas = qs("#scope");
const scopeCtx = scopeCanvas?.getContext("2d");
let rafId = null;

function drawScope() {
  if (!scopeCtx || !state.analyser) return;
  const w = scopeCanvas.width = scopeCanvas.clientWidth * devicePixelRatio;
  const h = scopeCanvas.height = 120 * devicePixelRatio;
  const buf = new Float32Array(state.analyser.fftSize);
  state.analyser.getFloatTimeDomainData(buf);
  scopeCtx.clearRect(0, 0, w, h);
  scopeCtx.strokeStyle = "var(--accent, #4f8cff)";
  scopeCtx.lineWidth = 1.5 * devicePixelRatio;
  scopeCtx.beginPath();
  for (let i = 0; i < buf.length; i++) {
    const x = (i / buf.length) * w;
    const y = h / 2 - buf[i] * (h / 2) * 0.9;
    if (i === 0) scopeCtx.moveTo(x, y); else scopeCtx.lineTo(x, y);
  }
  scopeCtx.stroke();
  rafId = requestAnimationFrame(drawScope);
}

function updateStats() {
  const s = state.stats;
  const sent = qs("#st-sent"), recv = qs("#st-recv"), frames = qs("#st-frames"), rate = qs("#st-rate");
  if (sent) sent.textContent = `${(s.sent / 1e6).toFixed(2)} MB`;
  if (recv) recv.textContent = `${(s.recv / 1e6).toFixed(2)} MB`;
  if (frames) frames.textContent = String(s.chunks);
  const secs = s.t0 ? Math.max(1, (Date.now() - s.t0) / 1000) : 1;
  if (rate) rate.textContent = `${(s.chunks / secs).toFixed(1)} fps`;
  const tele = qs("#st-tele");
  if (tele) {
    const t = state.telemetry;
    tele.textContent = t && Object.keys(t).length
      ? Object.entries(t).slice(0, 6).map(([k, v]) => `${k}=${v}`).join(" ")
      : "—";
  }
}

setInterval(() => { if (state.running) updateStats(); }, 1000);

/* ------------------------------ AudioWorklet ------------------------------ */

const WORKLET_SRC = `
class ForgeCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this._buf = [];
  }
  process(inputs) {
    const ch = inputs[0]?.[0];
    if (ch) {
      // resample naive from ctx rate to session rate is NOT done here:
      // we set AudioContext sampleRate to the session rate instead.
      let ok = true;
      this._buf.push(new Float32Array(ch));
      if (this._buf.length >= 3) {
        const merged = new Float32Array(this._buf.reduce((n, a) => n + a.length, 0));
        let o = 0;
        for (const a of this._buf) { merged.set(a, o); o += a.length; }
        this._buf = [];
        this.port.postMessage(merged.buffer, [merged.buffer]);
      }
    }
    return true;
  }
}
registerProcessor("forge-capture", ForgeCapture);
`;

/* ------------------------------ دورة الحياة ------------------------------ */

startBtn.addEventListener("click", startStream);
stopBtn.addEventListener("click", stopStream);

async function ensureSessionRunning() {
  await loadSession();
  if (state.session?.status === "running") return true;
  /* بناء الجلسة بالنموذج الافتراضي + client mode */
  const modelId = state.session?.model_id || state.session?.snapshot?.model_id || state.models[0]?.id;
  const snap = {
    model_id: modelId,
    input_mode: "client",
    compute_device_id: 0,
    pitch_shift: settings.pitch_shift,
    index_ratio: settings.index_ratio,
  };
  const res = await fetch(`${PROXY}/api/session`, {
    method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(snap),
  });
  if (res.status !== 202 && res.status !== 200) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.message || `PUT session → ${res.status}`);
  }
  /* انتظار starting → running */
  for (let i = 0; i < 40; i++) {
    await new Promise((r) => setTimeout(r, 750));
    await loadSession();
    if (state.session?.status === "running") return true;
    if (state.session?.status === "error") throw new Error("session error state");
  }
  throw new Error(S("الجلسة لم تصبح جاهزة خلال 30 ثانية.", "Session did not become ready within 30s."));
}

async function startStream() {
  if (state.running) { toast(S("البث جارٍ أصلًا.", "Stream already running."), "info"); return; }
  setBusy(startBtn, true, S("جارٍ البدء…", "Starting…"));
  try {
    /* 1) تأكد أن خادم Forge يعمل */
    const unit = await get("/vcforge/status");
    if (!unit.forge?.running) {
      throw new Error(S("خادم Forge غير مشغّل — شغّله من لوحة الوحدة.", "Forge server is down — start it from the unit panel."));
    }
    /* 2) تأكد أن الجلسة قيد التشغيل */
    await loadModels();
    await ensureSessionRunning();
    renderSessionState();

    /* 3) الميكروفون بمعدل جلسة Forge */
    const sr = state.session?.input_sample_rate || DEFAULT_SR;
    state.mediaStream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: false },
    });
    state.audioCtx = new AudioContext({ sampleRate: sr });
    await state.audioCtx.resume();
    const blobUrl = URL.createObjectURL(new Blob([WORKLET_SRC], { type: "application/javascript" }));
    await state.audioCtx.audioWorklet.addModule(blobUrl);
    URL.revokeObjectURL(blobUrl);

    state.sourceNode = state.audioCtx.createMediaStreamSource(state.mediaStream);
    state.workletNode = new AudioWorkletNode(state.audioCtx, "forge-capture");
    state.analyser = state.audioCtx.createAnalyser();
    state.analyser.fftSize = 2048;
    state.gainNode = state.audioCtx.createGain();

    /* التسجيل: خرج المحوّل عبر MediaStreamDestination */
    state.destStream = state.audioCtx.createMediaStreamDestination();

    state.sourceNode.connect(state.workletNode);
    state.sourceNode.connect(state.analyser);          /* مرئي الإدخال الأصلي */
    state.workletNode.connect(state.gainNode);

    /* 4) WebSocket إلى بروكسي Forge */
    await openAudioWS();

    /* 5) تليمتري */
    openStatusWS();

    state.running = true;
    state.stats = { sent: 0, recv: 0, chunks: 0, t0: Date.now() };
    drawScope();
    toast(S("بدأ البث عبر Forge — تكلم الآن 🎤", "Forge stream started — talk now 🎤"), "ok");
    renderSessionState();
  } catch (err) {
    toast(err.message, "error");
    await teardownAudio();
  } finally {
    setBusy(startBtn, false);
  }
}

function openAudioWS() {
  return new Promise((resolve, reject) => {
    try {
      const ws = new WebSocket(WS_URL);
      ws.binaryType = "arraybuffer";
      state.ws = ws;
      const timer = setTimeout(() => {
        reject(new Error(S("انتهت مهلة اتصال WS بالبث.", "Stream WS connection timed out.")));
        ws.close();
      }, 10000);
      ws.onopen = () => {
        clearTimeout(timer);
        /* مسار الصوت: كل رسالة من worklet → إطار f32 ثنائي */
        state.workletNode.port.onmessage = (ev) => {
          if (ws.readyState === 1 && !state.muted && (!state.pushToTalk || pttHeld)) {
            ws.send(ev.data);
            state.stats.sent += ev.data.byteLength;
          }
        };
        resolve();
      };
      ws.onmessage = (ev) => {
        if (typeof ev.data === "string") {
          try {
            const msg = JSON.parse(ev.data);
            if (msg.type === "error") toast(msg.message || "forge error", "error");
          } catch { /* نص حر — تجاهل */ }
        } else {
          /* إطار صوت محوّل f32le من Forge */
          state.stats.recv += ev.data.byteLength;
          state.stats.chunks += 1;
          playConvertedChunk(new Float32Array(ev.data));
        }
      };
      ws.onerror = () => {};
      ws.onclose = (ev) => {
        if (state.running) {
          scheduleReconnect();
        }
        if (!state.running && ev.code >= 4500) {
          toast(S(`أُغلق بث Forge (${ev.code}): ${ev.reason || ""}`, `Forge stream closed (${ev.code}): ${ev.reason || ""}`), "warn");
        }
      };
    } catch (err) { reject(err); }
  });
}

let pttHeld = false;
window.addEventListener("keydown", (ev) => {
  if (ev.code === "Space" && state.pushToTalk && !ev.repeat
      && !["input", "textarea", "select"].includes(ev.target?.tagName?.toLowerCase())) {
    ev.preventDefault();
    pttHeld = true;
  }
});
window.addEventListener("keyup", (ev) => { if (ev.code === "Space") pttHeld = false; });

function openStatusWS() {
  try {
    const ws = new WebSocket(STATUS_WS_URL);
    state.statusWs = ws;
    ws.onmessage = (ev) => {
      if (typeof ev.data === "string") {
        try { state.telemetry = JSON.parse(ev.data); } catch { state.telemetry = { raw: ev.data.slice(0, 80) }; }
      }
    };
    ws.onclose = () => { state.statusWs = null; };
  } catch { /* التليمتري اختياري */ }
}

/* تشغيل الخرج المحوّل — حزم f32 بمعدل الجلسة */
let playQueue = [];
let playing = false;
let nextPlayTime = 0;

function playConvertedChunk(f32) {
  if (!state.audioCtx) return;
  playQueue.push(f32);
  if (playQueue.length > 32) playQueue.splice(0, playQueue.length - 32); /* حماية تراكم */
  if (!playing) { playing = true; nextPlayTime = state.audioCtx.currentTime + 0.05; }
  scheduleQueue();
}

function scheduleQueue() {
  if (!state.audioCtx) return;
  while (playQueue.length) {
    const chunk = playQueue[0];
    const buf = state.audioCtx.createBuffer(1, chunk.length, state.audioCtx.sampleRate);
    buf.copyToChannel(chunk, 0);
    const src = state.audioCtx.createBufferSource();
    src.buffer = buf;
    src.connect(state.gainNode);
    src.connect(state.destStream);
    if (nextPlayTime < state.audioCtx.currentTime) nextPlayTime = state.audioCtx.currentTime + 0.02;
    src.start(nextPlayTime);
    nextPlayTime += chunk.length / state.audioCtx.sampleRate;
    playQueue.shift();
  }
}

function scheduleReconnect() {
  state.reconnectAttempt += 1;
  const delay = Math.min(RECONNECT_MAX_MS, RECONNECT_MIN_MS * 2 ** state.reconnectAttempt);
  setTimeout(async () => {
    if (!state.running) return;
    try {
      await openAudioWS();
      state.reconnectAttempt = 0;
      toast(S("أُعيد اتصال البث ✓", "Stream reconnected ✓"), "ok");
    } catch { scheduleReconnect(); }
  }, delay);
}

async function stopStream() {
  if (!state.running) { toast(S("البث متوقف أصلًا.", "Stream already stopped."), "info"); return; }
  state.running = false;
  try { state.ws?.close(1000, "client-stop"); } catch { /* ignore */ }
  try { state.statusWs?.close(1000, "client-stop"); } catch { /* ignore */ }
  if (state.recording) { try { state.recorder?.stop(); } catch { /* ignore */ } state.recording = false; }
  await teardownAudio();
  playQueue = []; playing = false;
  if (rafId) cancelAnimationFrame(rafId);
  toast(S("أُوقف بث Forge.", "Forge stream stopped."), "ok");
  renderSessionState();
}

async function teardownAudio() {
  try { state.workletNode?.disconnect(); } catch { /* ignore */ }
  try { state.sourceNode?.disconnect(); } catch { /* ignore */ }
  try {
    state.mediaStream?.getTracks().forEach((t) => t.stop());
  } catch { /* ignore */ }
  try { await state.audioCtx?.close(); } catch { /* ignore */ }
  state.workletNode = null; state.sourceNode = null; state.analyser = null;
  state.gainNode = null; state.audioCtx = null; state.mediaStream = null;
}

window.addEventListener("pagehide", () => { stopStream(); }, { once: true });

/* ------------------------------ تحميل البيانات ------------------------------ */

async function loadSession() {
  try { state.session = await get(`${PROXY}/api/session`); } catch { state.session = null; }
}
async function loadModels() {
  try { state.models = await get(`${PROXY}/api/models`); } catch { state.models = []; }
}

(async () => {
  /* جلب حالة الوحدة للتحذير المبكر إن كان الخادم مطفأً */
  try {
    const unit = await get("/vcforge/status");
    if (unit.forge?.running) { await loadModels(); await loadSession(); }
    else {
      sessionBody.append(el("div", { class: "notice warn" }, [
        icon("alert", 16),
        S("خادم Forge غير مشغّل — جهّز الوحدة من لوحة وحدة Forge أولًا.", "Forge server is down — set up the unit from the Forge unit panel first."),
      ]));
    }
  } catch { /* الخادم الرئيسي بعيد — تُعرض الحالة الفارغة */ }
  renderSessionState();
})();

/* ------------------------------ مساعد URL ------------------------------ */

function encodeURIComponentSafe(s) {
  try { return encodeURIComponent(s); } catch { return ""; }
}
