/* ============================================================
   api.js — عميل API المشترك للاستوديو
   ------------------------------------------------------------
   - مصادقة Bearer عبر localStorage + دعم ?token= للمتصفح
     الأولي (EventSource / audio / img / WebSocket)
   - غلاف fetch مع رسائل خطأ ثنائية اللغة
   - رفع ملفات بتقدم حقيقي (XHR) + إلغاء + مهلة
   - بث SSE واحد مشترك مع إعادة اتصال تدريجية
   - liveData: اشتراك مزدوج (SSE + استقصاء احتياطي)
   - غلاف WebSocket للبث اللحظي
   ============================================================ */

import { S } from "./i18n.js";

export const TOKEN_KEY = "ivs_token";
export const API_BASE = "/api";

/* قفل إعادة التوجيه عند 401 (مرة واحدة لكل تحميل صفحة) */
let API_ON_401 = false;

/* ------------------------------ الأخطاء ------------------------------ */

export class ApiError extends Error {
  constructor(message, status = 0, detail = "") {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

const TOKEN_MSG = () => S(
  "رمز الوصول غير صالح أو مفقود — سجّل الدخول بالرمز من صفحة الدخول",
  "Invalid or missing access token — log in from the login page",
);

const HTTP_AR = () => ({
  400: S("طلب غير صالح (400)", "Bad request (400)"),
  401: TOKEN_MSG(),
  403: S("الوصول مرفوض (403)", "Forbidden (403)"),
  404: S("العنصر غير موجود (404)", "Not found (404)"),
  409: S("تعارض في الحالة — تحقق من النموذج المحمّل (409)", "State conflict — check the loaded model (409)"),
  413: S("الملف أكبر من الحد المسموح (413)", "File exceeds the allowed size (413)"),
  422: S("بيانات غير مقبولة (422)", "Unprocessable data (422)"),
  500: S("خطأ داخلي في الخادم (500)", "Internal server error (500)"),
  502: S("فشل في خدمة خارجية (502)", "Upstream service failed (502)"),
  503: S("الخدمة غير متاحة حاليًا (503)", "Service unavailable (503)"),
});

function mapStatus(status, detail) {
  if (status === 401) return TOKEN_MSG();
  const base = (HTTP_AR()[status]) || S(`خطأ في الشبكة (${status})`, `Network error (${status})`);
  return detail ? `${base} — ${detail}` : base;
}

/* ------------------------------ الرمز ------------------------------ */

export function getToken() {
  try { return localStorage.getItem(TOKEN_KEY) || ""; } catch { return ""; }
}

export function setToken(value) {
  const v = (value || "").trim();
  try {
    if (v) localStorage.setItem(TOKEN_KEY, v);
    else localStorage.removeItem(TOKEN_KEY);
  } catch {
    /* ignore */
  }
  bus.emit("token", v);
  return v;
}

export function clearToken() {
  return setToken("");
}

/** رابط يعمل في عناصر المتصفح الأولية (audio/EventSource/img) عبر ?token= */
export function authUrl(path) {
  const token = getToken();
  const base = `${API_BASE}${path}`;
  if (!token) return base;
  return base + (base.includes("?") ? "&" : "?") + "token=" + encodeURIComponentSafe(token);
}

export const audioUrl = authUrl;

function encodeURIComponentSafe(v) {
  try { return encodeURIComponent(String(v)); } catch { return String(v); }
}

/* ------------------------------ ناقل الأحداث ------------------------------ */

export const bus = {
  _subs: new Map(),
  on(event, handler) {
    if (!this._subs.has(event)) this._subs.set(event, new Set());
    this._subs.get(event).add(handler);
    return () => this._subs.get(event)?.delete(handler);
  },
  emit(event, data) {
    const subs = this._subs.get(event);
    if (!subs) return;
    for (const handler of subs) {
      try { handler(data); } catch (err) { console.error(`bus handler [${event}] failed:`, err); }
    }
  },
};

/* ------------------------------ HTTP ------------------------------ */

async function request(path, options = {}) {
  const headers = Object.assign({}, options.headers || {});
  const token = getToken();
  if (token) headers.Authorization = `Bearer ${token}`;

  let resp;
  try {
    resp = await fetch(`${API_BASE}${path}`, {
      credentials: options.credentials || "same-origin",
      ...options,
      headers,
    });
  } catch {
    throw new ApiError(S("تعذّر الاتصال بالخادم — تأكد من تشغيله", "Cannot reach the server — make sure it is running"), 0);
  }

  if (resp.status === 204) return null;

  if (!resp.ok) {
    let detail = "";
    try {
      const data = await resp.json();
      if (typeof data.detail === "string") detail = data.detail;
      else if (Array.isArray(data.detail)) detail = data.detail.map((d) => d?.msg || "").filter(Boolean).join("؛ ");
    } catch { /* not json */ }
    if (resp.status === 401) {
      bus.emit("auth-error", resp.status);
      /* الجلسة انتهت/غير موجودة — عودة واحدة إلى صفحة الدخول (مع
         مسار العودة) حتى لا تظل الصفحة تدور في حلقة 401.
         التوكن المحفوظ (إن وُجد) يخص الوصول الخارجي ولا يُستخدم هنا
         إلا إذا ضبطه المستخدم بنفسه من الإعدادات. */
      if (!API_ON_401) {
        API_ON_401 = true;
        const next = encodeURIComponent(location.pathname + location.hash);
        location.replace(`/login?next=${next}`);
      }
    }
    throw new ApiError(mapStatus(resp.status, detail), resp.status, detail);
  }

  const ctype = resp.headers.get("content-type") || "";
  if (ctype.includes("application/json")) return resp.json();
  return resp;
}

export function get(path) { return request(path); }
export function post(path, body) {
  return request(path, {
    method: "POST",
    body: body === undefined ? "" : JSON.stringify(body),
    headers: { "Content-Type": "application/json" },
  });
}
export function postForm(path, formData) {
  return request(path, { method: "POST", body: formData });
}
export function del(path) { return request(path, { method: "DELETE" }); }

export async function getText(path) {
  const resp = await request(path, { headers: { Accept: "text/plain" } });
  return typeof resp === "string" ? resp : await resp.text();
}

export async function getBlob(path) {
  const headers = {};
  const token = getToken();
  if (token) headers.Authorization = `Bearer ${token}`;
  let resp;
  try {
    resp = await fetch(`${API_BASE}${path}`, { credentials: "same-origin", headers });
  } catch {
    throw new ApiError(S("تعذّر الاتصال بالخادم", "Cannot reach the server"), 0);
  }
  if (!resp.ok) {
    let detail = "";
    try { detail = (await resp.json()).detail || ""; } catch { /* ignore */ }
    throw new ApiError(mapStatus(resp.status, detail), resp.status, detail);
  }
  return resp.blob();
}

/** رفع multipart بتقدم حقيقي عبر XHR مع إلغاء ومهلة. */
export function postFormWithProgress(path, formData, onProgress, { signal = null, timeoutMs = 600000 } = {}) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API_BASE}${path}`);
    xhr.timeout = timeoutMs;
    const token = getToken();
    if (token) xhr.setRequestHeader("Authorization", `Bearer ${token}`);

    xhr.upload.addEventListener("progress", (ev) => {
      if (ev.lengthComputable && onProgress) onProgress(ev.loaded / ev.total);
    });

    xhr.addEventListener("load", () => {
      let data = null;
      try { data = JSON.parse(xhr.responseText); } catch { /* not json */ }
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(data);
      } else {
        const detail = data?.detail || "";
        reject(new ApiError(mapStatus(xhr.status, typeof detail === "string" ? detail : ""), xhr.status, detail));
      }
    });
    xhr.addEventListener("error", () => reject(new ApiError(S("فشل الإرسال إلى الخادم", "Upload failed"), 0)));
    xhr.addEventListener("timeout", () => reject(new ApiError(S("انتهت مهلة الإرسال", "Upload timed out"), 0)));
    xhr.addEventListener("abort", () => reject(new ApiError("aborted", 0, "aborted")));

    if (signal) {
      if (signal.aborted) { xhr.abort(); return; }
      signal.addEventListener("abort", () => xhr.abort(), { once: true });
    }

    xhr.send(formData);
  });
}

/* ------------------------------ التسميات المشتركة ------------------------------ */

export const ENGINE_LABELS = {
  ready: S("جاهز", "Ready"),
  loading: S("قيد التحميل", "Loading"),
  busy: S("مشغول", "Busy"),
  unavailable: S("غير متاح", "Unavailable"),
  error: S("خطأ", "Error"),
};

export const TRAIN_STATES = {
  idle: S("خامل", "Idle"),
  preparing: S("تجهيز", "Preparing"),
  running: S("يعمل", "Running"),
  paused: S("متوقف مؤقتًا", "Paused"),
  stopping: S("جارٍ الإيقاف", "Stopping"),
  completed: S("اكتمل", "Completed"),
  failed: S("فشل", "Failed"),
  stopped: S("أُوقف", "Stopped"),
};

export const F0_METHODS = [
  { value: "rmvpe", label: S("RMVPE — الأدق للكلام العربي", "RMVPE — most accurate for Arabic speech") },
  { value: "fcpe", label: S("FCPE — سريع وموفّر", "FCPE — fast & light") },
  { value: "pm", label: S("PM — بديل على المعالج (CPU)", "PM — CPU fallback") },
];

export function f0MethodSelect(selected = "rmvpe", id = "") {
  const select = document.createElement("select");
  select.className = "select";
  if (id) select.id = id;
  for (const m of F0_METHODS) {
    const opt = document.createElement("option");
    opt.value = m.value;
    opt.textContent = m.label;
    opt.selected = m.value === selected;
    select.append(opt);
  }
  return select;
}

/* ------------------------------ حارس المغادرة ------------------------------ */

let unloadReason = "";
const _beforeUnload = (ev) => { ev.preventDefault(); ev.returnValue = ""; };

export function setUnloadGuard(reason = "") {
  const had = Boolean(unloadReason);
  unloadReason = reason;
  if (reason && !had) window.addEventListener("beforeunload", _beforeUnload);
  if (!reason && had) window.removeEventListener("beforeunload", _beforeUnload);
}

/* ------------------------------ بث SSE ------------------------------ */

const SSE_EVENTS = ["hello", "system", "training", "optimizer", "hf", "assets", "tunnel", "metrics", "system.metrics", "hf.unit.job", "modelhub.job", "models.updated"];
let sseState = { connected: false };
let sseHandle = null;

bus.on("sse", (state) => { sseState = state || { connected: false }; });

export function isLive() { return sseState.connected === true; }

export function openEvents() {
  if (sseHandle) return sseHandle;
  let attempts = 0;
  let closed = false;
  let source = null;
  let timer = null;
  let graceTimer = null;

  /* 'متصل' تُثبت عند استقبال أي رسالة فعليًا (hello/حدث/تعليق keepalive)،
     لا عند مجرد غياب خطأ — المتصفح يطلق onerror لأي رفق عابر ثم يعيد
     الاتصال من تلقاء نفسه؛ اعتبار كل onerror 'غير متصل' يجعل الشارة
     تتقلب 'متصل/غير متصل' إلى ما لا نهاية عبر الأنفاق العامة
     (trycloudflare يقطع الاتصالات الخاملة دوريًا). */
  const markConnected = () => {
    if (closed) return;
    attempts = 0;
    if (graceTimer) { clearTimeout(graceTimer); graceTimer = null; }
    if (!sseState.connected) bus.emit("sse", { connected: true });
  };

  /* pagehide: الموقع متعدد الصفحات — كل initShell() يفتح SSE جديدًا؛
     دون إغلاق القديم تتضاعف اتصالات شبح (كل صفحة زارها المستخدم تبقي
     بثًا مفتوحًا على الخادم). أغلق النافذة الحالية عند مغادرة الصفحة. */
  const onPageHide = () => {
    if (!closed) {
      closed = true;
      clearTimeout(timer);
      if (graceTimer) { clearTimeout(graceTimer); graceTimer = null; }
      if (source) { try { source.close(); } catch { /* ignore */ } }
      source = null;
      sseHandle = null;
      window.removeEventListener("pagehide", onPageHide);
    }
  };
  window.addEventListener("pagehide", onPageHide, { once: true });

  const connect = () => {
    if (closed) return;
    source = new EventSource(authUrl("/events"));
    source.addEventListener("hello", () => {
      attempts = 0;
      markConnected();
    });
    source.onmessage = () => { markConnected(); };          /* keepalive/غير مسمّى */
    for (const name of SSE_EVENTS) {
      source.addEventListener(name, (ev) => {
        if (name === "hello") return;
        markConnected();
        let payload;
        try { payload = JSON.parse(ev.data); } catch { return; }
        if (payload && typeof payload === "object" && "payload" in payload && payload.payload != null) {
          payload = payload.payload;
        }
        bus.emit(name, payload);
      });
    }
    source.onerror = () => {
      /* حقنة صبر 6 ث: onerror يُطلق لأي انتقال شبكي عابر (والأنفاق
         العامة تقطع الاتصالات الخاملة دوريًا ثم يعيد المتصفح فتحها
         فورًا). الشارة تظل 'متصل' طالما عادت الرسائل خلال 6 ثوانٍ؛
         فقط عند صمت كامل عندها نُعلن 'غير متصل' وننتقل للاستقصاء.
         كنا نغلق فورًا ونعيد بـbackoff أُسّي يصل 32 ث — كان يجعل
         النافذة 'غير متصل' أطول من الانقطاع نفسه ويقلب الشارة
         'متصل/غير متصل' إلى ما لا نهاية. */
      try { source.close(); } catch { /* ignore */ }
      source = null;
      if (closed) return;
      attempts += 1;
      const delay = Math.min(5000, 700 * Math.min(attempts, 6));
      timer = setTimeout(connect, delay);
      if (graceTimer) clearTimeout(graceTimer);
      graceTimer = setTimeout(() => {
        graceTimer = null;
        if (sseState.connected) bus.emit("sse", { connected: false });
      }, 6000);
    };
  };

  connect();

  sseHandle = {
    close() {
      closed = true;
      clearTimeout(timer);
      if (graceTimer) { clearTimeout(graceTimer); graceTimer = null; }
      if (source) { try { source.close(); } catch { /* ignore */ } }
      window.removeEventListener("pagehide", onPageHide);
      if (sseState.connected) bus.emit("sse", { connected: false });
      sseHandle = null;
    },
    restart() {
      this.close();
      return openEvents();
    },
  };
  return sseHandle;
}

/**
 * اشتراك بيانات حية: يعمل عبر SSE عند توفره، وعبر الاستقصاء
 * عند انقطاعه. يعيد دالة إلغاء.
 */
export function liveData(eventName, handler, pollFn, pollMs = 3000) {
  const off = bus.on(eventName, handler);
  let pollTimer = null;

  const startPolling = () => {
    if (pollTimer || !pollFn) return;
    const tick = async () => {
      if (isLive() || document.visibilityState !== "visible") return;
      try { handler(await pollFn()); } catch { /* keep last state */ }
    };
    pollTimer = setInterval(tick, pollMs);
    tick();
  };
  const stopPolling = () => { clearInterval(pollTimer); pollTimer = null; };

  const offSse = bus.on("sse", (state) => {
    if (state?.connected) stopPolling();
    else startPolling();
  });

  /* لا نبقى على الاستقصاء أبدًا ونحن بلا بث مفتوح: افتح SSE أولًا ثم دع
     الأحداث توقف الاستقصاء (بدء الاستقصاء قبل hello مباشرة كان يجعل
     الصفحة تبدأ 'غير متصل' لعدة ثوانٍ في كل تحميل). */
  openEvents();
  if (!isLive()) startPolling();

  return () => { off(); offSse(); stopPolling(); };
}

/* ------------------------------ WebSocket للبث اللحظي ------------------------------ */

export function openRealtimeWS(token = getToken()) {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const url = `${proto}://${location.host}/api/realtime/ws?token=${encodeURIComponentSafe(token || "")}`;
  const socket = new WebSocket(url);
  socket.binaryType = "arraybuffer";

  const wrap = {
    socket,
    onopen: null,
    ontext: null,
    onbinary: null,
    onclose: null,
    onerror: null,
    readyState: () => socket.readyState,
    sendText(obj) { if (socket.readyState === 1) socket.send(JSON.stringify(obj)); },
    sendBinary(buf) { if (socket.readyState === 1) socket.send(buf); },
    close() {
      try { socket.close(1000, "client-stop"); } catch { /* ignore */ }
    },
  };

  socket.onopen = (ev) => { if (wrap.onopen) wrap.onopen(ev); };
  socket.onmessage = (ev) => {
    if (typeof ev.data === "string") {
      let msg = null;
      try { msg = JSON.parse(ev.data); } catch { msg = { type: "error", message: "bad json" }; }
      if (wrap.ontext) wrap.ontext(msg, ev);
    } else if (wrap.onbinary) {
      wrap.onbinary(ev.data, ev);
    }
  };
  socket.onclose = (ev) => { if (wrap.onclose) wrap.onclose(ev); };
  socket.onerror = (ev) => { if (wrap.onerror) wrap.onerror(ev); };

  return wrap;
}
