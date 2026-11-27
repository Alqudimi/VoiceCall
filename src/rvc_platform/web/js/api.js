/* ============================================================
   api.js — shared client for the Iraqi Voice Studio API.
   - bearer-token auth (localStorage "ivs_token")
   - fetch wrapper + Arabic error mapping
   - toasts, confirm modal, tiny event bus
   - formatting + DOM helpers
   - realtime WebSocket wrapper
   ============================================================ */

export const TOKEN_KEY = "ivs_token";
export const API_BASE = "/api";

/* ------------------------------ errors ------------------------------ */

export class ApiError extends Error {
  constructor(message, status = 0, detail = "") {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

const TOKEN_MSG = "الرمز غير صالح أو مفقود — أضف الرمز من تبويب الإعدادات";

const HTTP_AR = {
  400: "طلب غير صالح (400)",
  401: TOKEN_MSG,
  403: "الوصول مرفوض (403)",
  404: "العنصر غير موجود (404)",
  409: "تعارض في الحالة — تحقق من النموذج المحمّل (409)",
  413: "الملف أكبر من الحد المسموح (413)",
  422: "بيانات غير مقبولة (422)",
  500: "خطأ داخلي في الخادم (500)",
  502: "فشل في خدمة خارجية (502)",
  503: "الخدمة غير متاحة حاليًا (503)",
};

function mapStatus(status, detail) {
  if (status === 401) return TOKEN_MSG;
  const base = HTTP_AR[status] || `خطأ في الشبكة (${status})`;
  return detail ? `${base} — ${detail}` : base;
}

/* ------------------------------ token ------------------------------ */

export function getToken() {
  try {
    return localStorage.getItem(TOKEN_KEY) || "";
  } catch {
    return "";
  }
}

export function setToken(value) {
  try {
    const v = (value || "").trim();
    if (v) localStorage.setItem(TOKEN_KEY, v);
    else localStorage.removeItem(TOKEN_KEY);
    bus.emit("token", v);
    return v;
  } catch {
    toast("تعذّر حفظ الرمز في هذا المتصفح (تخزين محجوب)", "error");
    return "";
  }
}

export function clearToken() {
  return setToken("");
}

function authHeaders() {
  const token = getToken();
  return token ? { Authorization: `Bearer ${token}` } : {};
}

/** Authenticated URL for browser primitives that cannot set headers
 *  (<audio src>, EventSource, <img>): appends ?token= when present.
 *  The backend guard accepts the query transport on GET/HEAD only —
 *  the same pattern the realtime WebSocket already uses. */
export function authUrl(path) {
  const token = getToken();
  if (!token) return `${API_BASE}${path}`;
  const joiner = path.includes("?") ? "&" : "?";
  return `${API_BASE}${path}${joiner}token=${encodeURIComponent(token)}`;
}

/** Convenience alias for inline audio elements. */
export function audioUrl(path) { return authUrl(path); }

/* ------------------------------ local prefs ------------------------------ */

export function saveLocal(key, value) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
    return true;
  } catch {
    return false;
  }
}

export function loadLocal(key, fallback = null) {
  try {
    const raw = localStorage.getItem(key);
    if (raw === null) return fallback;
    return JSON.parse(raw);
  } catch {
    return fallback;
  }
}

export function removeLocal(key) {
  try { localStorage.removeItem(key); } catch { /* ignore */ }
}

/* ------------------------------ event bus ------------------------------ */

export const bus = {
  _subs: new Map(),
  on(event, handler) {
    if (!this._subs.has(event)) this._subs.set(event, new Set());
    this._subs.get(event).add(handler);
    return () => this._subs.get(event).delete(handler);
  },
  emit(event, data) {
    const subs = this._subs.get(event);
    if (subs) for (const fn of subs) {
      try { fn(data); } catch (e) { console.error("bus handler failed", e); }
    }
  },
};

/* ------------------------------ toasts ------------------------------ */

let toastRoot = null;
const toastKeys = new Map(); // dedupe identical in-flight messages

function ensureToastRoot() {
  if (!toastRoot) toastRoot = document.getElementById("toasts");
  return toastRoot;
}

export function toast(message, type = "info", timeoutMs = 0, options = {}) {
  const root = ensureToastRoot();
  if (!root) return;
  const key = `${type}::${message}`;
  const now = Date.now();
  if (toastKeys.has(key) && now - toastKeys.get(key) < 1500) return; // dedupe
  toastKeys.set(key, now);
  const item = el("div", { class: `toast ${type}` });
  const msg = el("div", { class: "t-msg" });
  msg.textContent = message;
  item.append(msg);
  if (options.actionLabel && typeof options.onAction === "function") {
    const act = el("button", { class: "t-action", type: "button" }, [options.actionLabel]);
    act.addEventListener("click", () => { options.onAction(); kill(); });
    item.append(act);
  }
  const close = el("button", { class: "t-close", type: "button", title: "إغلاق" });
  close.setAttribute("aria-label", "إغلاق التنبيه");
  close.textContent = "\u00d7";
  item.append(close);
  root.append(item);
  const ttl = timeoutMs || (type === "error" ? 9000 : 4500);
  const kill = () => {
    item.style.opacity = "0";
    setTimeout(() => item.remove(), 250);
  };
  close.addEventListener("click", kill);
  setTimeout(kill, ttl);
  while (root.children.length > 5) root.firstElementChild.remove();
}

/* ------------------------------ confirm modal ------------------------------ */

export function confirmDialog({ title = "تأكيد", message = "", confirmText = "تأكيد", cancelText = "إلغاء", danger = false } = {}) {
  return new Promise((resolve) => {
    const root = document.getElementById("modal-root");
    if (!root) { resolve(false); return; }

    const backdrop = el("div", { class: "backdrop" });
    const box = el("div", { class: "modal", role: "dialog", "aria-modal": "true", "aria-label": title });
    const h = el("h3", {}, [title]);
    const p = el("p", {}, [message]);
    const actions = el("div", { class: "modal-actions" });
    const cancel = el("button", { class: "btn ghost", type: "button" }, [cancelText]);
    const ok = el("button", { class: `btn ${danger ? "danger" : "primary"}`, type: "button" }, [confirmText]);
    actions.append(cancel, ok);
    box.append(h, p, actions);
    root.append(backdrop, box);
    root.classList.add("open");

    let done = false;
    const onKey = (ev) => {
      if (ev.key === "Escape") { ev.stopPropagation(); finish(false); }
      else if (ev.key === "Tab") {
        // simple focus trap: cycle ok <-> cancel
        ev.preventDefault();
        if (document.activeElement === ok) cancel.focus();
        else ok.focus();
      }
    };
    const finish = (result) => {
      if (done) return;
      done = true;
      document.removeEventListener("keydown", onKey, true);
      root.classList.remove("open");
      backdrop.remove();
      box.remove();
      resolve(result);
    };
    cancel.addEventListener("click", () => finish(false));
    ok.addEventListener("click", () => finish(true));
    backdrop.addEventListener("click", () => finish(false));
    document.addEventListener("keydown", onKey, true);
    ok.focus();
  });
}

/* ------------------------------ core request ------------------------------ */

async function parseError(res) {
  let detail = "";
  try {
    const data = await res.json();
    if (typeof data?.detail === "string") detail = data.detail;
    else if (Array.isArray(data?.detail) && data.detail.length) {
      detail = data.detail.map((d) => d?.msg || "").filter(Boolean).join("; ");
    }
  } catch { /* non-json body */ }
  return new ApiError(mapStatus(res.status, detail), res.status, detail);
}

export async function request(path, options = {}) {
  const headers = { ...(options.headers || {}) };
  const token = getToken();
  if (token) headers.Authorization = `Bearer ${token}`;
  let res;
  try {
    res = await fetch(`${API_BASE}${path}`, { ...options, headers });
  } catch (err) {
    throw new ApiError("تعذّر الاتصال بالخادم — تأكد أن المنصة تعمل", 0, String(err));
  }
  if (!res.ok) {
    if (res.status === 401) toast(TOKEN_MSG, "error");
    throw await parseError(res);
  }
  if (res.status === 204) return null;
  const ctype = res.headers.get("content-type") || "";
  if (ctype.includes("application/json")) return res.json();
  return res;
}

export function get(path) { return request(path, { method: "GET" }); }

export function post(path, body) {
  return request(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? "" : JSON.stringify(body),
  });
}

export function postForm(path, formData) {
  return request(path, { method: "POST", body: formData });
}

export function del(path) { return request(path, { method: "DELETE" }); }

/** Plain-text GET (training logs). */
export async function getText(path) {
  const res = await request(path, { method: "GET" });
  if (typeof res === "string") return res;
  return res.text();
}

/** Binary GET honoring auth — returns a Blob (audio results, etc.). */
export async function getBlob(path) {
  const headers = authHeaders();
  let res;
  try {
    res = await fetch(`${API_BASE}${path}`, { headers });
  } catch (err) {
    throw new ApiError("تعذّر الاتصال بالخادم", 0, String(err));
  }
  if (!res.ok) {
    if (res.status === 401) toast(TOKEN_MSG, "error");
    throw await parseError(res);
  }
  return res.blob();
}

/** Multipart POST with genuine upload progress (XMLHttpRequest).
 *  Supports cancellation (AbortSignal) and a hard timeout (default 10 min —
 *  model uploads over slow links can be large; audio is far smaller). */
export function postFormWithProgress(path, formData, onProgress, options = {}) {
  const { signal = null, timeoutMs = 600_000 } = options;
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API_BASE}${path}`);
    xhr.timeout = timeoutMs; // makes the timeout handler below actually fire
    const token = getToken();
    if (token) xhr.setRequestHeader("Authorization", `Bearer ${token}`);
    xhr.responseType = "text";
    const onAbort = () => {
      xhr.abort();
      reject(new ApiError("أُلغي الإرسال", 0, "aborted"));
    };
    if (signal) {
      if (signal.aborted) { onAbort(); return; }
      signal.addEventListener("abort", onAbort, { once: true });
    }
    xhr.upload.addEventListener("progress", (ev) => {
      if (ev.lengthComputable && onProgress) onProgress(ev.loaded / ev.total);
    });
    xhr.addEventListener("error", () => {
      if (signal) signal.removeEventListener("abort", onAbort);
      reject(new ApiError("تعذّر الاتصال أثناء الإرسال", 0));
    });
    xhr.addEventListener("timeout", () => {
      if (signal) signal.removeEventListener("abort", onAbort);
      reject(new ApiError("انتهت مهلة الإرسال", 0));
    });
    xhr.addEventListener("load", () => {
      if (signal) signal.removeEventListener("abort", onAbort);
      let data = null;
      try { data = JSON.parse(xhr.responseText); } catch { /* not json */ }
      if (xhr.status >= 200 && xhr.status < 300) { resolve(data); return; }
      if (xhr.status === 401) toast(TOKEN_MSG, "error");
      let detail = "";
      if (typeof data?.detail === "string") detail = data.detail;
      reject(new ApiError(mapStatus(xhr.status, detail), xhr.status, detail));
    });
    xhr.send(formData);
  });
}

/* ------------------------------ SSE live stream ------------------------------ */

/**
 * Single shared EventSource for the whole SPA. The server pushes named
 * events (system / training / optimizer / hf / assets / tunnel / metrics
 * / system.metrics) which are bridged 1:1 onto the client-side bus —
 * views subscribe with bus.on("system", ...) exactly like before, but
 * get push updates instead of polling while the stream is alive.
 *
 * Reconnects with capped exponential backoff; the connection state is
 * published on the bus as "sse" ({connected:bool}) so views can decide
 * whether to keep their polling fallback alive.
 */
const SSE_EVENTS = ["hello", "system", "training", "optimizer", "hf",
  "assets", "tunnel", "metrics", "system.metrics", "hf.unit.job"];

export function openEvents() {
  if (typeof EventSource === "undefined") return { close() {} };
  let source = null;
  let attempts = 0;
  let closed = false;
  let reconnectTimer = null;

  const connect = () => {
    if (closed) return;
    const url = authUrl("/events");
    try {
      source = new EventSource(url);
    } catch {
      bus.emit("sse", { connected: false });
      return;
    }
    source.addEventListener("hello", () => {
      attempts = 0;
      bus.emit("sse", { connected: true });
    });
    for (const name of SSE_EVENTS) {
      source.addEventListener(name, (ev) => {
        let payload = null;
        try { payload = JSON.parse(ev.data); } catch { payload = null; }
        if (payload === null) return;
        // bus events carry {topic, ts, payload}; snapshots are raw dicts
        const data = name === "system.metrics" ? payload : (payload.payload ?? payload);
        bus.emit(name, data);
      });
    }
    source.onerror = () => {
      if (closed) return;
      bus.emit("sse", { connected: false });
      try { source.close(); } catch { /* already closed */ }
      source = null;
      attempts += 1;
      const delay = Math.min(30_000, 1000 * 2 ** Math.min(attempts, 5));
      reconnectTimer = setTimeout(connect, delay);
    };
  };

  connect();
  return {
    close() {
      closed = true;
      if (reconnectTimer) clearTimeout(reconnectTimer);
      try { if (source) source.close(); } catch { /* noop */ }
      bus.emit("sse", { connected: false });
    },
  };
}

/** Whether the SSE stream is currently delivering push updates. */
export function isLive() { return !!sseState.connected; }

const sseState = { connected: false };
bus.on("sse", (state) => {
  if (state && typeof state.connected === "boolean") sseState.connected = state.connected;
});

/**
 * Dual-mode data subscription: handler receives push events while the SSE
 * stream is alive; when it is not, pollFn runs every pollMs as a fallback.
 * Returns a cleanup function (views call it from their cleanup()).
 */
export function liveData(eventName, handler, pollFn, pollMs = 3000) {
  const off = bus.on(eventName, handler);
  let timer = null;
  const startPolling = () => {
    if (timer || !pollFn) return;
    const tick = async () => {
      if (!sseState.connected) {
        try { handler(await pollFn()); } catch { /* poll errors surface elsewhere */ }
      }
    };
    timer = setInterval(tick, pollMs);
    tick();
  };
  const stopPolling = () => { if (timer) { clearInterval(timer); timer = null; } };
  const offSse = bus.on("sse", (state) => {
    if (state?.connected) stopPolling();
    else startPolling();
  });
  if (!sseState.connected) startPolling();
  return () => { off(); offSse(); stopPolling(); };
}

/* ------------------------------ unload guard ------------------------------ */

let unloadGuardReason = "";

/** Register an active operation (streaming / recording / optimization)
 *  so leaving or refreshing the page asks for confirmation first. */
export function setUnloadGuard(reason = "") {
  unloadGuardReason = reason;
}

if (typeof window !== "undefined") {
  window.addEventListener("beforeunload", (ev) => {
    if (!unloadGuardReason) return;
    ev.preventDefault();
    ev.returnValue = ""; // Chrome legacy
  });
}

/* ------------------------------ websocket wrapper ------------------------------ */

/**
 * Opens the realtime WebSocket with the optional bearer token.
 * Returns a small wrapper: sendText(obj), sendBinary(arrayBuffer), close(),
 * and event hooks assigned by the caller (onopen / ontext / onbinary / onclose / onerror).
 */
export function openRealtimeWS(token = getToken()) {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const url = `${proto}://${location.host}${API_BASE}/realtime/ws${token ? `?token=${encodeURIComponent(token)}` : ""}`;
  const ws = new WebSocket(url);
  ws.binaryType = "arraybuffer";

  const wrapper = {
    socket: ws,
    onopen: null,
    ontext: null,
    onbinary: null,
    onclose: null,
    onerror: null,
    readyState: () => ws.readyState,
    sendText(obj) {
      if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj));
    },
    sendBinary(buffer) {
      if (ws.readyState === WebSocket.OPEN) ws.send(buffer);
    },
    close() {
      try { if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) ws.close(1000, "client-stop"); }
      catch { /* already closed */ }
    },
  };

  ws.addEventListener("open", () => { if (wrapper.onopen) wrapper.onopen(); });
  ws.addEventListener("message", (ev) => {
    if (typeof ev.data === "string") {
      let msg = null;
      try { msg = JSON.parse(ev.data); } catch { msg = { type: "error", message: "bad json" }; }
      if (wrapper.ontext) wrapper.ontext(msg);
    } else if (wrapper.onbinary) {
      wrapper.onbinary(ev.data);
    }
  });
  ws.addEventListener("close", (ev) => { if (wrapper.onclose) wrapper.onclose(ev.code, ev.reason); });
  ws.addEventListener("error", () => { if (wrapper.onerror) wrapper.onerror(); });
  return wrapper;
}

/* ------------------------------ DOM helpers ------------------------------ */

export function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "dataset") Object.assign(node.dataset, value);
    else if (key.startsWith("on") && typeof value === "function") node.addEventListener(key.slice(2), value);
    else if (value === true) node.setAttribute(key, "");
    else node.setAttribute(key, String(value));
  }
  const flat = [];
  const collect = (child) => {
    if (Array.isArray(child)) child.forEach(collect);
    else flat.push(child);
  };
  collect(Array.isArray(children) ? children : [children]);
  for (const child of flat) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child.nodeType ? child : document.createTextNode(String(child)));
  }
  return node;
}

export function qs(selector, root = document) { return root.querySelector(selector); }
export function qsa(selector, root = document) { return Array.from(root.querySelectorAll(selector)); }

export function clear(node) { while (node.firstChild) node.firstChild.remove(); return node; }

export function icon(name, size = 18) {
  const paths = {
    upload: "M12 3 L12 15 M7 8 L12 3 L17 8 M4 17 L4 19 L20 19 L20 17",
    download: "M12 15 L12 3 M7 10 L12 15 L17 10 M4 17 L4 19 L20 19 L20 17",
    wave: "M3 12 L7 12 L9 7 L12 17 L15 7 L17 12 L21 12",
    alert: "M12 3 L22 20 L2 20 Z M12 10 L12 15 M12 17.5 L12 18.5",
    check: "M4 12 L9 17 L20 6",
    mic: "M12 3 a4 4 0 0 1 4 4 v5 a4 4 0 0 1 -8 0 v-5 a4 4 0 0 1 4 -4 M6 12 a6 6 0 0 0 12 0 M12 18 L12 22",
    micOff: "M12 3 a4 4 0 0 1 4 4 v5 a4 4 0 0 1 -8 0 v-5 a4 4 0 0 1 4 -4 M6 12 a6 6 0 0 0 12 0 M12 18 L12 22 M4 4 L20 20",
    stop: "M6 6 h12 v12 h-12 Z",
    play: "M7 4 L19 12 L7 20 Z",
    copy: "M8 8 h11 v13 h-11 Z M5 16 V4 h11",
    trash: "M4 6 h16 M9 6 V4 h6 v2 M6 6 l1 14 h10 l1-14",
    info: "M12 21 a9 9 0 1 1 0-18 a9 9 0 0 1 0 18 Z M12 11 L12 16 M12 8 L12 8.5",
    refresh: "M20 12 a8 8 0 1 1 -3 -6.2 M20 4 L20 9 L15 9",
    cpu: "M8 8 h8 v8 h-8 Z M5 5 h14 v14 h-14 Z M12 2 V5 M12 19 V22 M2 12 H5 M19 12 H22",
    speaker: "M4 9 L8 9 L13 4 L13 20 L8 15 L4 15 Z M16 9 a4 4 0 0 1 0 6 M18 6.5 a7.5 7.5 0 0 1 0 11",
    ear: "M8 20 a3 3 0 0 0 8 0 M8 20 c0-3 -3-4 -3-8 a7 7 0 0 1 14 0 c0 3 -2 4 -3 6 M12 9 a3 3 0 0 0 -3 3 c0 2 1.5 2.5 2 4",
    chart: "M4 20 V10 M10 20 V4 M16 20 v-7 M22 20 H2",
    gauge: "M12 14 L16 9 M4 18 a9 9 0 1 1 16 0 M12 13.5 a1.5 1.5 0 1 0 0.01 0",
    clock: "M12 21 a9 9 0 1 1 0-18 a9 9 0 0 1 0 18 Z M12 7 L12 12 L16 14",
    db: "M12 3 c4.4 0 8 1.3 8 3 s-3.6 3 -8 3 -8-1.3 -8-3 3.6-3 8-3 M4 6 v12 c0 1.7 3.6 3 8 3 s8-1.3 8-3 V6 M4 12 c0 1.7 3.6 3 8 3 s8-1.3 8-3",
    layers: "M12 3 L22 8 L12 13 L2 8 Z M2 12 L12 17 L22 12 M2 16 L12 21 L22 16",
    shield: "M12 3 L20 6 v6 c0 5 -3.5 7.7 -8 9 c-4.5 -1.3 -8 -4 -8 -9 V6 Z",
    x: "M6 6 L18 18 M18 6 L6 18",
    filter: "M3 5 h18 l-7 8 v6 l-4 2 v-8 Z",
    pause: "M8 5 v14 M16 5 v14",
    bolt: "M13 2 L4 14 h6 L11 22 L20 10 h-6 Z",
    brain: "M9 4 a3 3 0 0 0 -3 3 c-2 0.5 -3 2 -3 4 c0 1.5 1 2.8 2 3.4 C5 16.5 6.3 18 8 18 c0.5 1.2 1.8 2 3.2 2 c1.4 0 2.7 -0.8 3.2 -2 c1.7 0 3 -1.5 3 -3.6 c1 -0.6 2 -1.9 2 -3.4 c0 -2 -1 -3.5 -3 -4 a3 3 0 0 0 -3 -3 c-1 0 -1.9 0.5 -2.4 1.2 C10.9 4.5 10 4 9 4 Z M12 5.2 V20",
    target: "M12 21 a9 9 0 1 1 0-18 a9 9 0 0 1 0 18 Z M12 16 a4 4 0 1 1 0-8 a4 4 0 0 1 0 8 Z M12 13 a1 1 0 1 1 0-2 a1 1 0 0 1 0 2",
    list: "M8 6 h13 M8 12 h13 M8 18 h13 M3.5 6 a0.5 0.5 0 1 0 0.01 0 M3.5 12 a0.5 0.5 0 1 0 0.01 0 M3.5 18 a0.5 0.5 0 1 0 0.01 0",
    flame: "M12 3 c1 3 5 5 5 9 a5 5 0 0 1 -10 0 c0 -2 1 -3.5 2 -5 c0.5 1.5 1.5 2 2.5 2 C10.5 7 11 5 12 3 Z",
    key: "M14 10 a4 4 0 1 0 -4 4 l0.5 0.5 L10 17 H8 v2 H6 v2 H2 v-4 l6.5 -6.5 A4 4 0 0 1 14 10 Z",
    book: "M5 4 h11 a2 2 0 0 1 2 2 v14 H7 a2 2 0 0 1 -2 -2 V4 Z M5 4 v14 M18 20 v-3 H7",
    puzzle: "M10 3 h4 v3 a2 2 0 1 0 4 0 V8 h3 v4 h-3 a2 2 0 1 0 0 4 h3 v5 h-5 v-3 a2 2 0 1 0 -4 0 v3 H7 v-5 H4 a2 2 0 1 1 0 -4 h3 V8 h3 Z",
    search: "M11 4 a7 7 0 1 0 0 14 a7 7 0 0 0 0 -14 Z M16 16 L21 21",
    logout: "M9 4 H5 v16 h4 M14 8 l4 4 -4 4 M8 12 h10",
    heart: "M12 20 C6 15 3 12 3 8.5 C3 6 5 4 7.5 4 c1.8 0 3.4 1 4.5 2.6 C13.1 5 14.7 4 16.5 4 C19 4 21 6 21 8.5 C21 12 18 15 12 20 Z",
  };
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("width", size);
  svg.setAttribute("height", size);
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "1.8");
  svg.setAttribute("stroke-linecap", "round");
  svg.setAttribute("stroke-linejoin", "round");
  svg.setAttribute("aria-hidden", "true");
  svg.style.flex = "0 0 auto";
  const p = document.createElementNS("http://www.w3.org/2000/svg", "path");
  p.setAttribute("d", paths[name] || paths.info);
  svg.append(p);
  return svg;
}

/* ------------------------------ formatting ------------------------------ */

const NF = (digits) => new Intl.NumberFormat("en-US", { maximumFractionDigits: digits });

export function fmtNum(value, digits = 2) {
  const n = Number(value);
  if (!Number.isFinite(n)) return "—";
  return NF(digits).format(n);
}

export function fmtMB(mb) {
  const n = Number(mb);
  if (!Number.isFinite(n) || n <= 0) return "0 MB";
  if (n >= 1024) return `${fmtNum(n / 1024, 2)} GB`;
  return `${fmtNum(n, 1)} MB`;
}

export function fmtGB(gb) {
  const n = Number(gb);
  if (!Number.isFinite(n) || n <= 0) return "—";
  return `${fmtNum(n, 1)} GB`;
}

export function fmtPct(fraction) {
  const n = Number(fraction);
  if (!Number.isFinite(n) || n < 0) return "0%";
  return `${Math.round(Math.min(n, 1) * 100)}%`;
}

/** ms formatting for latency numbers. */
export function fmtMs(ms) {
  const n = Number(ms);
  if (!Number.isFinite(n) || n === 0) return "—";
  return `${fmtNum(n, 1)} ms`;
}

/** epoch timestamp (seconds or ms) → local Arabic-friendly string. */
export function fmtTime(ts) {
  if (!ts) return "—";
  const date = new Date(ts < 1e12 ? ts * 1000 : ts);
  if (isNaN(date.getTime())) return "—";
  const pad = (x) => String(x).padStart(2, "0");
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`;
}

/** Arabic relative time ("قبل 5 دقائق") with graceful aging to absolute. */
export function fmtRelative(ts) {
  if (!ts) return "—";
  const date = new Date(ts < 1e12 ? ts * 1000 : ts);
  if (isNaN(date.getTime())) return "—";
  const diffSec = Math.round((Date.now() - date.getTime()) / 1000);
  if (diffSec < 5) return "الآن";
  if (diffSec < 60) return `قبل ${diffSec} ثانية`;
  if (diffSec < 3600) return `قبل ${Math.floor(diffSec / 60)} دقيقة`;
  if (diffSec < 86400) return `قبل ${Math.floor(diffSec / 3600)} ساعة`;
  if (diffSec < 7 * 86400) return `قبل ${Math.floor(diffSec / 86400)} يوم`;
  return fmtTime(ts).split(" ")[0];
}

/** Clock time only (HH:MM:SS) for compact live tables. */
export function fmtClock(ts) {
  if (!ts) return "—";
  const date = new Date(ts < 1e12 ? ts * 1000 : ts);
  if (isNaN(date.getTime())) return "—";
  const pad = (x) => String(x).padStart(2, "0");
  return `${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`;
}

export function fmtDuration(seconds) {
  const n = Number(seconds);
  if (!Number.isFinite(n)) return "—";
  const m = Math.floor(n / 60);
  const s = Math.round(n % 60);
  return m > 0 ? `${m} د ${s} ث` : `${s} ث`;
}

export function clamp(value, min, max) { return Math.min(max, Math.max(min, value)); }

export function encodeURIComponentSafe(value) {
  return encodeURIComponent(String(value ?? ""));
}

/** Clipboard helper with a legacy fallback for non-secure contexts. */
export async function copyText(text) {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch { /* fall through to the legacy path */ }
  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.append(ta);
    ta.select();
    const ok = document.execCommand("copy");
    ta.remove();
    return ok;
  } catch {
    return false;
  }
}

/* ------------------------------ common labels ------------------------------ */

export const ENGINE_LABELS = {
  ready: "جاهز",
  loading: "قيد التحميل",
  busy: "مشغول",
  unavailable: "غير متاح",
  error: "خطأ",
};

export const TRAIN_STATES = {
  idle: "خامل",
  preparing: "تجهيز",
  running: "يعمل",
  paused: "متوقف مؤقتًا",
  stopping: "جارٍ الإيقاف",
  completed: "اكتمل",
  failed: "فشل",
  stopped: "أُوقف",
};

export const F0_METHODS = [
  { value: "rmvpe", label: "RMVPE — الأدق للكلام العربي" },
  { value: "fcpe", label: "FCPE — سريع وموفّر" },
  { value: "pm", label: "PM — بديل على المعالج (CPU)" },
];

/** Reusable: builds a <select> of f0 methods. */
export function f0MethodSelect(selected = "rmvpe", id = "") {
  const select = el("select", { class: "f0-method", ...(id ? { id } : {}) });
  for (const m of F0_METHODS) {
    const opt = el("option", { value: m.value }, [m.label]);
    if (m.value === selected) opt.selected = true;
    select.append(opt);
  }
  return select;
}

/* ------------------------------ button busy state ------------------------------ */

export function setBusy(button, busy, busyText = "جارٍ التنفيذ…") {
  if (!button) return;
  if (busy) {
    if (!button.dataset.origHtml) button.dataset.origHtml = button.innerHTML;
    button.disabled = true;
    button.innerHTML = "";
    button.append(el("span", { class: "spin" }), document.createTextNode(` ${busyText}`));
  } else {
    button.disabled = false;
    if (button.dataset.origHtml) button.innerHTML = button.dataset.origHtml;
  }
}
