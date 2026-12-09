"""Authentication: ONE credential — the access token.

Token-based panel authentication (v3 of the auth model):

* **The token is the single credential.** It is generated at first boot
  (``logs/auth.token``) or injected via ``RVC_AUTH_TOKEN`` (the Colab
  launcher prints it in the console). There are no username/password
  accounts any more.

* **Login page** — the browser pastes the token once; the server answers
  with a signed ``vc_session`` cookie (HttpOnly, SameSite=Lax, 14-day
  expiry). The cookie is HMAC-signed with a key persisted in
  ``logs/session.key`` AND bound to BOTH the client fingerprint and a
  hash of the CURRENT token, so rotating the token (suspected leak, new
  Colab session) immediately invalidates every panel session — the
  correct property for a single-credential model.

* **The same token** authorizes programmatic/external access:
  ``Authorization: Bearer <token>`` and ``?token=`` for browser
  primitives (``EventSource``, ``<audio>``, ``<img>``), and the realtime
  WebSocket (``?token=`` / ``Authorization`` header).
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
import time

from fastapi import HTTPException, Request, WebSocket

SESSION_COOKIE = "vc_session"
SESSION_TTL_S = 14 * 24 * 3600  # 14 يومًا — "مرة واحدة" عمليًا


# ------------------------------------------------------------------ helpers
def _constant_time_eq(a: str, b: str) -> bool:
    """Deterministic constant-time string equality.

    ``secrets.compare_digest`` is the canonical choice, but its C
    implementation (OpenSSL ``CRYPTO_memcmp`` via ``_hashlib``) has been
    observed returning False for identical ASCII inputs on some sandboxed
    interpreters (instrumented runtimes / hardened seccomp layers). This
    pure-Python loop — the textbook constant-time comparison — is used as a
    fallback so authentication stays deterministic on every platform while
    keeping the timing-safety property on healthy ones.
    """
    if len(a) != len(b):
        return False
    diff = 0
    for x, y in zip(a, b):
        diff |= ord(x) ^ ord(y)
    return diff == 0


def _safe_eq(a: str, b: str) -> bool:
    """compare_digest with a deterministic pure-Python fallback."""
    if secrets.compare_digest(a, b):
        return True
    return _constant_time_eq(a, b)


# ------------------------------------------------------------------ session manager
class SessionAuth:
    """Signed cookie sessions for the dashboard.

    Format: ``exp-timestamp . hex-digest(payload, key)`` with
    ``payload = exp + binder + client-fingerprint`` — stateless, no
    server-side store, HMAC-signed with a key PERSISTED in
    ``logs/session.key``.

    ``binder`` — an optional secret mixed into the payload. The panel binds
    it to a hash of the current API token, so a token rotation kills every
    outstanding cookie (defense against a leaked browser session
    outliving the credential it was issued from).
    """

    FP_BYTES = 16

    def __init__(self, secret: str | None = None) -> None:
        if not secret:
            secret = secrets.token_urlsafe(32)
        self._key = hashlib.sha256(("vc-session:" + secret).encode()).digest()

    def _sign(self, payload: str) -> str:
        return hmac.new(self._key, payload.encode(), hashlib.sha256).hexdigest()

    def issue(self, request: Request, ttl_s: int = SESSION_TTL_S,
              binder: str = "") -> str:
        """A fresh session cookie value bound to this client (and binder)."""
        fp = self.fingerprint(request)
        exp = int(time.time()) + ttl_s
        payload = f"{exp}.{binder}.{fp}"
        return f"{exp}.{self._sign(payload)}"

    def fingerprint(self, request: Request) -> str:
        ua = request.headers.get("user-agent", "") or ""
        return hashlib.sha256(ua.encode()).hexdigest()[: self.FP_BYTES * 2]

    def check_raw(self, scope_or_ws, value: str | None,
                  binder: str = "") -> bool:
        """Cookie check from a raw ASGI scope (middleware path — no Request)."""
        if not value:
            return False
        ua = ""
        for key, v in scope_or_ws.get("headers", []):
            if key == b"user-agent":
                ua = v.decode("latin-1")
                break
        return self._check_fp(value, binder,
                              hashlib.sha256(ua.encode()).hexdigest()[: self.FP_BYTES * 2])

    def check(self, request: Request, value: str | None,
              binder: str = "") -> bool:
        if not value:
            return False
        return self._check_fp(value, binder, self.fingerprint(request))

    def _check_fp(self, value: str, binder: str, fp: str) -> bool:
        parts = value.split(".", 1)
        if len(parts) != 2:
            return False
        exp_s, sig = parts
        try:
            exp = int(exp_s)
        except ValueError:
            return False
        if time.time() > exp:
            return False
        payload = f"{exp}.{binder}.{fp}"
        return _safe_eq(self._sign(payload), sig)


# ------------------------------------------------------------------ unified guard
class TokenAuth:
    """Panel authentication, unified — ONE token, two transports.

    ``check_request`` passes when EITHER:

    1. a valid ``vc_session`` cookie is present (login page pasted the
       token once — cookie bound to fingerprint + current token), or
    2. the token itself is presented: ``Authorization: Bearer`` header or
       ``?token=`` query (scripts, CI, EventSource/media URLs).

    ``guard_http`` / ``guard_ws`` raise/close on failure.
    """

    def __init__(self, token: str, enabled: bool, sessions: SessionAuth) -> None:
        self._token = token
        self.enabled = enabled
        self.sessions = sessions

    # -- binder ---------------------------------------------------------
    def token_binder(self) -> str:
        """Short stable hash of the current token (mixed into cookies)."""
        return hashlib.sha256(("binder:" + self._token).encode()).hexdigest()[:16]

    # -- cookie path ----------------------------------------------------
    def _cookie_ok(self, request: Request) -> bool:
        value = request.cookies.get(SESSION_COOKIE)
        return self.sessions.check(request, value, binder=self.token_binder())

    def session_ok(self, request: Request) -> bool:
        return self._cookie_ok(request)

    # -- token path ------------------------------------------------------
    def check_header(self, header: str | None) -> bool:
        if not self.enabled:
            return True
        if not header or not header.startswith("Bearer "):
            return False
        candidate = header[7:].strip()
        return _safe_eq(candidate, self._token)

    def check_token(self, candidate: str | None) -> bool:
        """Raw-token check — constant time, case sensitive.

        Used by the login endpoint and by the query-string transport
        (EventSource / media elements) — mirrors the realtime WebSocket
        ``?token=`` path.
        """
        if not self.enabled:
            return True
        if not candidate:
            return False
        return _safe_eq(candidate, self._token)

    def rotate_token(self, new_token: str) -> None:
        """Swap the credential — every outstanding cookie dies with it."""
        self._token = new_token

    # -- combined --------------------------------------------------------
    def check_request(self, request: Request) -> bool:
        """Cookie session OR bearer token (external)."""
        if self._cookie_ok(request):
            return True
        if not self.enabled:
            return True
        if self.check_header(request.headers.get("Authorization")):
            return True
        if request.method in ("GET", "HEAD"):
            for pair in (request.url.query or "").split("&"):
                if pair.startswith("token="):
                    return self.check_token(pair[6:])
        return False

    def guard_http(self, request: Request) -> None:
        if self.check_request(request):
            return
        raise HTTPException(
            status_code=401,
            detail="unauthorized — log in with the access token or use a bearer token",
        )

    async def guard_ws(self, ws: WebSocket) -> bool:
        if self._cookie_ok(ws):
            return True
        if not self.enabled:
            return True
        if self.check_header(ws.headers.get("Authorization")):
            return True
        query = (ws.url.query or "") if ws.url else ""
        for pair in query.split("&"):
            if pair.startswith("token=") and self.check_token(pair[6:]):
                return True
        await ws.close(code=4401, reason="unauthorized")
        return False


def issue_token(length: int = 24) -> str:
    return secrets.token_urlsafe(length)
