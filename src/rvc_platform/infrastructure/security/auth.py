"""Authentication: browser sessions (username + password, cookie) for the
control panel, bearer token for programmatic/external access.

Two independent credentials, two independent paths:

* **Session (login page)** — one username+password pair, stored in
  ``logs/auth_users.json`` (scrypt-hashed). Successful login sets a signed
  ``vc_session`` cookie (HttpOnly, SameSite=Lax, 14-day expiry). The whole
  dashboard — pages and ``/api/*`` — is authorised by this cookie inside the
  control panel. No token is involved.

* **Bearer token** — kept solely for access *from outside* the panel:
  scripts, CI, tunnels, EventSource/media URLs (``?token=``). When the user
  is authenticated via cookie the bearer check is skipped entirely.

First-run flow: no users file yet → ``/login`` renders a one-time setup
form ("create the admin account") instead of the login form.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import time
from pathlib import Path

from fastapi import HTTPException, Request, WebSocket
from fastapi.security import HTTPBearer

_bearer = HTTPBearer(auto_error=False)

SESSION_COOKIE = "vc_session"
SESSION_TTL_S = 14 * 24 * 3600  # 14 يومًا — "مرة واحدة" عمليًا


# ------------------------------------------------------------------ hashes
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


# ------------------------------------------------------------------ password hashing (scrypt)
def hash_password(password: str, *, salt: bytes | None = None) -> str:
    """scrypt(password, salt) → 'scrypt$<salt-hex>$<key-hex>'."""
    if salt is None:
        salt = secrets.token_bytes(16)
    key = hashlib.scrypt(password.encode(), salt=salt, n=2 ** 14, r=8, p=1, dklen=32)
    return f"scrypt${salt.hex()}${key.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, salt_hex, key_hex = stored.split("$", 2)
    except ValueError:
        return False
    if scheme != "scrypt":
        return False
    try:
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(key_hex)
    except ValueError:
        return False
    candidate = hashlib.scrypt(password.encode(), salt=salt, n=2 ** 14, r=8, p=1, dklen=32)
    return hmac.compare_digest(candidate, expected)


# ------------------------------------------------------------------ user store
class UserStore:
    """The panel's local accounts — ``logs/auth_users.json`` (never in git)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._cache: dict | None = None

    def _load(self) -> dict:
        if self._cache is None:
            try:
                self._cache = json.loads(self.path.read_text(encoding="utf-8"))
            except (FileNotFoundError, json.JSONDecodeError):
                self._cache = {}
        return self._cache

    def _save(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        self._cache = data

    # -- api ------------------------------------------------------------
    def empty(self) -> bool:
        return not self._load()

    def has(self, username: str) -> bool:
        return username in self._load()

    def count(self) -> int:
        return len(self._load())

    def create(self, username: str, password: str) -> None:
        data = self._load()
        data[username] = {
            "hash": hash_password(password),
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        self._save(data)

    def check(self, username: str, password: str) -> bool:
        rec = self._load().get(username)
        if not rec:
            # مقاومة توقيتية تقريبية: نفّرغ hash حتى لو المستخدم غير موجود
            verify_password(password, hash_password("timing-equalizer"))
            return False
        return verify_password(password, rec["hash"])


# ------------------------------------------------------------------ session manager
class SessionAuth:
    """Signed cookie sessions for the dashboard.

    Format: ``exp-timestamp . hex-digest(payload, key)`` with
    ``payload = exp + client-fingerprint`` — stateless, no server-side store,
    HMAC-signed with a key PERSISTED in ``logs/session.key`` — deliberately
    independent from the bearer token so rotating/enabling the token at
    runtime never invalidates live panel sessions.
    """

    FP_BYTES = 16

    def __init__(self, secret: str | None = None) -> None:
        if not secret:
            secret = secrets.token_urlsafe(32)
        self._key = hashlib.sha256(("vc-session:" + secret).encode()).digest()

    def _sign(self, payload: str) -> str:
        return hmac.new(self._key, payload.encode(), hashlib.sha256).hexdigest()

    def issue(self, request: Request, ttl_s: int = SESSION_TTL_S) -> str:
        """A fresh session cookie value bound to this client."""
        fp = self.fingerprint(request)
        exp = int(time.time()) + ttl_s
        payload = f"{exp}.{fp}"
        return f"{exp}.{self._sign(payload)}"

    def fingerprint(self, request: Request) -> str:
        ua = request.headers.get("user-agent", "") or ""
        return hashlib.sha256(ua.encode()).hexdigest()[: self.FP_BYTES * 2]

    def check_raw(self, scope_or_ws, value: str | None) -> bool:
        """Cookie check from a raw ASGI scope (middleware path — no Request)."""
        if not value:
            return False
        ua = ""
        for key, v in scope_or_ws.get("headers", []):
            if key == b"user-agent":
                ua = v.decode("latin-1")
                break
        return self._check_fp(value, hashlib.sha256(ua.encode()).hexdigest()[: self.FP_BYTES * 2])

    def check(self, request: Request, value: str | None) -> bool:
        if not value:
            return False
        return self._check_fp(value, self.fingerprint(request))

    def _check_fp(self, value: str, fp: str) -> bool:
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
        payload = f"{exp}.{fp}"
        return _safe_eq(self._sign(payload), sig)


# ------------------------------------------------------------------ combined guard
class TokenAuth:
    """Panel authentication, unified.

    ``check_request`` passes when EITHER:

    1. a valid ``vc_session`` cookie is present (panel login), or
    2. a valid bearer token / ``?token=`` is present (external access).

    ``guard_http`` / ``guard_ws`` raise/close on failure.
    """

    def __init__(self, token: str, enabled: bool, sessions: SessionAuth,
                 users: UserStore) -> None:
        self._token = token
        self.enabled = enabled
        self.sessions = sessions
        self.users = users

    # -- cookie path ----------------------------------------------------
    def _cookie_ok(self, request: Request) -> bool:
        value = request.cookies.get(SESSION_COOKIE)
        return self.sessions.check(request, value)

    def session_ok(self, request: Request) -> bool:
        return self._cookie_ok(request)

    # -- token path (unchanged semantics) --------------------------------
    def check_header(self, header: str | None) -> bool:
        if not self.enabled:
            return True
        if not header or not header.startswith("Bearer "):
            return False
        candidate = header[7:].strip()
        return _safe_eq(candidate, self._token)

    def check_token(self, candidate: str | None) -> bool:
        """Raw-token check (query-string transport used by EventSource and
        media elements — mirrors the realtime WebSocket ``?token=`` path)."""
        if not self.enabled:
            return True
        if not candidate:
            return False
        return _safe_eq(candidate, self._token)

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
            detail="unauthorized — log in from the panel or use a bearer token",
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
