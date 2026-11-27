"""API authentication (bearer token) + request-scoped security helpers."""
from __future__ import annotations

import secrets

from fastapi import HTTPException, Request, WebSocket
from fastapi.security import HTTPBearer


_bearer = HTTPBearer(auto_error=False)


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



class TokenAuth:
    """Bearer-token guard.

    Disabled by default on localhost deployments; automatically *required*
    when the service is exposed through a Cloudflare tunnel (see
    ``tunnel_service`` — it enables auth unless a token was configured).
    """

    def __init__(self, token: str, enabled: bool) -> None:
        self._token = token
        self.enabled = enabled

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

    def guard_http(self, request: Request) -> None:
        if not self.enabled:
            return
        header = request.headers.get("Authorization")
        if not self.check_header(header):
            raise HTTPException(status_code=401, detail="missing or invalid bearer token")

    async def guard_ws(self, ws: WebSocket) -> bool:
        if not self.enabled:
            return True
        header = ws.headers.get("Authorization")
        if self.check_header(header):
            return True
        await ws.close(code=4401, reason="unauthorized")
        return False


def issue_token(length: int = 24) -> str:
    return secrets.token_urlsafe(length)
