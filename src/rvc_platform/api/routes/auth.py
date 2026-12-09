"""Panel authentication routes — token login, logout, session status.

Token-only design (v3): the access token IS the panel credential.

``POST /api/auth/login``  → body ``{"token": "..."}`` — validates the token
  (constant-time) and sets the ``vc_session`` cookie (14 days, bound to the
  client fingerprint AND to the current token — rotating the token kills
  every cookie).
``POST /api/auth/logout`` → clears the cookie
``GET  /api/auth/status`` → login state + whether token auth is enabled

The same token also works as ``Authorization: Bearer`` / ``?token=`` for
scripts and external access — one credential everywhere.
"""
from __future__ import annotations

import time

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, Field

from rvc_platform.infrastructure.security.auth import (
    SESSION_COOKIE,
    SESSION_TTL_S,
)

router = APIRouter(prefix="/api/auth", tags=["auth"])

TOKEN_MIN = 8
TOKEN_MAX = 512
_LOGIN_DELAY_S = 0.25  # يبطئ أي محاولات تخمين للتوكن


class LoginBody(BaseModel):
    token: str = Field(min_length=TOKEN_MIN, max_length=TOKEN_MAX)


def _set_session_cookie(resp: Response, value: str) -> None:
    resp.set_cookie(
        SESSION_COOKIE,
        value,
        max_age=SESSION_TTL_S,
        httponly=True,
        samesite="lax",
        path="/",
    )


@router.get("/status")
def auth_status(request: Request):
    auth = request.app.state.services["auth"]
    return {
        "logged_in": auth.session_ok(request),
        "token_auth_enabled": auth.enabled,
        "mode": "token",
    }


@router.post("/login")
def login(body: LoginBody, request: Request, response: Response):
    auth = request.app.state.services["auth"]
    if not auth.enabled:
        # المصادقة معطّلة — لا حاجة للتوكن؛ أي نداء API متاح أصلًا
        return {"ok": False, "logged_in": False,
                "detail": "المصادقة معطّلة على هذا الخادم — لا حاجة للدخول"}
    if not auth.check_token(body.token):
        # 401 برسالة ثابتة + تأخير بسيط لإبطاء التخمين
        time.sleep(_LOGIN_DELAY_S)
        response.status_code = 401
        return {"ok": False, "detail": "رمز الدخول غير صحيح"}
    _set_session_cookie(response, auth.sessions.issue(
        request, binder=auth.token_binder()))
    return {"ok": True, "logged_in": True}


@router.post("/logout")
def logout(request: Request, response: Response):
    response.delete_cookie(SESSION_COOKIE, path="/")
    return {"ok": True, "logged_in": False}
