"""Panel authentication routes — login/logout/account + session status.

Login flow (design: one username+password pair, no tokens in the panel):
``POST /api/auth/login``  → sets the ``vc_session`` cookie (14 days)
``POST /api/auth/setup``  → first-run account creation (only when no users exist)
``POST /api/auth/logout`` → clears the cookie
``GET  /api/auth/status`` → who is logged in / whether setup is needed

The bearer token stays orthogonal: it authorizes external/programmatic
access and is NOT needed (nor used) inside the control panel.
"""
from __future__ import annotations

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, Field

from rvc_platform.infrastructure.security.auth import (
    SESSION_COOKIE,
    SESSION_TTL_S,
    UserStore,
)

router = APIRouter(prefix="/api/auth", tags=["auth"])

USERNAME_MIN = 3
USERNAME_MAX = 32
PASSWORD_MIN = 8


class LoginBody(BaseModel):
    username: str = Field(min_length=USERNAME_MIN, max_length=USERNAME_MAX)
    password: str = Field(min_length=PASSWORD_MIN, max_length=256)


def _users(request: Request) -> UserStore:
    return request.app.state.services["auth"].users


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
    users: UserStore = auth.users
    logged_in = auth.session_ok(request)
    user = None
    if logged_in:
        cookie = request.cookies.get(SESSION_COOKIE, "")
        # اسم المستخدم غير مضمّن في الكوكي (بدون هوية قابلة للتسريب) —
        # نعيد حالة مجردة: مسجّل/غير مسجّل فقط.
        user = "panel-user"
    return {
        "logged_in": logged_in,
        "user": user,
        "needs_setup": users.empty(),
        "accounts": users.count(),
        "token_auth_enabled": auth.enabled,
        "mode": "session-cookie",
    }


@router.post("/login")
def login(body: LoginBody, request: Request, response: Response):
    users = _users(request)
    if users.empty():
        return {"ok": False, "needs_setup": True,
                "detail": "no accounts yet — create one first (setup)"}
    if not users.check(body.username, body.password):
        # 401 مع بنية ثابتة حتى لا تُستخدم الرسالة لتمييز أسماء المستخدمين
        response.status_code = 401
        return {"ok": False, "detail": "بيانات الدخول غير صحيحة",
                "needs_setup": False}
    auth = request.app.state.services["auth"]
    _set_session_cookie(response, auth.sessions.issue(request))
    return {"ok": True, "logged_in": True}


@router.post("/setup")
def setup(body: LoginBody, request: Request, response: Response):
    """One-time first-account creation — only allowed while no accounts exist."""
    users = _users(request)
    if not users.empty():
        response.status_code = 409
        return {"ok": False, "detail": "حساب موجود بالفعل — استخدم تسجيل الدخول"}
    users.create(body.username, body.password)
    auth = request.app.state.services["auth"]
    _set_session_cookie(response, auth.sessions.issue(request))
    return {"ok": True, "logged_in": True, "created": body.username}


@router.post("/logout")
def logout(request: Request, response: Response):
    response.delete_cookie(SESSION_COOKIE, path="/")
    return {"ok": True, "logged_in": False}
