"""Panel auth: token-only authentication (single credential design).

Covers the token-based auth model:
* login with the access token → ``vc_session`` cookie issued → /api/* works
* wrong token → 401 with a constant message
* logout → cookie cleared → guarded again
* bearer token → the same credential on the external/programmatic path
* rotating the token KILLS every outstanding cookie (binder binding)
* cookie stolen to a different client (UA fingerprint) is rejected
* login page served with the token form
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from rvc_platform.api.app import create_app


@pytest.fixture()
def auth_env(project_env, monkeypatch):
    """Fresh app with token auth enabled + a known access token."""
    monkeypatch.setenv("RVC_AUTH_ENABLED", "1")
    monkeypatch.setenv("RVC_AUTH_TOKEN", "tok-ext-0123456")
    from rvc_platform.infrastructure.config.loader import reset_config

    reset_config()
    app = create_app()
    with TestClient(app) as c:
        yield c


def _auth(c):
    return c.app.state.services["auth"]


def test_token_login_logout_flow(auth_env):
    # الحالة الابتدائية: غير مسجّل — الوضع توكن
    r = auth_env.get("/api/auth/status")
    assert r.status_code == 200
    body = r.json()
    assert body["logged_in"] is False
    assert body["token_auth_enabled"] is True
    assert body["mode"] == "token"
    # لا مفاتيح حسابات قديمة في الاستجابة
    assert "needs_setup" not in body
    assert "accounts" not in body

    # رمز خاطئ → 401 برسالة ثابتة
    r = auth_env.post("/api/auth/login", json={"token": "wrong-token-1"})
    assert r.status_code == 401
    assert r.json()["ok"] is False

    # الرمز الصحيح → كوكي جلسة
    r = auth_env.post("/api/auth/login", json={"token": "tok-ext-0123456"})
    assert r.status_code == 200
    assert r.json()["ok"] is True
    assert "vc_session" in r.cookies

    # الوصول إلى API عبر الكوكي فقط — بلا أي Bearer
    r = auth_env.get("/api/system")
    assert r.status_code == 200

    # المسار القديم /api/auth/setup أزيل نهائيًا
    r = auth_env.post("/api/auth/setup", json={"token": "tok-ext-0123456"})
    assert r.status_code == 404 or r.status_code == 405

    # logout → الجلسة تُغلق والوصول يُحرس مجددًا
    r = auth_env.post("/api/auth/logout")
    assert r.status_code == 200
    r = auth_env.get("/api/system")
    assert r.status_code == 401


def test_login_requires_reasonable_token(auth_env):
    # توكن قصير/فارغ → خطأ تحقق من pydantic (422)
    r = auth_env.post("/api/auth/login", json={"token": "short"})
    assert r.status_code == 422
    r = auth_env.post("/api/auth/login", json={"token": ""})
    assert r.status_code == 422


def test_bearer_token_is_external_path(auth_env):
    # عميل خارجي بلا اعتماد → 401
    anon = TestClient(auth_env.app)
    r = anon.get("/api/system")
    assert r.status_code == 401

    # بنفس التوكن (المسار الخارجي) → 200
    r = anon.get("/api/system", headers={"Authorization": "Bearer tok-ext-0123456"})
    assert r.status_code == 200

    # لوحة التحكم (كوكي بعد الدخول بالتوكن) تعمل
    r = auth_env.post("/api/auth/login", json={"token": "tok-ext-0123456"})
    assert r.status_code == 200
    r = auth_env.get("/api/system")
    assert r.status_code == 200

    # مسارات المصادقة والصحة عامة دائمًا
    assert anon.get("/api/auth/status").status_code == 200
    assert anon.get("/api/health").status_code == 200


def test_token_rotation_kills_cookies(auth_env):
    auth = _auth(auth_env)
    # دخول بالتوكن الحالي
    r = auth_env.post("/api/auth/login", json={"token": "tok-ext-0123456"})
    assert r.status_code == 200
    assert auth_env.get("/api/system").status_code == 200

    # تدوير التوكن (نفق جديد/اشتباه تسريب) — كل الكوكيز تموت فورًا
    auth.rotate_token("tok-rotated")
    assert auth_env.get("/api/system").status_code == 401

    # التوكن القديم مرفوض، والجديد يعمل (كوكي وBearer معًا)
    anon = TestClient(auth_env.app)
    assert anon.get("/api/system", headers={"Authorization": "Bearer tok-ext-0123456"}).status_code == 401
    assert anon.get("/api/system", headers={"Authorization": "Bearer tok-rotated"}).status_code == 200
    r = auth_env.post("/api/auth/login", json={"token": "tok-rotated"})
    assert r.status_code == 200
    assert auth_env.get("/api/system").status_code == 200


def test_session_fingerprint_binding(auth_env):
    """كوكي من عميل آخر (بصمة UA مختلفة) لا يُقبل."""
    r = auth_env.post("/api/auth/login", json={"token": "tok-ext-0123456"})
    assert r.status_code == 200
    set_cookie = r.headers.get("set-cookie", "")
    assert "vc_session=" in set_cookie
    cookie_value = set_cookie.split("vc_session=", 1)[1].split(";", 1)[0]

    # عميل ببصمة UA مختلفة يقدّم نفس الكوكي → مرفوض
    other = TestClient(auth_env.app, headers={"User-Agent": "completely-different-agent/9"})
    r = other.get("/api/system", cookies={"vc_session": cookie_value})
    assert r.status_code == 401


def test_query_token_fallback_for_get(auth_env):
    """?token= يعمل لبدائل المتصفح الأولية (EventSource/audio) — GET فقط."""
    r = auth_env.get("/api/system?token=tok-ext-0123456")
    assert r.status_code == 200
    r = auth_env.get("/api/system?token=wrong-token-x")
    assert r.status_code == 401


def test_login_page_served(auth_env):
    r = auth_env.get("/login")
    assert r.status_code == 200
    assert "رمز الوصول" in r.text or "الدخول بالرمز" in r.text


def test_enable_auth_for_tunnel_provisions_token(project_env, monkeypatch):
    """Enabling auth dynamically for a tunnel must provision a usable token."""
    monkeypatch.setenv("RVC_AUTH_ENABLED", "0")
    monkeypatch.setenv("RVC_AUTH_TOKEN", "")
    from rvc_platform.infrastructure.config.loader import reset_config

    reset_config()
    app = create_app()
    with TestClient(app) as c:
        tunnel = c.app.state.services["tunnel"]
        auth = c.app.state.services["auth"]
        assert auth.enabled is False
        tunnel.auth_enabler()
        assert auth.enabled is True
        assert len(auth._token) >= 8
        assert c.get("/api/system").status_code == 401
        r = c.post("/api/auth/login", json={"token": auth._token})
        assert r.status_code == 200
        assert c.get("/api/system").status_code == 200


def test_shell_status_loop_does_not_drop_connection_after_login(auth_env):
    """Regression: shell.js must pass translator to fmtRelative and keep SSE/connection synced."""
    shell_js = auth_env.get("/static/js/core/shell.js")
    dom_js = auth_env.get("/static/js/core/dom.js")
    assert shell_js.status_code == 200
    assert dom_js.status_code == 200
    assert "fmtRelative(system.timestamp, S)" in shell_js.text
    assert 'bus.on("system"' in shell_js.text
    assert "typeof S === \"function\" ? S : defaultS" in dom_js.text
