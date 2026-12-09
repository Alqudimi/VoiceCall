"""Panel auth: username+password session (cookie) vs external bearer token.

Covers the two-credential design:
* setup → first account → cookie issued → /api/* authorized with NO token
* login/logout round-trip
* bearer token → the external-only access path
* session survives token rotation (independent signing keys)
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from rvc_platform.api.app import create_app


@pytest.fixture()
def auth_env(project_env, monkeypatch):
    """Fresh app with token auth enabled + a known external token."""
    monkeypatch.setenv("RVC_AUTH_ENABLED", "1")
    monkeypatch.setenv("RVC_AUTH_TOKEN", "tok-ext")
    from rvc_platform.infrastructure.config.loader import reset_config

    reset_config()
    app = create_app()
    with TestClient(app) as c:
        yield c


def _auth(c):
    return c.app.state.services["auth"]


def test_setup_login_logout_flow(auth_env):
    # لا حسابات → status يطلب الإعداد الأول
    r = auth_env.get("/api/auth/status")
    assert r.status_code == 200
    body = r.json()
    assert body["needs_setup"] is True
    assert body["logged_in"] is False
    assert body["accounts"] == 0

    # إنشاء أول حساب → كوكي جلسة
    r = auth_env.post("/api/auth/setup", json={"username": "tester", "password": "pass12345"})
    assert r.status_code == 200
    assert r.json()["ok"] is True
    assert "vc_session" in r.cookies

    # الوصول إلى API عبر الكوكي فقط — بدون أي توكن
    r = auth_env.get("/api/system")
    assert r.status_code == 200

    # setup مرة ثانية → 409
    r = auth_env.post("/api/auth/setup", json={"username": "other", "password": "pass12345"})
    assert r.status_code == 409

    # بيانات دخول خاطئة → 401
    r = auth_env.post("/api/auth/login", json={"username": "tester", "password": "wrongwrong"})
    assert r.status_code == 401
    assert r.json()["ok"] is False

    # دخول صحيح
    r = auth_env.post("/api/auth/login", json={"username": "tester", "password": "pass12345"})
    assert r.status_code == 200
    assert r.json()["ok"] is True

    # logout → الجلسة تُغلق والوصول يُحرس مجددًا
    r = auth_env.post("/api/auth/logout")
    assert r.status_code == 200
    r = auth_env.get("/api/system")
    assert r.status_code == 401


def test_bearer_token_is_external_path(auth_env):
    auth = _auth(auth_env)
    assert auth.enabled is True

    # أنشئ حساب اللوحة أولًا (fixture معزولة لكل اختبار)
    auth_env.post("/api/auth/setup", json={"username": "panel", "password": "pass12345"})

    # عميل خارجي بلا اعتماد → 401
    anon = TestClient(auth_env.app)
    r = anon.get("/api/system")
    assert r.status_code == 401

    # بالتوكن (المسار الخارجي فقط) → 200
    r = anon.get("/api/system", headers={"Authorization": "Bearer tok-ext"})
    assert r.status_code == 200

    # لوحة التحكم (كوكي) تعمل بدون توكن إطلاقًا
    r = auth_env.get("/api/system")
    assert r.status_code == 200

    # مسارات المصادقة والصحة عامة دائمًا
    assert anon.get("/api/auth/status").status_code == 200
    assert anon.get("/api/health").status_code == 200


def test_session_survives_token_rotation(auth_env):
    auth = _auth(auth_env)
    # الجلسة قائمة (setup في الاختبار الأول شاركت المستخدم؟ لا — fixture جديدة لكل اختبار)
    if auth.users.empty():
        r = auth_env.post("/api/auth/setup", json={"username": "rot", "password": "pass12345"})
        assert r.status_code == 200
    assert auth_env.get("/api/system").status_code == 200

    # تدوير التوكن (نفق فُتح مثلًا) — الجلسة ما زالت صالحة
    auth._token = "tok-rotated"
    assert auth_env.get("/api/system").status_code == 200

    anon = TestClient(auth_env.app)
    assert anon.get("/api/system", headers={"Authorization": "Bearer tok-ext"}).status_code == 401
    assert anon.get("/api/system", headers={"Authorization": "Bearer tok-rotated"}).status_code == 200


def test_session_fingerprint_binding(auth_env):
    """كوكي من عميل آخر (بصمة UA مختلفة) لا يُقبل."""
    r = auth_env.post("/api/auth/setup", json={"username": "fptest", "password": "pass12345"})
    assert r.status_code == 200
    set_cookie = r.headers.get("set-cookie", "")
    assert "vc_session=" in set_cookie
    cookie_value = set_cookie.split("vc_session=", 1)[1].split(";", 1)[0]

    # عميل ببصمة UA مختلفة يقدّم نفس الكوكي → مرفوض
    other = TestClient(auth_env.app, headers={"User-Agent": "completely-different-agent/9"})
    r = other.get("/api/system", cookies={"vc_session": cookie_value})
    assert r.status_code == 401


def test_login_page_served(auth_env):
    r = auth_env.get("/login")
    assert r.status_code == 200
    assert "تسجيل الدخول" in r.text or "إنشاء الحساب الأول" in r.text
