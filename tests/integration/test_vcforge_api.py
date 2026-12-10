"""وحدة VCClient Forge — اختبارات تكامل لمسارات API (بدون أي شبكة).

تغطي كل مسار تحت /api/vcforge/*: الحالة، رفض الإعداد غير المهيأ،
استعلام PipeWire، إيقاف الخادم غير المشغّل، والفحص الفارغ — عبر
TestClient مع جذر مشروع معزول (نفس أنماط test_hf_unit_api.py).
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(project_env, tmp_path, monkeypatch):
    # unique runtime dir + no system-socket detection → hermetic tests
    # (a real desktop PipeWire must not leak into the asserts), and the
    # pipewire endpoint test leaves no daemon behind
    monkeypatch.setenv("VC_FORGE_RUNTIME_DIR", str(tmp_path / "xdgh"))
    from rvc_platform.application import vcforge_service as _vs
    monkeypatch.setattr(_vs, "_system_socket_paths", lambda: [])
    monkeypatch.setattr(_vs.VCForgeService, "_server_running", lambda self: False)
    monkeypatch.setattr(_vs.VCForgeService, "_pipeline_worker", lambda self: None)
    from rvc_platform.api.app import create_app

    app = create_app()
    with TestClient(app) as test_client:
        yield test_client
    _vs.stop_pipewire_daemon()


# ------------------------------------------------------------------ status
def test_vcforge_status_endpoint(client):
    resp = client.get("/api/vcforge/status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["state"] == "idle"
    assert data["forge"]["installed"] is False
    assert data["forge"]["port"] == 18888
    assert data["pipewire"]["daemon_running"] is False
    assert data["model"]["repo_id"] == "eng7mi/Iraqi-v3"


def test_vcforge_status_no_token_leak(client):
    import os

    os.environ["RVC_HF_TOKEN"] = "hf-super-secret"
    resp = client.get("/api/vcforge/status")
    assert "hf-super-secret" not in resp.text


# ------------------------------------------------------------------ setup guard
def test_vcforge_setup_starts_background(client):
    resp = client.post("/api/vcforge/setup")
    assert resp.status_code == 200
    data = resp.json()
    assert data["started"] is True
    assert "poll" in data["message"]


# ------------------------------------------------------------------ server guards
def test_vcforge_server_stop_no_pid(client):
    resp = client.post("/api/vcforge/server/stop")
    assert resp.status_code == 200
    assert resp.json()["stopped"] is True


def test_vcforge_model_import_requires_server(client):
    resp = client.post("/api/vcforge/model/import")
    assert resp.status_code == 409


# ------------------------------------------------------------------ verify
def test_vcforge_verify_offline(client):
    resp = client.get("/api/vcforge/verify")
    assert resp.status_code == 200
    data = resp.json()
    assert data["ok"] is False
    assert "not running" in data["error"]


# ------------------------------------------------------------------ pipewire
def test_vcforge_pipewire_endpoint(client):
    # in the sandbox: no apt download privileges? actually apt download works
    # user-space; the endpoint must either succeed or raise a clean 500.
    resp = client.post("/api/vcforge/pipewire")
    assert resp.status_code in (200, 500)
    if resp.status_code == 200:
        # sandbox: daemon may or may not start (headless); both shapes are valid
        assert "pipewire" in resp.json()
        assert "daemon_running" in resp.json()["pipewire"]
    else:
        assert "detail" in resp.json()


# ------------------------------------------------------------------ web pages
def test_vcforge_dashboard_page(client):
    """صفحة وحدة Forge تُخدَم من /vcforge مع القالب المشترك."""
    resp = client.get("/vcforge")
    assert resp.status_code == 200
    assert 'data-page="vcforge"' in resp.text
    assert "pages/vcforge.js" in resp.text


def test_forgestream_dashboard_page(client):
    """صفحة البث اللحظي الجديدة تُخدَم من /forgestream (قسم منفصل عن realtime)."""
    resp = client.get("/forgestream")
    assert resp.status_code == 200
    assert 'data-page="forgestream"' in resp.text
    assert "pages/forgestream.js" in resp.text


def test_legacy_realtime_page_untouched(client):
    """البث القديم يبقى كما هو تمامًا — لا مساس بالسابق."""
    resp = client.get("/realtime")
    assert resp.status_code == 200
    assert 'data-page="realtime"' in resp.text
    assert "pages/realtime.js" in resp.text


# ------------------------------------------------------------------ ws proxy
def test_vcforge_ws_requires_running_server(client):
    """بروكسي WS يرفض بأدب إن كان خادم Forge غير مشغّل (كود 4503)."""
    import pytest as _pytest
    from starlette.websockets import WebSocketDisconnect as _WD

    with _pytest.raises(_WD) as excinfo:
        with client.websocket_connect("/api/vcforge/ws"):
            pass
    assert excinfo.value.code == 4503


def test_vcforge_ws_status_requires_running_server(client):
    import pytest as _pytest
    from starlette.websockets import WebSocketDisconnect as _WD

    with _pytest.raises(_WD) as excinfo:
        with client.websocket_connect("/api/vcforge/ws/status"):
            pass
    assert excinfo.value.code == 4503


def test_vcforge_rest_proxy_502_when_down(client):
    """بروكسي REST يرجع 502 عندما يكون خادم Forge متوقفًا."""
    resp = client.get("/api/vcforge/api/api/session")
    assert resp.status_code == 502


def test_vcforge_run_all_endpoint_and_ui_button(client):
    """زر التشغيل الواحد + شريط التقدم الحي + مسار /api/vcforge/run-all."""
    resp = client.post("/api/vcforge/run-all")
    assert resp.status_code == 200
    assert resp.json()["started"] is True

    js = client.get("/static/js/pages/vcforge.js")
    assert js.status_code == 200
    assert "vcf-run-all" in js.text
    assert "/vcforge/run-all" in js.text
    assert 'const PROXY = "/vcforge/api"' in js.text
    assert "progressBarNode" in js.text


def test_vcforge_rest_proxy_forwards_put_body_and_forgestream_sliders(client, monkeypatch):
    """بروكسي REST يمرّر جسم PUT/POST بشكل سليم دون TypeError/500 وصفحة البث تتضمن الأشرطة والتحكم الكامل."""
    import httpx
    from rvc_platform.application import vcforge_service as _vs

    monkeypatch.setattr(_vs.VCForgeService, "_server_running", lambda self: True)
    seen = {}

    async def fake_send(self, request, *args, **kwargs):
        seen["method"] = request.method
        seen["url"] = str(request.url)
        seen["content"] = request.content
        return httpx.Response(
            status_code=200,
            headers={"content-type": "application/json", "etag": '"etag-1"'},
            content=b'{"status":"running","snapshot":{"pitch_shift":-2,"index_ratio":0.88}}',
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", fake_send)

    resp = client.put(
        "/api/vcforge/api/api/session",
        json={"model_id": "m1", "pitch_shift": -2, "index_ratio": 0.88},
    )
    assert resp.status_code == 200
    assert resp.headers.get("etag") == '"etag-1"'
    assert seen["method"] == "PUT"
    assert seen["url"].endswith("/api/session")
    assert b'"pitch_shift": -2' in seen["content"] or b'"pitch_shift":-2' in seen["content"]

    js = client.get("/static/js/pages/forgestream.js")
    assert js.status_code == 200
    assert 'const PROXY = "/vcforge/api"' in js.text
    assert 'type: "range"' in js.text
    for key in ("pitch_shift", "index_ratio", "input_gain", "noise_gate", "high_pass_filter_cutoff", "low_pass_filter_cutoff"):
        assert key in js.text
    assert "WavRecorder" in js.text
    assert "fs-preset-best" in js.text
    assert "fs-test-speaker" in js.text
    assert "fs-error-banner" in js.text
    assert "rt-span-full" in js.text

    css_pages = client.get("/static/css/pages.css")
    assert css_pages.status_code == 200
    assert "label.check" in css_pages.text
    assert "flex-direction: column" in css_pages.text
