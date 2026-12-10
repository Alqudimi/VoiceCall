"""Integration tests for /api/model-hub/* routes, /modelhub page & /api/realtime/info model selection."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(project_env, tmp_path, monkeypatch):
    monkeypatch.setenv("VC_FORGE_RUNTIME_DIR", str(tmp_path / "xdgh"))
    from rvc_platform.application import vcforge_service as _vs

    monkeypatch.setattr(_vs, "_system_socket_paths", lambda: [])
    monkeypatch.setattr(_vs.VCForgeService, "_server_running", lambda self: False)
    from rvc_platform.api.app import create_app

    app = create_app()
    with TestClient(app) as tc:
        yield tc


def test_modelhub_page_and_status(client):
    html = client.get("/modelhub")
    assert html.status_code == 200
    assert 'data-page="modelhub"' in html.text

    st = client.get("/api/model-hub/status")
    assert st.status_code == 200
    data = st.json()
    assert "shortcuts" in data
    assert "jobs" in data
    assert "forge_running" in data


def test_modelhub_validation_and_missing_job(client):
    bad = client.post("/api/model-hub/install", json={"model_url": "ftp://bad.example/model.pth"})
    assert bad.status_code == 422

    missing_int = client.post("/api/model-hub/integrate", json={"model_name": "does_not_exist"})
    assert missing_int.status_code == 404

    missing_job = client.get("/api/model-hub/jobs/nope")
    assert missing_job.status_code == 404


def test_modelhub_status_never_leaks_tokens(client, monkeypatch):
    monkeypatch.setenv("RVC_HF_TOKEN", "hf_super_secret_xyz")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_super_secret_abc")
    resp = client.get("/api/model-hub/status")
    assert resp.status_code == 200
    assert "hf_super_secret_xyz" not in resp.text
    assert "ghp_super_secret_abc" not in resp.text
    assert resp.json()["hf_token_configured"] is True
    assert resp.json()["github_token_configured"] is True


def test_realtime_info_prefers_active_loaded_model(client, monkeypatch):
    from rvc_platform.core.entities import ModelInfo
    from pathlib import Path

    svc = client.app.state.services
    fake_loaded = ModelInfo(
        name="custom_guest_voice",
        path=Path("/tmp/custom_guest_voice.pth"),
        sample_rate=40000,
        f0=True,
        version="v2",
    )
    monkeypatch.setattr(svc["models"], "loaded", lambda: fake_loaded)
    info = client.get("/api/realtime/info").json()
    assert info["default_model"] == "custom_guest_voice"
