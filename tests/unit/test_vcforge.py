"""Unit tests for the vcforge module (no network, isolated root)."""
from __future__ import annotations

import json
import pytest


@pytest.fixture()
def forge_env(project_env, monkeypatch):
    monkeypatch.setenv("RVC_HF_TOKEN", "hf-test-token")
    monkeypatch.setenv("RVC_HF_REPO", "eng7mi/Iraqi-v3")
    monkeypatch.setenv("RVC_HF_LOCAL_NAME", "iraqi_voice")
    from rvc_platform.application.vcforge_service import VCForgeService
    return VCForgeService()


# ------------------------------------------------------------------ status
def test_vcforge_status_shape(forge_env):
    st = forge_env.status()
    assert st["state"] == "idle"
    assert st["forge"]["installed"] is False
    assert st["forge"]["port"] == 18888
    assert st["model"]["repo_id"] == "eng7mi/Iraqi-v3"
    assert st["model"]["token_configured"] is True
    assert st["model"]["imported"] is False
    assert "socket" in st["pipewire"]


def test_vcforge_token_never_leaked(forge_env):
    st = json.dumps(forge_env.status())
    assert "hf-test-token" not in st


def test_vcforge_installed_flag(forge_env, tmp_path):
    root = forge_env.root
    (root / "backend").mkdir(parents=True, exist_ok=True)
    (root / "backend" / "main.py").write_text("print('x')")
    assert forge_env.installed() is True


def test_catalog_find_model(forge_env):
    root = forge_env.model_dir
    mdir = root / "iraqi_voice - abc123"
    mdir.mkdir(parents=True)
    (mdir / "params.json").write_text(json.dumps({"name": "iraqi_voice"}))
    (root / "catalog.json").write_text(json.dumps({"order": ["abc123"]}))
    assert forge_env.model_imported() is True


def test_pipewire_status_shape(forge_env):
    st = forge_env.status()["pipewire"]
    assert st["daemon_running"] is False
    assert st["installed"] is False
    assert st["version"] is None


def test_forge_env_includes_token(forge_env):
    env = forge_env.forge_env()
    assert env["HF_TOKEN"] == "hf-test-token"
    assert env["RVC_HF_TOKEN"] == "hf-test-token"


def test_forge_base_url_default(forge_env):
    from rvc_platform.application.vcforge_service import forge_base_url
    assert forge_base_url() == "http://127.0.0.1:18888"


def test_verify_api_offline(forge_env):
    out = forge_env.verify_api()
    assert out["ok"] is False
    assert "error" in out


def test_download_fails_without_token(project_env, monkeypatch):
    from rvc_platform.infrastructure.config import loader as cfg_loader
    cfg_loader.reset_config()
    monkeypatch.delenv("RVC_HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    from rvc_platform.application.vcforge_service import VCForgeService
    svc = VCForgeService()
    assert svc.token_configured() is False
