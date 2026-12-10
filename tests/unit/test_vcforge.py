"""Unit tests for the vcforge module (no network, isolated root)."""
from __future__ import annotations

import json
import pytest


@pytest.fixture()
def forge_env(project_env, monkeypatch, tmp_path):
    # unique runtime dir + no system-socket detection → hermetic tests on
    # any machine (a real desktop PipeWire must not leak into the asserts)
    monkeypatch.setenv("VC_FORGE_RUNTIME_DIR", str(tmp_path / "xdgh"))
    from rvc_platform.application import vcforge_service as _vs
    monkeypatch.setattr(_vs, "_system_socket_paths", lambda: [])
    monkeypatch.setattr(_vs.VCForgeService, "_server_running", lambda self: False)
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
    assert st["forge"]["running"] is False
    assert st["forge"]["server_running"] is False
    assert st["forge"]["port"] == 18888
    assert st["model"]["repo_id"] == "eng7mi/Iraqi-v3"
    assert st["model"]["token_configured"] is True
    assert st["model"]["imported"] is False
    assert st["model"]["is_default"] is False
    assert "log_tail" in st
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


# ------------------------------------------------------------------ pipewire (headless fix)
def test_headless_pipewire_config_shape(forge_env):
    """The shipped config must not reference ALSA (exit-234 fix) and must
    load libpipewire-module-access (clients hang without it)."""
    from rvc_platform.application.vcforge_service import pw_config_file
    conf = pw_config_file()
    assert conf.is_file()
    text = conf.read_text(encoding="utf-8")
    assert "api.alsa" not in text            # no ALSA monitor objects
    assert "minimal.use-udev" not in text    # no udev enumeration
    assert "libpipewire-module-access" in text
    assert "libpipewire-module-rt" in text
    assert "ifexists nofail" in text         # rt failure must not be fatal
    assert "Dummy-Driver" in text           # a driver node for clients
    assert "core.daemon = true" in text
    # stable idempotency — second call returns the same file untouched
    assert pw_config_file() == conf


def test_pipewire_package_sets_have_fallbacks(forge_env):
    """t64 ↔ legacy names so the download works on jammy and noble+."""
    from rvc_platform.application.vcforge_service import _pw_package_sets
    sets = dict(_pw_package_sets())
    assert sets["pipewire library"] == ["libpipewire-0.3-0t64", "libpipewire-0.3-0"]
    # every essential package family is present exactly once
    assert len(_pw_package_sets()) == 6


def test_setup_pipewire_is_best_effort(forge_env, monkeypatch):
    """A PipeWire failure must NOT kill the forge pipeline anymore
    (the Colab log's fatal exit-234 came from this step)."""
    from rvc_platform.application import vcforge_service as vs

    def _boom(progress=None):
        raise vs.VCForgeError("PipeWire daemon exited early (code 234): simulated")

    monkeypatch.setattr(vs, "install_pipewire", _boom)
    svc = forge_env  # VCForgeService instance
    svc._setup_pipewire()  # must not raise
    assert svc.progress == 0.55
    assert any("continuing WITHOUT it" in line for line in svc.log_tail)


def test_pipewire_status_reports_system_socket(forge_env, monkeypatch, tmp_path):
    """A reachable system daemon socket is reported as running (source=system)."""
    from rvc_platform.application import vcforge_service as vs

    fake = tmp_path / "pipewire-0"
    monkeypatch.setattr(vs, "_system_socket_paths", lambda: [fake])
    import socket as _socket
    with _socket.socket(_socket.AF_UNIX) as srv:
        srv.bind(str(fake))
        srv.listen(1)
        st = vs.pipewire_status()
    assert st["daemon_running"] is True
    assert st["socket_source"] == "system"
    assert st["socket"] == str(fake)


def test_download_fails_without_token(project_env, monkeypatch):
    from rvc_platform.infrastructure.config import loader as cfg_loader
    cfg_loader.reset_config()
    monkeypatch.delenv("RVC_HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    from rvc_platform.application.vcforge_service import VCForgeService
    svc = VCForgeService()
    assert svc.token_configured() is False
