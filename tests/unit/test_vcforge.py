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


def test_forge_env_isolates_outer_uv_and_venv(forge_env, monkeypatch):
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", "/kaggle/temp/venv")
    monkeypatch.setenv("UV_NO_SYNC", "1")
    monkeypatch.setenv("VIRTUAL_ENV", "/some/other/.venv")
    monkeypatch.setenv("PYTHONHOME", "/usr/local")
    env = forge_env.forge_env()
    assert "UV_PROJECT_ENVIRONMENT" not in env
    assert "UV_NO_SYNC" not in env
    assert "VIRTUAL_ENV" not in env
    assert "PYTHONHOME" not in env


def test_forge_root_env_override(forge_env, monkeypatch, tmp_path):
    custom = tmp_path / "kaggle_forge"
    monkeypatch.setenv("VC_FORGE_ROOT", str(custom))
    assert forge_env.root == custom


def test_vcforge_provision_flow_and_modes(forge_env, monkeypatch):
    from rvc_platform.application.vcforge_service import VCForgeError
    from rvc_platform.infrastructure.paths import get_paths

    calls: list[str] = []
    monkeypatch.setattr(forge_env, "_install_or_update", lambda: calls.append("clone"))
    monkeypatch.setattr(forge_env, "_sync_backend", lambda: calls.append("sync"))
    monkeypatch.setattr(forge_env, "_setup_pipewire", lambda: calls.append("pipewire"))
    monkeypatch.setattr(forge_env, "_download_model", lambda: calls.append("download"))
    monkeypatch.setattr(forge_env, "_start_server", lambda: calls.append("start"))
    monkeypatch.setattr(forge_env, "_import_model", lambda: calls.append("import"))
    monkeypatch.setattr(forge_env, "verify_api", lambda: calls.append("verify") or {"ok": True, "passed": 8, "checked": 8})

    res = forge_env.provision(start_server=True, require_model=True, verify=True)
    assert res["ok"] is True
    assert calls == ["clone", "sync", "pipewire", "download", "start", "import", "verify"]

    # Without token or local .pth: non-required model still installs and starts Forge server
    calls.clear()
    monkeypatch.delenv("RVC_HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    from rvc_platform.infrastructure.config import loader as cfg_loader
    cfg_loader.reset_config()
    pth = get_paths().models / "iraqi_voice.pth"
    pth.unlink(missing_ok=True)
    res2 = forge_env.provision(start_server=True, require_model=False, verify=False)
    assert res2["ok"] is True
    assert calls == ["clone", "sync", "pipewire", "start"]
    assert forge_env.progress == 0.92

    # Requiring model without token or local .pth fails cleanly
    with pytest.raises(VCForgeError):
        forge_env.provision(start_server=True, require_model=True, verify=False)


def test_vcforge_ensure_ready_detects_preprovisioned_server(forge_env, monkeypatch):
    monkeypatch.setattr(forge_env, "installed", lambda: True)
    monkeypatch.setattr(forge_env, "_server_running", lambda: True)
    monkeypatch.setattr(forge_env, "model_is_default", lambda: True)
    forge_env.ensure_ready()
    assert forge_env.state == "running"
    assert forge_env.progress == 1.0


def test_platform_vcforge_scripts_exist():
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    expected = [
        "scripts/vcforge/provision_vcforge.py",
        "scripts/vcforge/setup_vcforge.sh",
        "scripts/ubuntu/install_ubuntu.sh",
        "scripts/ubuntu/setup_vcforge_ubuntu.sh",
        "scripts/ubuntu/start_ubuntu.sh",
        "scripts/runpod/start_runpod.sh",
        "scripts/runpod/setup_vcforge_runpod.sh",
        "scripts/colab/install_colab.sh",
        "scripts/colab/start_colab.sh",
        "scripts/colab/setup_vcforge_colab.sh",
        "scripts/kaggle/install_kaggle.sh",
        "scripts/kaggle/start_kaggle.sh",
        "scripts/kaggle/setup_vcforge_kaggle.sh",
        "scripts/windows/install_windows.ps1",
        "scripts/windows/setup_vcforge_windows.ps1",
        "scripts/windows/setup_vcforge_windows.cmd",
        "scripts/windows/start_windows.ps1",
        "scripts/windows/start_windows.cmd",
    ]
    for rel in expected:
        assert (root / rel).is_file(), f"missing platform script: {rel}"

    # Ensure every main launcher / installer invokes its platform VCForge setup helper
    assert "setup_vcforge_ubuntu.sh" in (root / "scripts/ubuntu/install_ubuntu.sh").read_text(encoding="utf-8")
    assert "setup_vcforge_ubuntu.sh" in (root / "scripts/ubuntu/start_ubuntu.sh").read_text(encoding="utf-8")
    assert "setup_vcforge_runpod.sh" in (root / "scripts/runpod/start_runpod.sh").read_text(encoding="utf-8")
    assert "setup_vcforge_colab.sh" in (root / "scripts/colab/install_colab.sh").read_text(encoding="utf-8")
    assert "setup_vcforge_colab.sh" in (root / "scripts/colab/start_colab.sh").read_text(encoding="utf-8")
    assert "setup_vcforge_kaggle.sh" in (root / "scripts/kaggle/install_kaggle.sh").read_text(encoding="utf-8")
    assert "setup_vcforge_kaggle.sh" in (root / "scripts/kaggle/start_kaggle.sh").read_text(encoding="utf-8")
    assert "setup_vcforge_windows.ps1" in (root / "scripts/windows/install_windows.ps1").read_text(encoding="utf-8")
    assert "setup_vcforge_windows.ps1" in (root / "scripts/windows/start_windows.ps1").read_text(encoding="utf-8")


def test_resolve_forge_extra_prefers_nvidia_on_linux_gpu(forge_env, monkeypatch):
    import sys
    monkeypatch.delenv("VC_FORGE_EXTRA", raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(forge_env, "_nvidia_gpu_available", lambda: True)
    assert forge_env.resolve_forge_extra() == "nvidia"

    monkeypatch.setattr(forge_env, "_nvidia_gpu_available", lambda: False)
    assert forge_env.resolve_forge_extra() == "standard"

    monkeypatch.setenv("VC_FORGE_EXTRA", "standard")
    monkeypatch.setattr(forge_env, "_nvidia_gpu_available", lambda: True)
    assert forge_env.resolve_forge_extra() == "standard"


def test_backend_python_resolution(forge_env):
    import os
    py_rel = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    p = forge_env.root / "backend" / ".venv" / py_rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("#!/bin/sh\n")
    assert forge_env._backend_python() == p


def test_pw_env_preserves_system_ld_library_path(forge_env, monkeypatch):
    import os
    from rvc_platform.application.vcforge_service import pw_env

    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/lib64-nvidia:/custom/cuda/lib64")
    env = pw_env()
    parts = env["LD_LIBRARY_PATH"].split(os.pathsep)
    assert "/usr/lib64-nvidia" in parts
    assert "/custom/cuda/lib64" in parts
    assert "pipewire-root" in parts[0]


def test_ensure_cuda_memory_fix_is_idempotent(forge_env):
    cuda_py = forge_env.root / "backend" / "vcclient" / "device" / "providers" / "cuda.py"
    cuda_py.parent.mkdir(parents=True, exist_ok=True)
    cuda_py.write_text(
        '    if "CUDAExecutionProvider" in ort.get_available_providers():\n'
        '        return (["CUDAExecutionProvider"], [{"device_id": device.device_index}])\n',
        encoding="utf-8",
    )
    forge_env._ensure_cuda_memory_fix()
    patched = cuda_py.read_text(encoding="utf-8")
    assert '"arena_extend_strategy": "kSameAsRequested"' in patched
    assert '"cudnn_conv_algo_search": "DEFAULT"' in patched
    assert '"cudnn_conv_use_max_workspace": "0"' in patched
    # second call is a no-op
    forge_env._ensure_cuda_memory_fix()
    assert cuda_py.read_text(encoding="utf-8") == patched
