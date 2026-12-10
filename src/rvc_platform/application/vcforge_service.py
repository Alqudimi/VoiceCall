"""VCClient Forge integration service — وحدة تكامل VCClient Forge.

هذه الوحدة هي «الطرف الثالث» لتحويل الصوت اللحظي داخل المنصة: تثبّت
خادم VCClient Forge (w-okada fork، معمارية pure-ONNX) تحت
``third_party/vcclient-forge``، تُجهّز له بيئة PipeWire صوتية محلية
(بدون صلاحيات root عند غياب مثبت النظام — وخطوة اختيارية: الخادم
يعمل بلا أجهزة صوت محلية لأن الصوت يصل عبر WebSocket من المتصفح)،
ثم تنزّل نموذج الصوت الافتراضي من HuggingFace عبر نفس متغيرات البيئة
التي يستخدمها المشروع (``RVC_HF_REPO`` / ``RVC_HF_TOKEN`` /
``RVC_HF_MODEL_FILE`` / ``RVC_HF_INDEX_FILE`` / ``RVC_HF_LOCAL_NAME``…)
وتستورده إلى كتالوج نماذج Forge عبر ``POST /api/models`` (بتحويل
.pth→ONNX تلقائيًا)، ثم تضبطه كنموذج افتراضي في إعدادات Forge
ويُطلق الخادم على منفذه (18888).

كل الأسرار (توكن HF) تُحقن عبر متغيرات البيئة فقط — لا تُخزَّن أبدًا في
أي ملف ولا تُعاد في أي استجابة API (قيمة منطقية ``token_configured`` فقط).

حالة الخدمة (state machine): idle → cloning → syncing → pipewire →
model → importing → starting → running (أو error عند أي خطوة). كل الخطوات
الطويلة تعمل في خيط خلفي مع تقدم دقيق بالبايت يظهر عبر status API.
"""
from __future__ import annotations

import json
import logging
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

import httpx

from rvc_platform.infrastructure.config.loader import get_config
from rvc_platform.infrastructure.config.schema import HuggingFaceConfig
from rvc_platform.infrastructure.paths import get_paths

logger = logging.getLogger(__name__)

FORGE_REPO_URL = "https://github.com/Maki-Daisuke/vcclient-forge.git"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 18888
_UV_SYNC_TIMEOUT_S = 900  # big torch/onnxruntime wheels on slow links
_SERVER_START_TIMEOUT_S = 120


class VCForgeError(Exception):
    """خطأ متحكم به من وحدة VCClient Forge (يُعاد كـ 4xx للواجهة)."""


# ---------------------------------------------------------------- env helpers
def forge_host() -> str:
    return os.environ.get("VC_FORGE_HOST", DEFAULT_HOST)


def forge_port() -> int:
    try:
        return int(os.environ.get("VC_FORGE_PORT", str(DEFAULT_PORT)))
    except ValueError:
        return DEFAULT_PORT


def forge_base_url() -> str:
    return f"http://{forge_host()}:{forge_port()}"


def runtime_dir() -> Path:
    """XDG runtime dir used by the user-space PipeWire daemon."""
    override = os.environ.get("VC_FORGE_RUNTIME_DIR")
    if override:
        return Path(override)
    return Path(f"/tmp/xdgh-{os.getuid()}") if hasattr(os, "getuid") else Path("/tmp/xdgh-0")


# ====================================================================== #
# PipeWire user-space helpers (no root required)
# ====================================================================== #

# Verified headless daemon config — fixes the Colab crash
# "PipeWire daemon exited early (code 234)":
#
#   * Stock minimal.conf (pipewire 1.0.x, Ubuntu noble) creates a monitor
#     bound to ALSA "hw:0"; in a container with no sound card that open()
#     fails and pw_context creation ABORTS with -EINVAL → exit code 234.
#   * This config references no ALSA/udev object at all — only the
#     protocol socket, core factories and a dummy driver node.
#   * libpipewire-module-access is REQUIRED: without it new client
#     connections stay in a pending access state and their registry
#     sync never completes (clients hang).
#   * module-rt is ifexists+nofail — realtime privileges are unavailable
#     on servers/containers and must not be fatal.
#
# Verified against pipewire 0.3.48 (jammy), 1.0.5 (noble) and 1.4.2
# (trixie): socket created, pw-cli/pw-dump enumerate the core and the
# Dummy-Driver node.
_HEADLESS_PIPEWIRE_CONF = """\
# VoiceCall — headless PipeWire daemon (no ALSA/udev dependencies).
# Provides the pipewire-0 socket + a dummy driver so native clients can
# connect; safe on servers/containers with no sound card.
context.properties = {
    core.daemon = true
    core.name   = pipewire-0
    settings.check-quantum = true
    settings.check-rate    = true
}

context.spa-libs = {
    audio.convert.* = audioconvert/libspa-audioconvert
    support.*       = support/libspa-support
}

context.modules = [
    {   name = libpipewire-module-rt
        args = { nice.level = -11  rt.prio = 88 }
        flags = [ ifexists nofail ]
    }
    # The native communication protocol (the pipewire-0 socket).
    {   name = libpipewire-module-protocol-native }
    # Metadata objects.
    {   name = libpipewire-module-metadata }
    # Nodes that run in the server context.
    {   name = libpipewire-module-spa-node-factory }
    # Nodes provided by clients.
    {   name = libpipewire-module-client-node }
    # Access checks: REQUIRED — without it new client connections stay
    # in a pending access state and never receive their registry sync.
    {   name = libpipewire-module-access }
    # Adapter + link factories (optional helpers).
    {   name = libpipewire-module-adapter flags = [ ifexists nofail ] }
    {   name = libpipewire-module-link-factory flags = [ ifexists nofail ] }
]

context.objects = [
    # A dummy driver node so linked clients have a clock to sync against
    # even with zero audio hardware.
    {   factory = spa-node-factory
        args = {
            factory.name    = support.node.driver
            node.name       = Dummy-Driver
            node.group      = pipewire.dummy
            priority.driver = 20000
        }
    }
]
"""


def pw_root() -> Path:
    """User-space PipeWire installation root (extracted .deb packages)."""
    return get_paths().root / "third_party" / "pipewire-root"


def pw_config_file() -> Path:
    """Write (once) the verified headless config beside the extracted root."""
    conf = pw_root() / "vcforge-pipewire.conf"
    if not conf.is_file():
        conf.parent.mkdir(parents=True, exist_ok=True)
        conf.write_text(_HEADLESS_PIPEWIRE_CONF, encoding="utf-8")
    return conf


def _system_socket_paths() -> list[Path]:
    """Sockets of an already-running system PipeWire (real desktops)."""
    candidates: list[Path] = []
    xdg = os.environ.get("XDG_RUNTIME_DIR", "")
    if xdg:
        candidates.append(Path(xdg) / "pipewire-0")
    if hasattr(os, "getuid"):
        candidates.append(Path(f"/run/user/{os.getuid()}/pipewire-0"))
    ours = runtime_dir() / "pipewire-0"
    return [c for c in candidates if c != ours]


def pw_env() -> dict[str, str]:
    """Environment that exposes the user-space PipeWire to child processes."""
    root = pw_root()
    pw_lib = str(root / "usr/lib/x86_64-linux-gnu")
    extra_dirs = [
        pw_lib,
        *[p for p in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep) if p],
        *[
            d for d in (
                "/usr/lib64-nvidia",
                "/usr/local/nvidia/lib64",
                "/usr/local/nvidia/lib",
                "/usr/local/cuda/lib64",
            )
            if os.path.isdir(d)
        ],
    ]
    ld_library_path = os.pathsep.join(dict.fromkeys(extra_dirs))
    return {
        "LD_LIBRARY_PATH": ld_library_path,
        "SPA_PLUGIN_DIR": str(root / "usr/lib/x86_64-linux-gnu/spa-0.2"),
        "PIPEWIRE_MODULE_DIR": str(root / "usr/lib/x86_64-linux-gnu/pipewire-0.3"),
        "PIPEWIRE_CONFIG_DIR": str(root / "usr/share/pipewire"),
        "XDG_RUNTIME_DIR": str(runtime_dir()),
    }


def _pw_package_sets() -> list[tuple[str, list[str]]]:
    """(purpose, acceptable names across distro generations).

    ``libpipewire-0.3-0t64`` exists on noble/trixie+; Ubuntu 22.04 and
    Debian 12 ship the same library as ``libpipewire-0.3-0``. The rest of
    the names are stable everywhere.
    """
    return [
        ("pipewire daemon", ["pipewire"]),
        ("pipewire tools", ["pipewire-bin"]),
        ("pipewire library", ["libpipewire-0.3-0t64", "libpipewire-0.3-0"]),
        ("pipewire modules", ["libpipewire-0.3-modules"]),
        ("spa modules", ["libspa-0.2-modules"]),
        ("pipewire common", ["libpipewire-0.3-common"]),
    ]


def _p_non_linux() -> bool:
    return os.name == "nt" or sys.platform == "darwin"


def pipewire_status() -> dict[str, Any]:
    """Probe the local user-space PipeWire daemon without leaking secrets."""
    if _p_non_linux():
        return {
            "installed": False,
            "version": None,
            "runtime_dir": str(runtime_dir()),
            "socket": None,
            "daemon_running": False,
            "socket_source": "unsupported-os",
        }
    root = pw_root()
    installed = (root / "usr/bin/pipewire").is_file()
    socket = runtime_dir() / "pipewire-0"
    daemon_running = socket.is_socket()
    socket_source = "user-space"
    if not daemon_running:
        for sys_socket in _system_socket_paths():
            if sys_socket.is_socket():
                socket, daemon_running, socket_source = sys_socket, True, "system"
                break
    return {
        "installed": installed,
        "version": _pw_version(root) if installed else None,
        "runtime_dir": str(runtime_dir()),
        "socket": str(socket),
        "daemon_running": daemon_running,
        "socket_source": socket_source,
    }


def _pw_version(root: Path) -> str | None:
    try:
        out = subprocess.run(
            [str(root / "usr/bin/pipewire"), "--version"],
            capture_output=True, text=True, timeout=15,
            env={**os.environ, "LD_LIBRARY_PATH": str(root / "usr/lib/x86_64-linux-gnu")},
        )
        first = (out.stdout or out.stderr or "").strip().splitlines()
        if not first:
            return None
        # "pipewire" (binary name line) / "Compiled with libpipewire 1.4.2"
        for line in first[:3]:
            if "libpipewire" in line:
                parts = line.split()
                return parts[-1] if parts else None
        return None
    except Exception:
        return None


def _run(cmd: list[str], env: dict[str, str] | None = None, cwd: str | None = None,
          timeout: float = 600.0) -> str:
    """Run a subprocess, raising VCForgeError with an stderr tail on failure."""
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                               env=env or os.environ.copy(), cwd=cwd, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise VCForgeError(f"`{' '.join(cmd[:3])}…` timed out after {timeout:.0f}s") from exc
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-6:]
        raise VCForgeError(
            f"`{' '.join(cmd[:3])}…` failed ({proc.returncode}): {' | '.join(tail)}")
    return proc.stdout


def _file_tail(path: Path, lines: int = 6) -> list[str]:
    """Last non-empty lines of a log file (for error messages)."""
    try:
        content = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return [ln.strip() for ln in content[-lines:] if ln.strip()]
    except OSError:
        return []


def _download_pipewire_packages(scratch: Path) -> None:
    """apt-get download with per-package name fallbacks (t64 ↔ legacy)."""
    missing: list[str] = []
    for purpose, names in _pw_package_sets():
        ok = False
        for name in names:
            try:
                proc = subprocess.run(
                    ["apt-get", "download", name], cwd=str(scratch),
                    capture_output=True, text=True, timeout=300)
            except (subprocess.TimeoutExpired, OSError):
                continue
            if proc.returncode == 0 and any(scratch.glob(f"{name}_*.deb")):
                ok = True
                break
        if not ok:
            missing.append(f"{purpose} ({'/'.join(names)})")
    if missing:
        raise VCForgeError(
            "apt-get download failed for: " + ", ".join(missing) +
            " — run `apt-get update` first, or install system pipewire")


def install_pipewire(progress: Callable[[float, str], None] | None = None) -> dict[str, Any]:
    """Install a user-space PipeWire (no root) and start a headless daemon.

    An already-reachable system daemon (desktop) is used as-is. Extraction
    is idempotent — an existing third_party/pipewire-root is reused instead
    of re-downloading. Returns the status dict (same shape as
    ``pipewire_status()``).
    """
    def _p(frac: float, msg: str) -> None:
        if progress is not None:
            progress(frac, msg)

    if _p_non_linux():
        _p(1.0, "PipeWire skipped on non-Linux OS (audio served via WebSocket/OS stack)")
        return pipewire_status()

    # 0) a reachable system daemon wins — no user-space copy needed
    for sys_socket in _system_socket_paths():
        if sys_socket.is_socket():
            _p(1.0, f"system PipeWire socket already reachable ({sys_socket})")
            return pipewire_status()

    root = pw_root()
    if not (root / "usr/bin/pipewire").is_file():
        root.mkdir(parents=True, exist_ok=True)
        scratch = root.parent / "pipewire-debs"
        scratch.mkdir(parents=True, exist_ok=True)
        _p(0.05, "downloading pipewire packages (user-space, no root)")
        _download_pipewire_packages(scratch)
        _p(0.5, "extracting packages")
        for deb in scratch.glob("*.deb"):
            _run(["dpkg-deb", "-x", str(deb), str(root)], timeout=120)
        shutil.rmtree(scratch, ignore_errors=True)
    else:
        _p(0.45, "reusing extracted pipewire packages")
    _p(0.7, "starting headless PipeWire daemon")
    status = start_pipewire_daemon()
    _p(1.0, "PipeWire ready")
    return status


def start_pipewire_daemon() -> dict[str, Any]:
    """Start the user-space PipeWire daemon with the verified headless config.

    The daemon's stdout/stderr are captured to logs/pipewire.log and its
    tail is included in any error (the daemon used to swallow its stderr
    and only report an opaque exit code). Its pid is recorded in
    temp/pipewire.pid so ``stop_pipewire_daemon()`` can clean it up.
    """
    root = pw_root()
    binary = root / "usr/bin/pipewire"
    if not binary.is_file():
        raise VCForgeError("PipeWire is not installed under third_party/pipewire-root")
    runtime = runtime_dir()
    runtime.mkdir(parents=True, exist_ok=True, mode=0o700)
    socket = runtime / "pipewire-0"
    if socket.is_socket():
        return pipewire_status()  # already up (survived previous start)
    conf = pw_config_file()
    log_file = get_paths().logs / "pipewire.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with open(log_file, "ab") as log:
        log.write(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} "
                  f"starting pipewire (headless) ====\n".encode())
        proc = subprocess.Popen(
            [str(binary), f"--config={conf}"],
            env={**os.environ, **pw_env()},
            stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    pid_file = get_paths().temp / "pipewire.pid"
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    pid_file.write_text(str(proc.pid))
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if socket.is_socket():
            logger.info("user-space PipeWire daemon pid=%s socket=%s", proc.pid, socket)
            return pipewire_status()
        if proc.poll() is not None:
            tail = _file_tail(log_file, 6)
            raise VCForgeError(
                f"PipeWire daemon exited early (code {proc.returncode}): "
                + (" | ".join(tail) if tail else "no output — see logs/pipewire.log"))
        time.sleep(0.05)
    proc.terminate()
    raise VCForgeError(
        "PipeWire daemon did not create its socket within 15s — "
        + (" | ".join(_file_tail(log_file, 6)) or "see logs/pipewire.log"))


def stop_pipewire_daemon() -> bool:
    """Stop the user-space PipeWire daemon started by ``start_pipewire_daemon``.

    A system daemon is never touched (only the pid we spawned is killed).
    Returns True when a process was terminated.
    """
    pid_file = get_paths().temp / "pipewire.pid"
    try:
        pid = int(pid_file.read_text().strip())
    except (OSError, ValueError):
        return False
    stopped = False
    try:
        os.killpg(os.getpgid(pid), 15)
        stopped = True
    except (ProcessLookupError, PermissionError, OSError):
        pass
    pid_file.unlink(missing_ok=True)
    (runtime_dir() / "pipewire-0").unlink(missing_ok=True)
    return stopped


# ====================================================================== #
# Forge catalog helpers (local FS level)
# ====================================================================== #

def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _catalog_find_model(model_dir: Path, name: str) -> dict[str, Any] | None:
    """Find a model by display name in the Forge NanoID catalog."""
    order = (_read_json(model_dir / "catalog.json") or {}).get("order") or []
    if not isinstance(order, list):
        return None
    for mid in order:
        for params_path in model_dir.glob(f"* - {mid}/params.json"):
            data = _read_json(params_path)
            if isinstance(data, dict) and data.get("name") == name:
                return data
    return None


def _settings_json_path(forge_root: Path) -> Path:
    return forge_root / "settings" / "vc_conf.json"


# ====================================================================== #
# Service
# ====================================================================== #

class VCForgeService:
    """Lifecycle manager for a local VCClient Forge backend deployment."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._server_proc: subprocess.Popen | None = None
        self._server_pid_file = get_paths().temp / "vcforge.pid"
        # ---- progress state (read by the status API from other threads) ----
        self.state: str = "idle"      # idle|cloning|syncing|pipewire|model|importing|starting|running|error|stopped
        self.error: str | None = None
        self.step: str = ""
        self.started_at: float | None = None
        self.finished_at: float | None = None
        self.progress: float = 0.0     # 0..1 for the active step
        self.log_tail: list[str] = []

    # ------------------------------------------------------------------ config
    @property
    def cfg(self) -> HuggingFaceConfig:
        return get_config().huggingface

    @property
    def root(self) -> Path:
        """Directory of the vcclient-forge checkout (third_party/vcclient-forge)."""
        override = os.environ.get("VC_FORGE_ROOT", "").strip()
        if override:
            return Path(override)
        return get_paths().root / "third_party" / "vcclient-forge"

    def _nvidia_gpu_available(self) -> bool:
        if os.environ.get("VC_FORGE_DISABLE_GPU_AUTO") == "1":
            return False
        if not shutil.which("nvidia-smi"):
            return False
        try:
            proc = subprocess.run(
                ["nvidia-smi", "-L"],
                capture_output=True, text=True, timeout=5,
            )
            return proc.returncode == 0 and "GPU" in (proc.stdout or "")
        except Exception:
            return False

    def resolve_forge_extra(self) -> str:
        """Select uv extra for vcclient-forge: auto-use 'nvidia' on NVIDIA Linux."""
        override = os.environ.get("VC_FORGE_EXTRA", "").strip()
        if override:
            return override
        if sys.platform.startswith("linux") and self._nvidia_gpu_available():
            return "nvidia"
        return "standard"

    def _backend_python(self) -> Path | None:
        venv = self.root / "backend" / ".venv"
        cand = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        return cand if cand.is_file() else None

    def _backend_has_cuda_ep(self) -> bool:
        venv = self.root / "backend" / ".venv"
        if not venv.is_dir():
            return False
        return any(venv.rglob("libonnxruntime_providers_cuda.so")) or any(
            venv.rglob("onnxruntime_providers_cuda.dll")
        )

    @property
    def model_dir(self) -> Path:
        return self.root / "model_dir"

    def token_configured(self) -> bool:
        return bool(self.cfg.token_from_env())

    # ------------------------------------------------------------------ env
    def forge_env(self) -> dict[str, str]:
        """Environment for the Forge process: HF token + PipeWire runtime.

        The token is injected through environment variables only — it never
        touches any file on disk and never appears in API responses.
        """
        env = os.environ.copy()
        # Forge lives in its own isolated backend/.venv (Python 3.14); never let
        # outer platform uv/venv overrides (Kaggle/Colab/uv run) collide with it.
        for var in ("UV_PROJECT_ENVIRONMENT", "UV_NO_SYNC", "VIRTUAL_ENV", "PYTHONHOME"):
            env.pop(var, None)
        token = self.cfg.token_from_env()
        if token:
            env.setdefault("HF_TOKEN", token)
            env.setdefault("RVC_HF_TOKEN", token)
        if not _p_non_linux():
            env.update(pw_env())  # PipeWire user-space runtime for audio stack
        env["VC_FORGE_PORT"] = str(forge_port())
        return env

    # ------------------------------------------------------------------ status
    def status(self) -> dict[str, Any]:
        try:
            server_running = self._server_running()
        except Exception:
            server_running = False
        is_default = self.model_is_default()
        effective_state = self.state
        effective_progress = self.progress
        active_thread = self._thread is not None and self._thread.is_alive()
        if effective_state == "idle" and not active_thread and server_running and self.installed():
            effective_state = "running"
            effective_progress = 1.0 if is_default else 0.92
        return {
            "state": effective_state,
            "step": self.step,
            "error": self.error,
            "progress": effective_progress,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "log_tail": list(self.log_tail),
            "forge": {
                "root": str(self.root),
                "installed": self.installed(),
                "version": self.forge_version(),
                "running": server_running,
                "server_running": server_running,
                "pid": self.server_pid() if server_running else None,
                "host": forge_host(),
                "port": forge_port(),
                "base_url": forge_base_url(),
                "python": self._python_version(),
            },
            "pipewire": pipewire_status(),
            "model": {
                "repo_id": self.cfg.repo_id,
                "model_file": self.cfg.model_file,
                "index_file": self.cfg.index_file,
                "local_name": self.cfg.local_name,
                "token_configured": self.token_configured(),
                "imported": self.model_imported(),
                "is_default": is_default,
                "engine_default": is_default,
            },
        }

    def installed(self) -> bool:
        return (self.root / "backend" / "main.py").is_file()

    def forge_version(self) -> str | None:
        data = _read_json(self.root / "package.json")
        return data.get("version") if isinstance(data, dict) else None

    def _python_version(self) -> str | None:
        """Python inside the forge uv venv (pyvenv.cfg)."""
        cfg_file = self.root / "backend" / ".venv" / "pyvenv.cfg"
        data = _read_json(cfg_file) if cfg_file.suffix == ".json" else None
        if not cfg_file.is_file():
            return None
        try:
            for line in cfg_file.read_text(encoding="utf-8").splitlines():
                if line.startswith("version ="):
                    return line.split("=", 1)[1].strip()
        except Exception:
            return None
        return None

    def model_imported(self) -> bool:
        """True when the HF voice model is present in the Forge catalog."""
        return _catalog_find_model(self.model_dir, self.cfg.local_name) is not None

    def model_is_default(self) -> bool:
        data = _read_json(_settings_json_path(self.root))
        return isinstance(data, dict) and data.get("model_id") is not None and \
            _catalog_find_model(self.model_dir, self.cfg.local_name) is not None \
            and data.get("model_id") in (self._catalog_ids())

    def _catalog_ids(self) -> list[str]:
        order = (_read_json(self.model_dir / "catalog.json") or {}).get("order") or []
        return order if isinstance(order, list) else []

    # ------------------------------------------------------------------ server
    def _server_running(self) -> bool:
        try:
            with httpx.Client(timeout=2.5) as client:
                resp = client.get(f"{forge_base_url()}/api/session")
                return resp.status_code == 200
        except Exception:
            return False

    def server_pid(self) -> int | None:
        try:
            return int(self._server_pid_file.read_text().strip())
        except (OSError, ValueError):
            return None

    def _alive(self, pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return True
        except (ProcessLookupError, PermissionError):
            return False

    # ------------------------------------------------------------------ tasks
    def start(self) -> dict[str, Any]:
        """Full pipeline in a background thread: clone → sync → pipewire →
        model download → import → start server. Idempotent per step."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return {"started": False, "message": "forge task already running"}
            self.state = "cloning"
            self.error = None
            self.step = "clone repository"
            self.progress = 0.0
            self.started_at = time.time()
            self.finished_at = None
            self.log_tail = []
            self._thread = threading.Thread(
                target=self._pipeline_worker, name="vcforge-pipeline", daemon=True)
            self._thread.start()
        return {"started": True,
                "message": "running in background; poll /api/vcforge/status"}

    def start_server_only(self) -> dict[str, Any]:
        """Start the installed Forge server (and import default model if needed)
        without re-cloning or re-syncing."""
        if not self.installed():
            raise VCForgeError("Forge غير مثبت — نفّذ الإعداد الكامل أولًا")
        if self._server_running() and self.model_is_default():
            self.state = "running"
            self.step = ""
            self.progress = 1.0
            return {"started": False, "message": "server already running",
                    "base_url": forge_base_url()}
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return {"started": False, "message": "forge task already running"}
            self.state = "starting"
            self.error = None
            self.step = "start Forge server (port " + str(forge_port()) + ")"
            self.progress = 0.70
            self.started_at = time.time()
            self.finished_at = None
            self.log_tail = []
            self._thread = threading.Thread(
                target=self._server_only_worker, name="vcforge-server-start", daemon=True)
            self._thread.start()
        return {"started": True,
                "message": "starting Forge server in background; poll /api/vcforge/status"}

    def _server_only_worker(self) -> None:
        try:
            self._log("starting installed VCClient Forge server")
            if self.resolve_forge_extra() == "nvidia" and not self._backend_has_cuda_ep():
                self._log("NVIDIA GPU detected and Forge CUDA runtime missing — upgrading backend (--extra nvidia)")
                if self._server_running():
                    self.stop()
                self._sync_backend()
            self._setup_pipewire()
            self._start_server()
            pth = get_paths().models / f"{self.cfg.local_name}.pth"
            if pth.is_file() and pth.stat().st_size > 0:
                self._import_model()
            elif not self.model_is_default() and self.token_configured():
                self._download_model()
                self._import_model()
            self.state = "running"
            self.step = ""
            self.progress = 1.0
            self.finished_at = time.time()
            self._log("VCClient Forge is READY at " + forge_base_url())
        except Exception as exc:  # noqa: BLE001
            self.state = "error"
            self.error = str(exc)
            self.finished_at = time.time()
            self._log(f"server start failed: {exc}")
            logger.exception("VCForge server start failed")

    def stop(self) -> dict[str, Any]:
        """Stop the Forge server process (PipeWire daemon is left running)."""
        pid = self.server_pid()
        stopped = False
        if pid is not None and self._alive(pid):
            try:
                if hasattr(os, "killpg"):
                    os.killpg(os.getpgid(pid), 15)
                elif os.name == "nt":
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)],
                                   capture_output=True, timeout=10)
                else:
                    os.kill(pid, 15)
            except (ProcessLookupError, PermissionError, OSError, subprocess.SubprocessError):
                pass
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline and self._alive(pid):
                time.sleep(0.2)
            stopped = not self._alive(pid)
        self._server_pid_file.unlink(missing_ok=True)
        if self.state == "running":
            self.state = "stopped"
        return {"stopped": stopped or pid is None, "pid": pid}

    def _run_pipeline(
        self,
        *,
        start_server: bool = True,
        require_model: bool = True,
        verify: bool = False,
        progress_cb: Callable[[str, float, str], None] | None = None,
    ) -> dict[str, Any] | None:
        """Execute clone → sync → PipeWire → model → server → model merge."""
        def _emit(stage: str, pct: float, msg: str) -> None:
            if progress_cb is not None:
                progress_cb(stage, pct, msg)

        self._log("starting VCClient Forge integration pipeline")
        _emit("cloning", 0.02, "cloning/updating vcclient-forge")
        self._install_or_update()
        _emit("syncing", 0.10, "syncing vcclient-forge backend (Python 3.14)")
        self._sync_backend()
        _emit("pipewire", 0.46, "configuring audio runtime (PipeWire / headless)")
        self._setup_pipewire()

        pth = get_paths().models / f"{self.cfg.local_name}.pth"
        has_local_pth = pth.is_file() and pth.stat().st_size > 0
        model_available = False
        if has_local_pth or self.token_configured():
            _emit("model", 0.56, f"preparing model {self.cfg.repo_id}")
            self._download_model()
            model_available = True
        elif require_model:
            raise VCForgeError(
                "RVC_HF_TOKEN غير مضبوط والنموذج المحلي غير موجود — تعذر دمج النموذج في VCClient Forge")
        else:
            self._log("HF token and local model not present — starting Forge server without model merge")
            self.progress = 0.80

        verification: dict[str, Any] | None = None
        if start_server:
            _emit("starting", 0.82, f"starting VCClient Forge server on {forge_base_url()}")
            self._start_server()
            if model_available:
                _emit("importing", 0.93, "merging/importing model into VCClient Forge (ONNX)")
                self._import_model()
                self.progress = 1.0
            else:
                self.progress = 0.92
            self.state = "running"
            self.step = ""
            if verify:
                verification = self.verify_api()
                if not verification.get("ok") and require_model:
                    raise VCForgeError(f"VCClient Forge API verify failed: {verification}")
            self._log("VCClient Forge is READY at " + forge_base_url())
            _emit("running", self.progress, f"VCClient Forge ready at {forge_base_url()}")
        else:
            self.state = "stopped"
            self.step = ""
            self.progress = 0.80 if model_available else 0.55
            _emit("stopped", self.progress, "VCClient Forge installed (server start skipped)")

        self.finished_at = time.time()
        return verification

    def provision(
        self,
        *,
        start_server: bool = True,
        require_model: bool = False,
        verify: bool = True,
        progress_cb: Callable[[str, float, str], None] | None = None,
    ) -> dict[str, Any]:
        """Synchronous installer entry point: install Forge, merge model, start server."""
        self.started_at = time.time()
        self.finished_at = None
        self.error = None
        verification = self._run_pipeline(
            start_server=start_server,
            require_model=require_model,
            verify=verify,
            progress_cb=progress_cb,
        )
        return {
            "ok": True,
            "status": self.status(),
            "verification": verification,
        }

    def _pipeline_worker(self) -> None:
        try:
            self._run_pipeline(start_server=True, require_model=True, verify=False)
        except Exception as exc:  # noqa: BLE001 — surfaced via status API
            self.state = "error"
            self.error = str(exc)
            self.finished_at = time.time()
            self._log(f"pipeline failed: {exc}")
            logger.exception("VCForge pipeline failed")

    # -- clone / update -------------------------------------------------------
    def _install_or_update(self) -> None:
        self.step = "clone repository"
        self.state = "cloning"
        self.progress = 0.02
        root = self.root
        root.parent.mkdir(parents=True, exist_ok=True)
        if (root / ".git").is_dir():
            self._log("updating existing forge checkout (git pull)")
            try:
                _run(["git", "-C", str(root), "pull", "--ff-only"],
                     env=self.forge_env(), timeout=120)
            except VCForgeError as exc:
                if self.installed():
                    self._log(f"git pull skipped ({exc}) — using existing checkout")
                else:
                    raise
        elif root.exists() and any(root.iterdir()):
            # leftover non-git directory — refuse to clobber silently
            raise VCForgeError(
                f"{root} exists and is not a git checkout; remove it and retry")
        else:
            self._log("cloning vcclient-forge (shallow)")
            shutil.rmtree(root, ignore_errors=True)
            _run(["git", "clone", "--depth", "1", FORGE_REPO_URL, str(root)],
                 env=self.forge_env(), timeout=900)
        self._ensure_cuda_memory_fix()
        self.progress = 0.08

    def _ensure_cuda_memory_fix(self) -> None:
        """Prevent ORT CUDA BFC arena from grabbing entire GPU VRAM / crashing on switch."""
        cuda_py = self.root / "backend" / "vcclient" / "device" / "providers" / "cuda.py"
        if not cuda_py.is_file():
            return
        try:
            text = cuda_py.read_text(encoding="utf-8")
            old = 'return (["CUDAExecutionProvider"], [{"device_id": device.device_index}])'
            new = (
                'return (["CUDAExecutionProvider"], [{"device_id": device.device_index, '
                '"arena_extend_strategy": "kSameAsRequested", '
                '"cudnn_conv_algo_search": "DEFAULT", '
                '"cudnn_conv_use_max_workspace": "0", '
                '"do_copy_in_default_stream": True}])'
            )
            if old in text:
                cuda_py.write_text(text.replace(old, new, 1), encoding="utf-8")
                self._log("patched cuda.py with kSameAsRequested + DEFAULT cuDNN search (max_workspace=0)")
            elif '"cudnn_conv_algo_search": "HEURISTIC"' in text:
                patched = text.replace('"cudnn_conv_algo_search": "HEURISTIC"', '"cudnn_conv_algo_search": "DEFAULT"')
                if '"cudnn_conv_use_max_workspace": "0"' not in patched:
                    patched = patched.replace(
                        '"cudnn_conv_algo_search": "DEFAULT"',
                        '"cudnn_conv_algo_search": "DEFAULT", "cudnn_conv_use_max_workspace": "0"',
                        1,
                    )
                cuda_py.write_text(patched, encoding="utf-8")
                self._log("updated cuda.py patch to cudnn_conv_algo_search=DEFAULT")
        except OSError as exc:
            logger.debug("cuda.py memory patch skipped: %s", exc)

    # -- uv sync --------------------------------------------------------------
    def _sync_backend(self) -> None:
        """uv sync of the forge backend on its pinned Python (>=3.14)."""
        self.state = "syncing"
        explicit = os.environ.get("VC_FORGE_EXTRA", "").strip()
        extra = self.resolve_forge_extra()
        self.step = f"uv sync backend (Python 3.14 + {extra})"
        self.progress = 0.10
        self._log(f"uv sync --project backend --extra {extra}")
        cmd = ["uv", "sync", "--project", str(self.root / "backend"),
               "--extra", extra, "--no-dev"]
        stop_tick = threading.Event()

        def _tick_sync_progress() -> None:
            while not stop_tick.wait(1.0):
                if self.progress < 0.44:
                    self.progress = round(min(0.44, self.progress + 0.015), 3)

        ticker = threading.Thread(
            target=_tick_sync_progress, name="vcforge-sync-progress", daemon=True)
        ticker.start()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True,
                                  env=self.forge_env(), timeout=_UV_SYNC_TIMEOUT_S)
        finally:
            stop_tick.set()
            ticker.join(timeout=2.0)
        if proc.returncode != 0 and extra == "nvidia" and not explicit:
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-4:]
            self._log("nvidia extra sync failed (" + " | ".join(tail) + ") — falling back to standard")
            proc = subprocess.run(
                ["uv", "sync", "--project", str(self.root / "backend"),
                 "--extra", "standard", "--no-dev"],
                capture_output=True, text=True,
                env=self.forge_env(), timeout=_UV_SYNC_TIMEOUT_S,
            )
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-8:]
            raise VCForgeError(
                "uv sync failed: " + " | ".join(tail))
        self.progress = 0.45
        self._log("backend environment synced")

    # -- pipewire --------------------------------------------------------------
    def _setup_pipewire(self) -> None:
        """Best-effort local audio layer — never fatal to the pipeline.

        Forge is audio-optional by design: the browser streams audio over
        WebSocket, so a headless server (Colab/containers) runs fine
        WITHOUT PipeWire (the forge backend catches the device probe
        failure and disables local audio I/O with a warning). We still try
        to start it — real desktops gain local device support — but a
        failure here must not kill the pipeline anymore. (The Colab log's
        fatal "PipeWire daemon exited early (code 234)" came from here.)
        """
        self.state = "pipewire"
        self.step = "PipeWire audio server (user-space, best-effort)"
        self.progress = 0.46

        def _prog(frac: float, msg: str) -> None:
            self.progress = 0.46 + 0.09 * frac
            self._log(f"pipewire: {msg}")

        try:
            status = install_pipewire(progress=_prog)
            if not status.get("daemon_running"):
                raise VCForgeError("PipeWire daemon is not running after setup")
        except VCForgeError as exc:
            self._log(f"pipewire unavailable ({exc}) — continuing WITHOUT it; "
                      "Forge serves audio over WebSocket only")
            logger.warning("PipeWire setup skipped (forge continues headless): %s", exc)
        self.progress = 0.55

    # -- model download --------------------------------------------------------
    def _download_model(self) -> None:
        """Download the HF voice model via env-config (reuses local copy)."""
        self.state = "model"
        self.step = f"download {self.cfg.repo_id} via RVC_HF_* env"
        self.progress = 0.56
        cfg = self.cfg
        paths = get_paths()
        pth = paths.models / f"{cfg.local_name}.pth"
        index = paths.models / f"{cfg.local_name}.index"
        pth_ready = pth.is_file() and pth.stat().st_size > 0
        index_ready = index.is_file() and index.stat().st_size > 0
        if not pth_ready and not self.token_configured():
            self._log("RVC_HF_TOKEN/HF_TOKEN not set — cannot download private model")
            raise VCForgeError(
                "RVC_HF_TOKEN غير مضبوط — أضف التوكن في .env أو كمتغير بيئة ثم أعد المحاولة")
        # reuse the platform's already-downloaded copy (hf_model_service)
        if not pth_ready:
            self._download_hf_file(cfg.model_file, pth, 0.56, 0.72)
        else:
            self._log(f"reusing existing {pth.name} from the platform model store")
        if not index_ready:
            if self.token_configured() and cfg.index_file:
                try:
                    self._download_hf_file(cfg.index_file, index, 0.72, 0.80)
                except VCForgeError as exc:
                    self._log(f"optional index file not downloaded ({exc}) — continuing with .pth")
            else:
                self._log(f"{index.name} not present — continuing with .pth only")
        else:
            self._log(f"reusing existing {index.name} from the platform model store")
        self.progress = 0.80

    def _download_hf_file(self, remote: str, dest: Path,
                          p_from: float, p_to: float) -> None:
        cfg = self.cfg
        url = cfg.resolve_url(remote)
        headers = {"Authorization": f"Bearer {cfg.token_from_env()}"}
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        offset = tmp.stat().st_size if tmp.exists() else 0
        req_headers = dict(headers)
        if offset:
            req_headers["Range"] = f"bytes={offset}-"
        with httpx.Client(follow_redirects=True, timeout=120.0,
                          headers=req_headers) as client:
            with client.stream("GET", url) as resp:
                if resp.status_code == 416 and offset:
                    pass  # file already complete server-side
                elif resp.status_code not in (200, 206):
                    raise VCForgeError(
                        f"download failed ({resp.status_code}) for {url}")
                else:
                    total = int(resp.headers.get("content-length", 0)) + (
                        0 if resp.status_code == 200 else offset)
                    done = offset
                    mode = "ab" if (offset and resp.status_code == 206) else "wb"
                    with open(tmp, mode) as fh:
                        for chunk in resp.iter_bytes(1024 * 1024):
                            fh.write(chunk)
                            done += len(chunk)
                            if total:
                                self.progress = p_from + (p_to - p_from) * (done / total)
        tmp.replace(dest)
        self._log(f"downloaded {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")

    # -- server ----------------------------------------------------------------
    def _start_server(self) -> None:
        self.state = "starting"
        self.step = "start Forge server (port " + str(forge_port()) + ")"
        self.progress = 0.82
        if self._server_running():
            self.progress = 0.92
            self._log("Forge server already running — reusing")
            return
        self._ensure_cuda_memory_fix()
        # stale pid file? clean it
        pid = self.server_pid()
        if pid is not None and not self._alive(pid):
            self._server_pid_file.unlink(missing_ok=True)
        log_file = get_paths().logs / "vcforge.log"
        log_file.parent.mkdir(parents=True, exist_ok=True)
        backend_py = self._backend_python()
        if backend_py is not None:
            cmd = [str(backend_py), str(self.root / "backend" / "main.py"),
                   "--host", forge_host(), "--port", str(forge_port())]
        else:
            cmd = ["uv", "run", "--project", str(self.root / "backend"),
                   "--no-sync", "--no-dev", "python", str(self.root / "backend" / "main.py"),
                   "--host", forge_host(), "--port", str(forge_port())]
        self._log("launching: " + " ".join(shlex.quote(c) for c in cmd))
        popen_kwargs: dict[str, Any] = {
            "env": self.forge_env(),
            "stdout": None,
            "stderr": subprocess.STDOUT,
            "cwd": str(self.root),
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = (
                getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200)
                | getattr(subprocess, "DETACHED_PROCESS", 0x8)
            )
        else:
            popen_kwargs["start_new_session"] = True
        with open(log_file, "ab") as log:
            popen_kwargs["stdout"] = log
            proc = subprocess.Popen(cmd, **popen_kwargs)
        self._server_proc = proc
        self._server_pid_file.parent.mkdir(parents=True, exist_ok=True)
        self._server_pid_file.write_text(str(proc.pid))
        deadline = time.monotonic() + _SERVER_START_TIMEOUT_S
        last_progress = 0.83
        while time.monotonic() < deadline:
            if self._server_running():
                self.progress = 0.92
                self._log("Forge server is UP at " + forge_base_url())
                return
            if proc.poll() is not None:
                raise VCForgeError(
                    f"Forge server exited early (code {proc.returncode}) — see logs/vcforge.log")
            last_progress = min(0.91, last_progress + 0.0005)
            self.progress = last_progress
            time.sleep(0.5)
        raise VCForgeError("Forge server did not become ready within "
                            f"{_SERVER_START_TIMEOUT_S}s — see logs/vcforge.log")

    # -- model import ----------------------------------------------------------
    def _import_model(self) -> None:
        """Import the .pth + .index into Forge via its REST API."""
        self.state = "importing"
        self.step = "import model into Forge catalog (.pth → ONNX)"
        self.progress = 0.93
        cfg = self.cfg
        paths = get_paths()
        pth = paths.models / f"{cfg.local_name}.pth"
        index = paths.models / f"{cfg.local_name}.index"
        if not pth.is_file() or pth.stat().st_size == 0:
            raise VCForgeError(f"model file missing: {pth}")
        if not self._server_running():
            raise VCForgeError("Forge server is not running — cannot import the model")

        with httpx.Client(timeout=900.0) as client:
            models_resp = client.get(f"{forge_base_url()}/api/models")
            models = models_resp.json() if models_resp.status_code == 200 else []
            if not isinstance(models, list):
                models = []
            existing = next((m for m in models
                            if isinstance(m, dict) and m.get("name") == cfg.local_name), None)
            if existing is not None:
                self._log(f"model '{cfg.local_name}' already in Forge catalog "
                          f"(id={existing.get('id')}) — setting default only")
                model_id = existing.get("id")
                self.progress = 0.97
            else:
                self._log("POST /api/models (multipart; Forge converts .pth → ONNX)")
                stop_tick = threading.Event()

                def _tick_import_progress() -> None:
                    while not stop_tick.wait(1.0):
                        if self.progress < 0.97:
                            self.progress = round(min(0.97, self.progress + 0.005), 3)

                ticker = threading.Thread(
                    target=_tick_import_progress, name="vcforge-import-progress", daemon=True)
                ticker.start()
                try:
                    with open(pth, "rb") as mf:
                        files: dict[str, tuple[str, Any, str]] = {
                            "model_file": (pth.name, mf, "application/octet-stream"),
                        }
                        if index.is_file() and index.stat().st_size > 0:
                            with open(index, "rb") as inf:
                                files["index_file"] = (index.name, inf, "application/octet-stream")
                                resp = client.post(
                                    f"{forge_base_url()}/api/models",
                                    files=files,
                                    data={"name": cfg.local_name},
                                )
                        else:
                            resp = client.post(
                                f"{forge_base_url()}/api/models",
                                files=files,
                                data={"name": cfg.local_name},
                            )
                finally:
                    stop_tick.set()
                    ticker.join(timeout=2.0)
                if resp.status_code != 201:
                    raise VCForgeError(
                        f"model import failed ({resp.status_code}): {resp.text[:400]}")
                model_id = resp.json().get("id")
                self.progress = 0.98
                self._log(f"imported as model_id={model_id} (ONNX)")
            # make it the persisted default model (If-Match optimistic lock)
            self.step = "set default model in Forge settings"
            resp = client.get(f"{forge_base_url()}/api/settings")
            etag = resp.headers.get("etag")
            settings = resp.json()
            settings["model_id"] = model_id
            # auto-select GPU compute device when available and currently on CPU (0)
            if settings.get("compute_device_id", 0) == 0:
                try:
                    cdev_resp = client.get(f"{forge_base_url()}/api/devices/compute")
                    if cdev_resp.status_code == 200:
                        cdevs = cdev_resp.json()
                        if isinstance(cdevs, list):
                            gpu_dev = next(
                                (d for d in cdevs
                                 if isinstance(d, dict) and (
                                     d.get("device_type") == "GPU"
                                     or d.get("provider") in ("cuda", "tensorrt_rtx", "directml")
                                 )),
                                None,
                            )
                            if gpu_dev is not None and gpu_dev.get("id") is not None:
                                settings["compute_device_id"] = int(gpu_dev["id"])
                                self._log(f"auto-selected GPU compute device id={gpu_dev['id']} ({gpu_dev.get('name')})")
                except Exception:
                    pass
            headers = {"If-Match": etag} if etag else {}
            resp2 = client.put(f"{forge_base_url()}/api/settings",
                               json=settings, headers=headers)
            if resp2.status_code not in (200, 409):
                raise VCForgeError(f"settings update failed ({resp2.status_code})")
            self.progress = 0.99
            self._log(f"model_id={model_id} set as default in settings/vc_conf.json")

    # ------------------------------------------------------------------ misc
    def _log(self, msg: str) -> None:
        logger.info("[vcforge] %s", msg)
        self.log_tail.append(time.strftime("%H:%M:%S ") + msg)
        del self.log_tail[:-40]

    # ------------------------------------------------------------------ verify
    def verify_api(self) -> dict[str, Any]:
        """Probe every documented Forge REST endpoint and report health."""
        results: dict[str, Any] = {"base_url": forge_base_url(), "endpoints": {}}
        if not self._server_running():
            return {"ok": False, "error": "Forge server is not running"}
        checks = [
            ("GET /api/session", "GET", "/api/session", None),
            ("GET /api/models", "GET", "/api/models", None),
            ("GET /api/settings", "GET", "/api/settings", None),
            ("GET /api/devices/audio", "GET", "/api/devices/audio", None),
            ("GET /api/devices/compute", "GET", "/api/devices/compute", None),
            ("GET /api/logs", "GET", "/api/logs", None),
            ("GET /docs", "GET", "/docs", None),
            ("GET /openapi.json", "GET", "/openapi.json", None),
        ]
        ok_count = 0
        with httpx.Client(timeout=20.0) as client:
            for label, method, path, _ in checks:
                try:
                    resp = client.request(method, forge_base_url() + path)
                    ok = resp.status_code < 400
                    ok_count += ok
                    results["endpoints"][label] = {
                        "status": resp.status_code, "ok": ok,
                    }
                except Exception as exc:
                    results["endpoints"][label] = {"status": 0, "ok": False,
                                                   "error": str(exc)[:200]}
        results["ok"] = ok_count == len(checks)
        results["checked"] = len(checks)
        results["passed"] = ok_count
        return results

    # ------------------------------------------------------------------ startup
    def ensure_ready(self) -> None:
        """Startup hook: sync state when Forge was provisioned externally."""
        if self.installed() and self._server_running():
            if self.model_is_default():
                self.state = "running"
                self.step = ""
                self.progress = 1.0
                self.finished_at = time.time()
            else:
                self.state = "running"
                self.progress = 0.92
            self._log("VCClient Forge detected running on startup at " + forge_base_url())
        elif self.installed() and not self._server_running():
            if self.model_imported() and pipewire_status()["daemon_running"]:
                self._log("forge installed but server down — start via API/CLI")


def build_vcforge_service() -> VCForgeService:
    return VCForgeService()
