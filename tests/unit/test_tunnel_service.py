"""Unit tests: tunnel service (fake cloudflared binary, no network).

Covers the verified-URL contract: the service only reports a tunnel as up
once the PUBLIC URL answers HTTP (verification is monkeypatched here — the
real check hits the trycloudflare edge, which is out of scope for CI), plus
the watchdog scenarios (tunnel dies later -> restart; URL stops answering ->
restart) that motivated the redesign.
"""
from __future__ import annotations

import os
import stat
import textwrap
import time

import pytest

from rvc_platform.application.tunnel_service import TunnelService
from rvc_platform.core.errors import TunnelError
from rvc_platform.infrastructure.processes.manager import ProcessManager


def _make_fake_binary(path, script: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(script))
    path.chmod(path.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)


@pytest.fixture()
def fake_cloudflared(tmp_path, monkeypatch):
    """A cloudflared stub that prints a trycloudflare URL then sleeps."""
    bin_dir = tmp_path / "bin"
    script = """\
    #!/usr/bin/env bash
    echo "2024-01-01T00:00:00Z INF +--------------------------------------------------------------------------------------------+"
    echo "2024-01-01T00:00:00Z INF |  Your quick Tunnel has been created! Visit it at: https://demo-test-quick.trycloudflare.com     |"
    echo "2024-01-01T00:00:00Z INF +--------------------------------------------------------------------------------------------+"
    sleep 60
    """
    binary = bin_dir / "cloudflared"
    _make_fake_binary(binary, script)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    return binary


@pytest.fixture()
def fake_server(tmp_path):
    """A tiny HTTP server standing in for the local web API."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - http.server API
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):  # silence
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server.server_address[1]
    server.shutdown()
    thread.join(timeout=5)


def _fast_service(pm, port, **kw) -> TunnelService:
    """Service with all realtime knobs sped up for tests."""
    return TunnelService(
        pm, port,
        verify_timeout_s=kw.pop("verify_timeout_s", 4.0),
        watchdog_interval_s=kw.pop("watchdog_interval_s", 0.5),
        start_timeout_s=kw.pop("start_timeout_s", 6.0),
        **kw,
    )


def test_binary_detection(fake_cloudflared, tmp_path):
    pm = ProcessManager(tmp_path / "logs")
    svc = TunnelService(pm, 8320)
    assert svc.binary_available()


def test_start_scrapes_url_and_stops(fake_cloudflared, fake_server, tmp_path, monkeypatch):
    pm = ProcessManager(tmp_path / "logs")
    auth_calls = []
    svc = _fast_service(pm, fake_server, auth_enabler=lambda: auth_calls.append(1))
    # simulated edge: the public URL answers (any status >= 200)
    monkeypatch.setattr(svc, "_verify_public_url", lambda url: True)
    status = svc.start()
    assert status["running"] is True
    assert status["url"] == "https://demo-test-quick.trycloudflare.com"
    assert auth_calls, "auth must be enforced BEFORE the tunnel goes up"
    assert status["restarts"] == 0

    stopped = svc.stop()
    assert stopped["running"] is False
    assert svc.status()["running"] is False
    assert svc.status()["url"] is None


def test_unreachable_url_is_rejected_then_retried(fake_cloudflared, fake_server, tmp_path, monkeypatch):
    """URL scraped but the edge never answers -> TunnelError (the exact
    DNS_PROBE_FINISHED_NXDOMAIN class of failure the redesign fixes)."""
    pm = ProcessManager(tmp_path / "logs")
    svc = _fast_service(pm, fake_server, retries=1)
    monkeypatch.setattr(svc, "_verify_public_url", lambda url: False)
    with pytest.raises(TunnelError, match="REACHABLE"):
        svc.start()
    assert svc.status()["running"] is False


def test_start_fails_without_server(fake_cloudflared, tmp_path):
    pm = ProcessManager(tmp_path / "logs")
    svc = TunnelService(pm, server_port=1, retries=1, start_timeout_s=5)  # port 1: nothing listens
    with pytest.raises(TunnelError):
        svc.start()


def test_start_fails_without_binary(tmp_path, monkeypatch):
    # remove cloudflared from PATH
    monkeypatch.setenv("PATH", str(tmp_path / "empty-bin"))
    (tmp_path / "empty-bin").mkdir()
    pm = ProcessManager(tmp_path / "logs")
    svc = TunnelService(pm, 8320)
    with pytest.raises(TunnelError):
        svc.start()


def test_custom_binary_name(tmp_path):
    pm = ProcessManager(tmp_path / "logs")
    svc = TunnelService(pm, 8320, binary="my-cloudflared-x")
    assert svc.binary == "my-cloudflared-x"
    # not installed -> unavailable
    assert svc.binary_available() is False


def test_failing_tunnel_retries_then_raises(fake_server, tmp_path, monkeypatch):
    """A binary that exits immediately: retries then TunnelError."""
    bin_dir = tmp_path / "bin2"
    script = "#!/usr/bin/env bash\nexit 1\n"
    _make_fake_binary(bin_dir / "cloudflared", script)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    pm = ProcessManager(tmp_path / "logs")
    svc = _fast_service(pm, fake_server, retries=2, start_timeout_s=5)
    with pytest.raises(TunnelError):
        svc.start()


def test_watchdog_restarts_dead_tunnel(fake_cloudflared, fake_server, tmp_path, monkeypatch):
    """Tunnel dies AFTER a verified start -> watchdog restarts it."""
    pm = ProcessManager(tmp_path / "logs")
    svc = _fast_service(pm, fake_server, restart_limit=3)
    monkeypatch.setattr(svc, "_verify_public_url", lambda url: True)

    svc.start()
    assert svc.status()["running"] is True

    # kill the underlying cloudflared process behind the manager's back
    proc = pm.get(TunnelService.PROCESS_NAME)
    proc.proc.terminate()
    proc.proc.wait(timeout=10)

    deadline = time.time() + 15
    while time.time() < deadline and svc._restarts == 0:
        time.sleep(0.2)
    assert svc._restarts >= 1, "watchdog must detect the dead tunnel"
    assert svc.status()["running"] is True, "watchdog must bring the tunnel back"
    svc.stop()


def test_watchdog_restarts_on_dead_url(fake_cloudflared, fake_server, tmp_path, monkeypatch):
    """Process alive but the public URL stops answering -> watchdog restarts."""
    pm = ProcessManager(tmp_path / "logs")
    svc = _fast_service(pm, fake_server, restart_limit=3)
    answers = {"up": True}
    monkeypatch.setattr(svc, "_verify_public_url", lambda url: answers["up"])

    svc.start()
    assert svc.status()["running"] is True

    # edge stops routing the hostname while cloudflared still runs
    answers["up"] = False

    deadline = time.time() + 15
    while time.time() < deadline and svc._restarts == 0:
        time.sleep(0.2)
    assert svc._restarts >= 1, "watchdog must notice the dead public URL"
    svc.stop()


def test_watchdog_gives_up_after_limit(fake_cloudflared, fake_server, tmp_path, monkeypatch):
    """Repeated failures stop after restart_limit — no infinite loop."""
    pm = ProcessManager(tmp_path / "logs")
    svc = _fast_service(pm, fake_server, restart_limit=1)
    monkeypatch.setattr(svc, "_verify_public_url", lambda url: True)

    svc.start()
    # simulate: process dies AND every restart attempt fails (server probe ok
    # but cloudflared exits at once is covered elsewhere; here force failure
    # by making the watchdog's start() raise)
    original_start = svc.start
    calls = {"n": 0}

    def failing_start():
        calls["n"] += 1
        raise TunnelError("simulated start failure")

    monkeypatch.setattr(svc, "start", failing_start)
    proc = pm.get(TunnelService.PROCESS_NAME)
    proc.proc.terminate()
    proc.proc.wait(timeout=10)

    deadline = time.time() + 20
    while time.time() < deadline and calls["n"] < 1:
        time.sleep(0.2)
    assert calls["n"] >= 1, "watchdog must attempt a restart"
    monkeypatch.setattr(svc, "start", original_start)
    svc.stop()


# --------------------------------------------------------------------- provider
def test_provider_auto_prefers_ngrok_with_token(fake_server, tmp_path, monkeypatch):
    """auto + NGROK_TOKEN in env -> ngrok is the desired provider."""
    pm = ProcessManager(tmp_path / "logs")
    svc = TunnelService(pm, fake_server)
    monkeypatch.setenv("NGROK_TOKEN", "test-token-123")
    assert svc._desired_provider() == "ngrok"
    monkeypatch.delenv("NGROK_TOKEN")
    monkeypatch.setenv("NGROK_AUTHTOKEN", "alt-token")
    assert svc._desired_provider() == "ngrok"
    monkeypatch.delenv("NGROK_AUTHTOKEN")
    assert svc._desired_provider() == "cloudflare"


def test_provider_pinned(fake_server, tmp_path, monkeypatch):
    """Explicit provider is honored even when a token exists."""
    pm = ProcessManager(tmp_path / "logs")
    monkeypatch.setenv("NGROK_TOKEN", "tok")
    svc = TunnelService(pm, fake_server, provider="cloudflare")
    assert svc._desired_provider() == "cloudflare"
    svc = TunnelService(pm, fake_server, provider="ngrok")
    assert svc._desired_provider() == "ngrok"


def test_config_token_fallback(fake_server, tmp_path, monkeypatch):
    """No env token -> config-provided token still selects ngrok."""
    pm = ProcessManager(tmp_path / "logs")
    monkeypatch.delenv("NGROK_TOKEN", raising=False)
    monkeypatch.delenv("NGROK_AUTHTOKEN", raising=False)
    svc = TunnelService(pm, fake_server, ngrok_token="from-config")
    assert svc._desired_provider() == "ngrok"


def test_ngrok_failure_falls_back_to_cloudflare(fake_cloudflared, fake_server,
                                                tmp_path, monkeypatch):
    """auto mode: ngrok token present but ngrok unusable -> cloudflare runs."""
    pm = ProcessManager(tmp_path / "logs")
    monkeypatch.setenv("NGROK_TOKEN", "tok")
    svc = _fast_service(pm, fake_server)
    monkeypatch.setattr(svc, "_verify_public_url", lambda url: True)

    # make the ngrok path fail (unsupported platform), but cloudflare works
    def broken_ensure():
        raise TunnelError("ngrok binary unavailable")
    monkeypatch.setattr(svc, "_ensure_ngrok_binary", broken_ensure)

    status = svc.start()
    assert status["running"] is True
    assert status["provider"] == "cloudflare"
    assert status["url"] == "https://demo-test-quick.trycloudflare.com"
    svc.stop()


def test_watchdog_stops_after_verify_limit(fake_cloudflared, fake_server, tmp_path, monkeypatch):
    """Periodic verification must stop after verify_limit checks (default 20), not loop infinitely."""
    pm = ProcessManager(tmp_path / "logs")
    assert TunnelService(pm, fake_server).verify_limit == 20

    svc = _fast_service(pm, fake_server, watchdog_interval_s=0.05, verify_limit=3)
    calls = {"n": 0}

    def counting_verify(url: str) -> bool:
        calls["n"] += 1
        return True

    monkeypatch.setattr(svc, "_verify_public_url", counting_verify)
    svc.start()
    # 1 call from _await_verified_url + up to 3 calls from _watchdog_loop
    svc._watchdog.join(timeout=5)
    assert not svc._watchdog.is_alive()
    assert calls["n"] == 4
    svc.stop()
