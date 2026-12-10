"""Public-tunnel supervision with liveness verification (ngrok / cloudflare).

Provider selection: ``provider="auto"`` uses **ngrok** when NGROK_TOKEN (or
NGROK_AUTHTOKEN) is present in the environment — a registered authtoken
gives a stable tunnel domain and none of the trycloudflare NXDOMAIN
instability — and falls back to the free ephemeral cloudflare quick-tunnel
otherwise. ``provider`` can also pin one provider explicitly.

Both providers get the same contract:

* the public URL is scraped from the process/API,
* **the URL is verified actually reachable over HTTP before it is reported**
  (the URL alone proves nothing — a scraped name whose edge registration
  expired still "looks" up while DNS fails with NXDOMAIN),
* an auto-restart watchdog revives the tunnel if the process dies or the
  public URL stops answering, and
* bearer auth is enforced on the API for as long as the tunnel is up.

Quick tunnels are temporary by design — a new URL on every restart;
callers must re-read ``status()["url"]``.
"""
from __future__ import annotations

import logging
import os
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any

from rvc_platform.core.errors import TunnelError

logger = logging.getLogger(__name__)

_URL_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")

_NGROK_DL = {
    ("x86_64", "linux"): "https://bin.equinox.io/c/bNyj1mqqVgn/ngrok-stable-linux-amd64.tgz",
    ("aarch64", "linux"): "https://bin.equinox.io/c/bNyj1mqqVgn/ngrok-stable-linux-arm64.tgz",
    ("arm64", "linux"): "https://bin.equinox.io/c/bNyj1mqqVgn/ngrok-stable-linux-arm64.tgz",
}


def _resolve_ngrok_token(config_token: str = "") -> str:
    """ngrok authtoken from env (preferred) or config; empty = not available."""
    return (os.environ.get("NGROK_TOKEN")
            or os.environ.get("NGROK_AUTHTOKEN")
            or config_token or "").strip()


class TunnelService:
    PROCESS_NAME = "cloudflared"
    NGROK_PROCESS_NAME = "ngrok"

    def __init__(self, process_manager, server_port: int, retries: int = 3,
                 start_timeout_s: float = 30.0, auth_enabler=None,
                 binary: str = "cloudflared",
                 verify_timeout_s: float = 40.0,
                 watchdog_interval_s: float = 10.0,
                 restart_limit: int = 12,
                 verify_limit: int = 20,
                 provider: str = "auto",
                 ngrok_token: str = "",
                 ngrok_binary: str = "ngrok") -> None:
        self.pm = process_manager
        self.port = server_port
        self.retries = retries
        self.timeout = start_timeout_s
        self.auth_enabler = auth_enabler  # callable -> enable bearer auth
        self.binary = binary or "cloudflared"   # tunnel.binary config knob
        self.url: str | None = None
        self.started_at: float | None = None
        self.log_dir = process_manager.log_dir
        # liveness verification + watchdog knobs (test-injectable)
        self.verify_timeout_s = verify_timeout_s
        self.watchdog_interval_s = watchdog_interval_s
        self.restart_limit = restart_limit
        self.verify_limit = max(1, int(verify_limit))
        # provider resolution: auto -> ngrok (token present) else cloudflare
        self.provider = provider
        self.ngrok_token = ngrok_token
        self.ngrok_binary = ngrok_binary
        self._ngrok_listener = None
        self.active_provider: str | None = None
        self._watchdog: threading.Thread | None = None
        self._stop_evt = threading.Event()
        self._restarts = 0
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ provider
    def _desired_provider(self) -> str:
        if self.provider == "ngrok":
            return "ngrok"
        if self.provider == "cloudflare":
            return "cloudflare"
        # auto: ngrok only when an authtoken is configured
        return "ngrok" if _resolve_ngrok_token(self.ngrok_token) else "cloudflare"

    def _proc_name(self) -> str:
        return self.NGROK_PROCESS_NAME if self.active_provider == "ngrok" else self.PROCESS_NAME

    def _ensure_ngrok_binary(self) -> None:
        """Make the ngrok agent available via the official `ngrok` python package.

        The package auto-downloads the ngrok binary from ngrok's own CDN at
        first use (the old bin.equinox.io links are dead). The agent then runs
        in-process; a process entry is still registered in the manager so the
        UI's process panel and /api/tunnel/logs keep working.
        """
        try:
            import ngrok  # noqa: F401 - official agent wrapper

        except ImportError as exc:
            raise TunnelError(
                "ngrok python package not installed — run "
                "`pip install ngrok` (or `uv add ngrok`), or unset "
                "NGROK_TOKEN to use the cloudflare quick tunnel") from exc
        logger.info("ngrok agent available via official python package")

    def binary_available(self) -> bool:
        """True when the ACTIVE provider's binary is on PATH (or downloadable)."""
        if self._desired_provider() == "ngrok":
            return True  # _ensure_ngrok_binary downloads on demand
        return shutil.which(self.binary) is not None

    def _probe_server(self) -> bool:
        """Any HTTP answer (incl. 401) proves the server is up; no external curl."""
        try:
            import httpx

            response = httpx.get(
                f"http://127.0.0.1:{self.port}/api/system", timeout=5.0
            )
            return response.status_code >= 200
        except Exception:  # noqa: BLE001 - any transport failure = down
            return False

    # ------------------------------------------------------------------ verification
    def _verify_public_url(self, url: str) -> bool:
        """The tunnel is only 'up' once the PUBLIC URL answers over HTTP(S).

        This is the fix for the 'URL printed but DNS fails' class of bugs:
        scraping the log only proves cloudflared *registered* a name — it
        does not prove the name resolves or the edge proxy routes to us.
        Any status code (401/404 included) counts as reachable.
        """
        try:
            import httpx

            client = httpx.Client(
                base_url=url, timeout=8.0,
                # the edge's geo/CDN routing can differ per region; accept any answer
                follow_redirects=True,
                verify=False,  # quick tunnels are *.trycloudflare.com, cert is CF's own
                headers={"User-Agent": "VoiceCall-tunnel-verify/1.0"},
            )
            try:
                response = client.get("/api/system")
                logger.info("tunnel verification: HTTP %s via %s",
                            response.status_code, url)
                return response.status_code >= 200
            finally:
                client.close()
        except Exception as exc:  # noqa: BLE001
            # quick-tunnel hostnames take ~10-40s to propagate in DNS —
            # that is EXPECTED warm-up, not a failure worth a warning
            # (the old code spammed "verification failed" warnings every
            # poll until the name resolved).
            msg = str(exc)
            if ("Name or service not known" in msg
                    or "Temporary failure in name resolution" in msg
                    or "getaddrinfo" in msg
                    or exc.__class__.__name__ == "ConnectError"):
                logger.info(
                    "tunnel not reachable yet (DNS still propagating for %s) — retrying", url)
            else:
                logger.warning("tunnel verification failed for %s: %s", url, msg)
            return False

    def _await_verified_url(self, url: str) -> bool:
        """Poll the public URL until it answers or the verify timeout lapses."""
        deadline = time.time() + self.verify_timeout_s
        while time.time() < deadline:
            if self._verify_public_url(url):
                return True
            if self.active_provider == "cloudflare":
                proc = self.pm.get(self._proc_name())
                if proc is not None and not proc.is_running():
                    return False
            time.sleep(2.0)
        return False

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> dict[str, Any]:
        self.active_provider = self._desired_provider()
        proc_name = self._proc_name()
        with self._lock:
            current = self.pm.get(proc_name)
            if current and current.is_running():
                # a verified URL from an earlier start
                if self.url:
                    return self.status()
                # process alive but URL unverified (previous verify timeout):
                # recycle it — a fresh start clears the stale log (URLs from
                # earlier attempts would otherwise be scraped from the
                # accumulated log file and reported as current)
                self.pm.stop(proc_name)
        if self.active_provider == "ngrok":
            try:
                self._ensure_ngrok_binary()
            except TunnelError:
                # token present but ngrok unusable on this platform → cloudflare
                logger.warning("ngrok unavailable — falling back to cloudflare")
                self.active_provider = "cloudflare"
                proc_name = self._proc_name()
        if self.active_provider == "cloudflare" and not self.binary_available():
            raise TunnelError(
                "cloudflared is not installed; see docs/INSTALLATION.md "
                "(Linux: `sudo apt install cloudflared` / wget the .deb; "
                "Windows: winget install Cloudflare.cloudflared)"
            )
        if not self._probe_server():
            raise TunnelError(f"local server on port {self.port} is not responding")
        if self.auth_enabler:
            self.auth_enabler()  # never expose the dashboard unauthenticated

        last_error = ""
        for attempt in range(self.retries):
            if self.active_provider == "ngrok":
                url = self._start_ngrok_once()
            else:
                url = self._start_cloudflare_once()
            if url and self._await_verified_url(url):
                with self._lock:
                    self.url, self.started_at = url, time.time()
                    self._restarts = 0
                logger.info("tunnel up via %s (verified reachable): %s",
                            self.active_provider, url)
                self._ensure_watchdog()
                return self.status()
            if url:
                last_error = (f"URL {url} scraped but did NOT answer HTTP within "
                               f"{self.verify_timeout_s:.0f}s (edge/routing issue?)")
            else:
                last_error = f"{self.active_provider} exited before producing a URL"
            logger.warning("tunnel attempt %s/%s: %s", attempt + 1, self.retries,
                           last_error)
            self.pm.stop(self._proc_name())
            time.sleep(1.5 + attempt)  # small backoff between attempts
            # ngrok account exhausted (stale agent sessions hold the one static
            # free-plan domain and the 3-session quota — ERR_NGROK_334/108):
            # local ngrok.kill() cannot release them, and the authtoken cannot
            # call the REST API to kill remote sessions (needs an API key).
            # Falling back to the cloudflare quick tunnel guarantees a WORKING
            # public URL instead of failing with no tunnel at all.
            if (self.active_provider == "ngrok" and attempt + 1 < self.retries
                    and self.binary_available()):
                logger.warning(
                    "ngrok attempts failing — switching to the cloudflare "
                    "quick tunnel for a guaranteed public URL")
                self.active_provider = "cloudflare"
                self._clear_tunnel_log()
                continue
        raise TunnelError(
            f"could not obtain a REACHABLE public URL (provider "
            f"{self.active_provider}) after {self.retries} attempts; "
            f"last: {last_error}; check the log at "
            + str(self.log_dir / self._proc_name())
        )

    def _start_cloudflare_once(self) -> str | None:
        """One cloudflare attempt: fresh log, launch, scrape the URL."""
        self._clear_tunnel_log()
        proc = self.pm.create(
            self.PROCESS_NAME,
            [self.binary, "tunnel", "--url", f"http://127.0.0.1:{self.port}",
             "--no-autoupdate", "--protocol", "http2"],
        )
        proc.start()
        return self._poll_url_from_proc(proc, self.timeout)

    def _start_ngrok_once(self) -> str | None:
        """One ngrok attempt via the official `ngrok` python package.

        The package runs the ngrok agent in-process and returns a Listener
        whose .url() is the public address. A pseudo process entry is
        registered so the panel/logs view stays consistent; liveness of the
        ngrok side is covered by the public-URL watchdog like any provider.
        """
        token = _resolve_ngrok_token(self.ngrok_token)
        if not token:
            return None
        try:
            import ngrok

            # clean previous listener from an earlier attempt/restart
            ngrok.kill()
            listener = ngrok.forward(
                self.port, authtoken=token,
                # keep the interstitial warning page from swallowing HEAD/GET
                # probes on first connect (verification handles the rest)
                response_header_add="X-Tunnel-Provider: ngrok",
            )
            self._ngrok_listener = listener
            url = listener.url()
            # pseudo-entry so /api/processes + tunnel logs show something
            if not self.pm.get(self.NGROK_PROCESS_NAME):
                try:
                    pseudo = self.pm.create(
                        self.NGROK_PROCESS_NAME,
                        ["<ngrok-agent-in-process>"],
                    )
                    pseudo.started_at = time.time()
                    pseudo.exit_code = None
                    # ManagedProcess without start() is "not running"; the
                    # watchdog special-cases ngrok liveness via the URL probe
                    pseudo.is_running = lambda: bool(self._ngrok_listener)  # type: ignore[method-assign]
                except Exception:  # noqa: BLE001 - cosmetic entry only
                    pass
            return url
        except Exception as exc:  # noqa: BLE001
            logger.warning("ngrok forward failed: %s", exc)
            return None

    def _poll_url_from_proc(self, proc, timeout_s: float) -> str | None:
        """Scrape the trycloudflare URL from process output within a deadline."""
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            for line in proc.tail(80):
                found = _URL_RE.search(line)
                if found:
                    return found.group(0)
            if not proc.is_running():
                return None
            time.sleep(0.4)
        return None

    def _clear_tunnel_log(self) -> None:
        """Truncate the accumulated process log so only THIS attempt's URL counts.

        ManagedProcess.tail() reads the whole log file; without this, a URL
        from a previous (dead) attempt would be scraped and reported as live.
        """
        try:
            name = self._proc_name()
            proc = self.pm.get(name)
            log_path = proc.log_path if proc else (
                self.log_dir / name / f"{name}.log")
            log_path.write_text("", encoding="utf-8")
        except OSError:
            pass  # best effort — a stale log only costs a bogus retry, not a wrong report

    # ------------------------------------------------------------------ watchdog
    def _ensure_watchdog(self) -> None:
        with self._lock:
            if (self._watchdog and self._watchdog.is_alive()
                    and self._watchdog is not threading.current_thread()):
                return
            self._stop_evt.clear()
            self._watchdog = threading.Thread(
                target=self._watchdog_loop, name="tunnel-watchdog",
                daemon=True)
            self._watchdog.start()

    def _watchdog_loop(self) -> None:
        """Restart the tunnel (either provider) if it dies or the URL stops answering.

        Verification runs up to ``self.verify_limit`` (default 20) times rather
        than polling infinitely once the tunnel is confirmed stable.
        """
        checks = 0
        while not self._stop_evt.wait(self.watchdog_interval_s):
            if checks >= self.verify_limit:
                logger.info(
                    "tunnel verification completed (%s/%s checks) — stopping periodic checks",
                    checks, self.verify_limit)
                return
            checks += 1
            try:
                proc = self.pm.get(self._proc_name())
                alive = bool(proc and proc.is_running())
                url = self.url
                healthy = alive and url and self._verify_public_url(url)
                if healthy:
                    if checks >= self.verify_limit:
                        logger.info(
                            "tunnel verification completed (%s/%s checks) — stopping periodic checks",
                            checks, self.verify_limit)
                        return
                    continue
                if not alive:
                    reason = "process died"
                elif url:
                    reason = "public URL stopped answering"
                else:
                    reason = "no URL tracked"
                self._restarts += 1
                if self._restarts > self.restart_limit:
                    logger.error("tunnel restart limit (%s) reached — giving up; "
                                 "use a local URL or another provider",
                                 self.restart_limit)
                    self.url = None
                    return
                logger.warning("tunnel unhealthy (%s) — restarting (%s/%s)",
                               reason, self._restarts, self.restart_limit)
                try:
                    self.stop()
                    self.start()
                    return
                except TunnelError as exc:
                    logger.warning("tunnel restart attempt failed: %s", exc)
                    time.sleep(5.0)
            except Exception:  # noqa: BLE001 - watchdog must never die
                logger.exception("tunnel watchdog iteration failed")

    def stop(self) -> dict[str, Any]:
        self._stop_evt.set()  # halt the watchdog before stopping the process
        ok = True
        # ngrok: tear down the in-process listener (the agent may not be a
        # managed OS process at all)
        if getattr(self, "_ngrok_listener", None):
            try:
                import ngrok

                ngrok.kill()
            except Exception:  # noqa: BLE001
                ok = False
            self._ngrok_listener = None
        # cloudflare / pseudo-entry: through the process manager
        try:
            ok = self.pm.stop(self._proc_name()) or ok
        except Exception:  # noqa: BLE001
            ok = False
        self.url = None
        return {"running": False, "clean": ok, "provider": self.active_provider}

    def status(self) -> dict[str, Any]:
        if self.active_provider == "ngrok":
            running = bool(self.url and getattr(self, "_ngrok_listener", None))
            return {
                "running": running,
                "url": self.url if running else None,
                "provider": self.active_provider,
                "pid": None,
                "started_at": self.started_at if running else None,
                "restarts": self._restarts,
                "log_path": None,
            }
        proc = self.pm.get(self._proc_name())
        running = bool(proc and proc.is_running())
        return {
            "running": running,
            "url": self.url if running else None,
            "provider": self.active_provider,
            "pid": proc.proc.pid if running and proc.proc else None,
            "started_at": self.started_at if running else None,
            "restarts": self._restarts,
            "log_path": str(self.log_dir / self._proc_name()) if running else None,
        }


def _URL_RE_SEARCH(line: str) -> str | None:  # kept for backwards compat
    m = _URL_RE.search(line)
    return m.group(0) if m else None
