"""System / assets / events routes.

Dashboard v2 additions (additive — no existing route changed):

    GET  /api/events                 — SSE live stream (system / training /
                                       optimizer / hf / assets / tunnel /
                                       metrics push; token via ?token=)
    GET  /api/system/metrics         — time-series metrics for the monitor
                                       (?window_s=3600, ?stats=1)
    GET  /api/system/config          — sanitized effective configuration
    GET  /api/auth/whoami            — token verification for the settings view
"""
from __future__ import annotations

import asyncio
import json
import time

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from rvc_platform.api.schemas import SimpleStatus
from rvc_platform.core.events import global_bus
from rvc_platform import __version__ as _APP_VERSION

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/system")
def system_status(request: Request):
    services = request.app.state.services
    return services["system"].status().to_dict()


@router.get("/system/detect")
def system_detect(request: Request):
    services = request.app.state.services
    return services["system"]._system_profile().summary


@router.get("/health")
def health():
    return SimpleStatus(ok=True, detail="Iraqi Voice Studio API is alive")


@router.get("/assets")
def assets(request: Request):
    from rvc_platform.application.downloads import asset_status

    return asset_status()


@router.post("/assets/download")
def assets_download(request: Request):
    """Fetch missing pretrained assets in the background."""
    import threading

    from rvc_platform.application.downloads import download_assets

    state = request.app.state.services

    if state.get("download_thread") and state["download_thread"].is_alive():
        return JSONResponse({"started": False, "message": "download already running"}, 202)

    def _run() -> None:
        try:
            download_assets(progress=lambda name, frac: None)
        except Exception:
            import logging

            logging.getLogger(__name__).exception("asset download failed")

    thread = threading.Thread(target=_run, name="asset-download", daemon=True)
    state["download_thread"] = thread
    thread.start()
    return {"started": True, "message": "downloading in background; poll /api/assets"}


@router.get("/logs")
def logs(request: Request, lines: int = 200):
    from rvc_platform.infrastructure.paths import get_paths

    log_file = get_paths().logs / "platform.log"
    if not log_file.is_file():
        return {"lines": []}
    return {"lines": log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]}


# --------------------------------------------------------------------------
# Dashboard v2: auth verification
# --------------------------------------------------------------------------
@router.get("/auth/whoami")
def whoami(request: Request):
    """Token verification for the settings view — reports whether the caller
    is authenticated and whether auth is enforced at all."""
    services = request.app.state.services
    auth = services.get("auth")
    enabled = bool(auth and auth.enabled)
    if not enabled:
        return {"auth_enabled": False, "authenticated": True, "mode": "open"}
    # the request only reaches here when the guard accepted the token
    return {"auth_enabled": True, "authenticated": True, "mode": "token"}


# --------------------------------------------------------------------------
# Dashboard v2: time-series metrics (live monitor / analytics)
# --------------------------------------------------------------------------
@router.get("/system/metrics")
def system_metrics(request: Request, window_s: float = 3600, stats: int = 0):
    collector = request.app.state.services.get("metrics")
    if collector is None:
        return {"samples": [], "collector": "unavailable"}
    if stats:
        return {"stats": collector.stats(), "latest": collector.latest()}
    window_s = max(60.0, min(float(window_s), 24 * 3600))
    return {"window_s": window_s, "samples": collector.series(window_s)}


# --------------------------------------------------------------------------
# Dashboard v2: sanitized effective configuration
# --------------------------------------------------------------------------
_SECRET_KEYS = {"token", "auth_token", "password", "secret", "api_key"}


def _sanitize(obj):
    """Deep-copy config with every secret-ish value replaced by a flag."""
    if isinstance(obj, dict):
        out = {}
        for key, value in obj.items():
            if any(s in str(key).lower() for s in _SECRET_KEYS):
                out[key] = "<set>" if value else ""
            else:
                out[key] = _sanitize(value)
        return out
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    return obj


@router.get("/system/config")
def effective_config(request: Request):
    """Effective (layered) configuration with secrets redacted — powers the
    config viewer in the settings view. Read-only by design."""
    config = request.app.state.services["config"]
    try:
        data = config.model_dump(mode="json")
    except Exception:
        # non-pydantic config objects (defensive): best-effort shallow dump
        data = {
            name: getattr(config, name)
            for name in dir(config)
            if not name.startswith("_") and not callable(getattr(config, name))
        }
    return {"config": _sanitize(data), "generated_at": time.time()}


# --------------------------------------------------------------------------
# Dashboard v2: SSE live stream — ONE connection replaces 5+ pollers
# --------------------------------------------------------------------------
_HEARTBEAT_S = 15.0


def _snapshot_tasks(services):
    """(event_name, period_s, active_check, fetch) tuples — each stream only
    runs while its condition holds (or always, for the cheap ones)."""
    system = services["system"]
    training = services.get("training")
    optimizer = services.get("optimizer")
    hf = services.get("huggingface")
    tunnel = services.get("tunnel")
    metrics = services.get("metrics")

    def _fetch(fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception:
            return None

    tasks = [
        ("system", 2.0, None, lambda: _fetch(lambda: system.status().to_dict())),
        ("training", 3.0,
         lambda: bool(training) and _fetch(lambda: training.status().state) not in (None, "idle"),
         lambda: _fetch(lambda: training.status().to_dict()) if training else None),
        ("optimizer", 2.0,
         lambda: bool(optimizer) and bool(_fetch(optimizer.status).get("running")),
         lambda: _fetch(optimizer.status) if optimizer else None),
        ("hf", 2.5,
         lambda: bool(hf) and _fetch(lambda: hf.status().get("download", {}).get("state")) == "downloading",
         lambda: _fetch(hf.status) if hf else None),
        ("assets", 5.0, None, lambda: _fetch(_assets_snapshot)),
        ("tunnel", 8.0, None, lambda: _fetch(tunnel.status) if tunnel else None),
        ("metrics", 5.0, None, lambda: metrics.latest() if metrics else None),
    ]
    return tasks


def _assets_snapshot():
    from rvc_platform.application.downloads import asset_status

    return asset_status()


@router.get("/events")
async def sse_events(request: Request):
    """Server-Sent Events stream for the dashboard.

    Pushes named events the SPA bridges onto its client-side bus:
    ``system``, ``training``, ``optimizer``, ``hf``, ``assets``, ``tunnel``,
    ``metrics`` plus real ``system.metrics`` bus events from the collector.
    Slow streams diff their payloads and only emit on change; fast streams
    (system / training while running) push on their own cadence.

    Auth: ``?token=`` (EventSource cannot set headers) — accepted by the
    ASGI guard for GET requests, constant-time compared.
    """
    services = request.app.state.services
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue(maxsize=512)

    def _on_bus_event(evt) -> None:
        def _put() -> None:
            try:
                queue.put_nowait(evt)
            except asyncio.QueueFull:
                pass  # slow consumer: drop the oldest rather than block publishers

        try:
            loop.call_soon_threadsafe(_put)
        except RuntimeError:
            pass  # loop closed during shutdown

    unsub = global_bus().subscribe("*", _on_bus_event)

    async def gen():
        tasks = _snapshot_tasks(services)
        last_payload: dict[str, str] = {}
        next_due: dict[str, float] = {}
        last_heartbeat = 0.0
        try:
            hello = {
                "type": "hello",
                "version": _APP_VERSION,
                "ts": time.time(),
                "events": [name for name, _, _, _ in tasks],
            }
            yield f"event: hello\ndata: {json.dumps(hello, ensure_ascii=False, default=str)}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                now = time.time()
                # 1) drain queued real bus events (metrics collector, future publishers)
                try:
                    while True:
                        evt = queue.get_nowait()
                        payload = json.dumps(
                            {"topic": evt.topic, "ts": evt.ts, "payload": evt.payload},
                            ensure_ascii=False, default=str)
                        yield f"event: {evt.topic}\ndata: {payload}\n\n"
                except asyncio.QueueEmpty:
                    pass
                # 2) periodic snapshots (diff-suppressed for slow streams)
                for name, period, active, fetch in tasks:
                    if now < next_due.get(name, 0):
                        continue
                    next_due[name] = now + period
                    if active is not None and not active():
                        continue
                    data = fetch()
                    if data is None:
                        continue
                    if period >= 5.0:  # slow stream: emit only on change
                        serialized = json.dumps(data, sort_keys=True, default=str)
                        if last_payload.get(name) == serialized:
                            continue
                        last_payload[name] = serialized
                    yield f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"
                # 3) heartbeat keeps proxies from closing the connection
                if now - last_heartbeat >= _HEARTBEAT_S:
                    last_heartbeat = now
                    yield ": keepalive\n\n"
                await asyncio.sleep(0.5)
        finally:
            unsub()

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # disable nginx proxy buffering
        },
    )
