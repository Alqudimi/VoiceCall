"""FastAPI application factory — wires the full service graph.

Composition root: the ONLY place concrete implementations are chosen.
Everything downstream depends on interfaces (see core/interfaces.py).
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from rvc_platform import __version__
from rvc_platform.api.routes import (
    auth as auth_routes,
    conversion,
    huggingface,
    model_hub,
    models,
    optimizer,
    realtime,
    system,
    training,
    tunnel,
    vcforge,
    vcforge_ws,
)
from rvc_platform.application.conversion_service import ConversionService
from rvc_platform.application.hf_model_service import HuggingFaceModelService
from rvc_platform.application.hf_unit import HFUnit
from rvc_platform.application.metrics import MetricsCollector
from rvc_platform.application.model_hub_service import ModelHubService
from rvc_platform.application.model_service import ModelService
from rvc_platform.application.realtime_service import RealtimeService
from rvc_platform.application.system_service import SystemService
from rvc_platform.application.tunnel_service import TunnelService
from rvc_platform.application.training_service import TrainingService
from rvc_platform.application.vcforge_service import VCForgeService
from rvc_platform.engine.rvc.inference import RVCInferenceEngine
from rvc_platform.optimizer.service import OptimizerService
from rvc_platform.infrastructure.audio.pipeline import AudioProcessingEngine
from rvc_platform.infrastructure.config.loader import get_config
from rvc_platform.infrastructure.logging.setup import setup_logging
from rvc_platform.infrastructure.paths import get_paths
from rvc_platform.infrastructure.persistence.model_repository import ModelRepository
from rvc_platform.infrastructure.persistence.voiceprint_repository import VoiceprintRepository
from rvc_platform.infrastructure.processes.manager import ProcessManager
from rvc_platform.infrastructure.security.auth import SessionAuth, TokenAuth
from rvc_platform.utils.device import select_device

logger = logging.getLogger(__name__)


class _AuthGuardMiddleware:
    """Pure ASGI guard for /api/* routes — session cookie OR token.

    Deliberately NOT ``@app.middleware("http")`` (BaseHTTPMiddleware): a
    function middleware replays the inner app's response body and, combined
    with certain responses, corrupts keep-alive framing — reproduced live as
    ``RuntimeError: Response content longer than Content-Length``. A pure
    ASGI middleware short-circuits with a single, correctly framed response
    and never touches successful response bodies.

    ONE credential — the access token — two transports:
    * **``vc_session`` cookie** — set by ``POST /api/auth/login`` when the
      browser pastes the token (once). The cookie is bound to the client
      fingerprint AND to a hash of the current token, so rotating the
      token immediately invalidates every panel session.
    * **Token itself** — for access from OUTSIDE the panel: scripts, CI,
      tunnels. ``Authorization: Bearer <token>`` header, plus a
      ``?token=<token>`` query fallback for browser primitives that cannot
      set headers (``EventSource`` SSE, ``<audio>``, ``<img>``), limited to
      GET/HEAD. The realtime WebSocket uses the same pattern (close 4401).

    ``/api/auth/*`` and ``/api/health`` are always public (login itself
    cannot require being logged in).
    """

    def __init__(self, app, auth) -> None:
        self.app = app
        self.auth = auth  # TokenAuth — mutable (enabled can be toggled at runtime)

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "http":
            path = scope.get("path", "")
            public = (
                path.startswith("/api/auth")
                or path.startswith("/api/health")
            )
            if (
                path.startswith("/api")
                and not public
                and self.auth.enabled
            ):
                # 1) session cookie (panel login) — HMAC bound to the
                #    client fingerprint AND the current token binder
                cookie_value = None
                for key, value in scope.get("headers", []):
                    if key == b"cookie":
                        for part in value.decode("latin-1").split(";"):
                            k, _, v = part.strip().partition("=")
                            if k == "vc_session":
                                cookie_value = v
                        break
                if cookie_value and self.auth.sessions.check_raw(
                        scope, cookie_value, binder=self.auth.token_binder()):
                    await self.app(scope, receive, send)
                    return

                # 2) bearer header / ?token= (external access)
                auth_header = None
                for key, value in scope.get("headers", []):
                    if key == b"authorization":
                        auth_header = value.decode("latin-1")
                        break
                if not self.auth.check_header(auth_header):
                    # query-string fallback (?token=…) for GET/HEAD browser
                    # primitives (EventSource / <audio> / <img>) — same
                    # constant-time comparison the WebSocket route uses.
                    allowed = False
                    if scope.get("method", "GET") in ("GET", "HEAD"):
                        qs = scope.get("query_string", b"").decode("latin-1")
                        for pair in qs.split("&"):
                            if pair.startswith("token="):
                                import urllib.parse

                                candidate = urllib.parse.unquote(pair[6:])
                                allowed = self.auth.check_token(candidate)
                                break
                    if not allowed:
                        response = JSONResponse(
                            {"detail": "unauthorized — log in from the panel or use a bearer token"},
                            status_code=401,
                        )
                        await response(scope, receive, send)
                        return
        await self.app(scope, receive, send)


def _load_or_create_session_key(logs_dir: Path) -> str:
    """A stable session-signing key, persisted in logs/session.key.

    Independent from the bearer token on purpose: rotating the API token
    (or enabling it when a tunnel opens) must not log everyone out of the
    panel mid-session.
    """
    key_file = logs_dir / "session.key"
    try:
        existing = key_file.read_text(encoding="utf-8").strip()
        if existing:
            return existing
    except FileNotFoundError:
        pass
    import secrets as _secrets

    key = _secrets.token_urlsafe(32)
    logs_dir.mkdir(parents=True, exist_ok=True)
    key_file.write_text(key, encoding="utf-8")
    return key


def create_app() -> FastAPI:
    setup_logging()
    config = get_config()
    paths = get_paths().ensure()

    # the app may be launched on a custom uvicorn --port; the tunnel must
    # point at the REAL server port, not the config default (RVC_SERVER_PORT
    # wins because uvicorn reads the same env through config when unset)
    actual_port = int(os.environ.get("RVC_TUNNEL_TARGET_PORT",
                                     os.environ.get("RVC_SERVER_PORT",
                                                    config.server.port)))

    # ---- device & engines ----
    device_index = None
    if config.engine.device.startswith("cuda"):
        device_index = int(config.engine.device.split(":")[1])
    profile = select_device(device_index) if config.engine.device != "cpu" else select_device(None)
    profile_is_half = False
    if config.engine.precision == "fp16" and profile.device.startswith("cuda"):
        profile_is_half = True
    from rvc_platform.utils.device import DeviceProfile

    profile = DeviceProfile(
        device=profile.device, is_half=profile_is_half,
        gpu_name=profile.gpu_name, gpu_memory_gb=profile.gpu_memory_gb, sm=profile.sm,
    )
    logger.info("engine device=%s fp16=%s", profile.device, profile.is_half)

    audio_engine = AudioProcessingEngine()
    inference_engine = RVCInferenceEngine(profile, audio_engine)

    repository = ModelRepository(paths.models)
    voiceprint_repository = VoiceprintRepository(paths.data)
    model_service = ModelService(repository, inference_engine,
                                 max_upload_mb=config.server.max_upload_mb)
    # env-driven HuggingFace default voice model (eng7mi/Iraqi-v3 by default):
    # downloads on first boot and becomes the engine's default loaded model.
    hf_model_service = HuggingFaceModelService(model_service, repository)
    # HuggingFace unit (v2.1): inventory + cards + push/pull + environment
    # adapters for the whole project — shares the local model repository.
    hf_unit = HFUnit(repository=repository)
    # VCClient Forge unit (v2.2): installs the w-okada fork realtime server,
    # wires a user-space PipeWire for it, imports the HF voice model into
    # its ONNX catalog and manages its lifecycle — all env-var driven.
    vcforge_service = VCForgeService()
    model_hub_service = ModelHubService(
        model_service, repository, vcforge_service=vcforge_service,
    )
    conversion_service = ConversionService(
        inference_engine, audio_engine, config.conversion,
        engine_cfg=config.engine,               # f0_method default knob
        max_upload_mb=config.server.max_upload_mb,
    )

    process_manager = ProcessManager(paths.logs / "processes")
    training_service = TrainingService(process_manager)

    # ULTIMATE AI VOICE OPTIMIZER — shares the inference engine (same loaded
    # model, no reloads) and the models service (load/unload lifecycle).
    optimizer_service = OptimizerService(
        inference_engine, model_service, config.optimizer)

    realtime_service = RealtimeService(profile, repository)
    tunnel_service = TunnelService(
        process_manager, actual_port, retries=config.tunnel.retries,
        start_timeout_s=config.tunnel.start_timeout_s,
        binary=config.tunnel.binary,            # tunnel.binary knob
        provider=config.tunnel.provider,       # auto|cloudflare|ngrok (env RVC_TUNNEL_PROVIDER)
        ngrok_token=config.tunnel.ngrok_token,  # ngrok authtoken (env NGROK_TOKEN wins)
        verify_timeout_s=config.tunnel.verify_timeout_s,
        watchdog_interval_s=config.tunnel.watchdog_interval_s,
        restart_limit=config.tunnel.restart_limit,
        verify_limit=config.tunnel.verify_limit,
    )

    system_service = SystemService(
        inference_engine, profile, training_service, realtime_service, tunnel_service
    )

    # time-series metrics (live monitor / analytics) — samples on a daemon
    # thread and publishes every sample on the global event bus so the SSE
    # stream (/api/events) pushes them to connected dashboards.
    from rvc_platform.core.events import global_bus

    metrics_collector = MetricsCollector(
        system_service,
        engine=inference_engine,
        realtime=realtime_service,
        training=training_service,
        sample_s=5.0,
        retention_s=24 * 3600,
        on_sample=lambda sample: global_bus().publish("system.metrics", sample),
    )

    token = config.server.effective_token(paths.logs / "auth.token") if config.server.auth_enabled else config.server.auth_token
    # panel sessions: paste the token once on /login → cookie (14 days,
    # bound to the current token — rotation kills every cookie);
    # the same token doubles as the Bearer/?token= credential for
    # external/programmatic access.
    sessions = SessionAuth(secret=_load_or_create_session_key(paths.logs))
    auth = TokenAuth(token, enabled=config.server.auth_enabled, sessions=sessions)
    if config.server.auth_enabled and config.server.auth_token == "":
        logger.warning("auth enabled with auto-generated token — see logs/auth.token")
    if config.server.auth_enabled:
        logger.info("panel auth: token-based — paste the token from "
                    "logs/auth.token (or the Colab console box) on /login")

    def enable_auth_for_tunnel() -> None:
        if not auth._token:
            auth.rotate_token(config.server.effective_token(paths.logs / "auth.token"))
        if not auth.enabled:
            auth.enabled = True
            logger.warning("tunnel active: API authentication is now REQUIRED")

    tunnel_service.auth_enabler = enable_auth_for_tunnel

    app = FastAPI(title="Iraqi Voice Studio", version=__version__, docs_url="/api/docs")
    # auth first, CORS second → CORS becomes the OUTERMOST layer: preflight
    # OPTIONS requests are answered by CORS directly, and 401s from the guard
    # still carry CORS headers for cross-origin API clients.
    app.add_middleware(_AuthGuardMiddleware, auth=auth)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.server.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    state = {
        "config": config,
        "paths": paths,
        "profile": profile,
        "engine": inference_engine,
        "audio": audio_engine,
        "models": model_service,
        "huggingface": hf_model_service,
        "hf_unit": hf_unit,
        "vcforge": vcforge_service,
        "model_hub": model_hub_service,
        "conversion": conversion_service,
        "training": training_service,
        "optimizer": optimizer_service,
        "realtime": realtime_service,
        "voiceprints": voiceprint_repository,
        "tunnel": tunnel_service,
        "processes": process_manager,
        "system": system_service,
        "auth": auth,
        "metrics": metrics_collector,
    }
    app.state.services = state

    # ---- auth guard ----
    # Enforced by _AuthGuardMiddleware above (pure ASGI). Semantics kept
    # identical to the previously tested behaviour: every /api/* route except
    # /api/health requires a valid bearer token whenever auth is enabled.

    # ---- uniform error envelope for unhandled failures ----
    # per-route errors raise HTTPException already; anything that slips past
    # is caught here so clients always get JSON (never an HTML 500 page).
    @app.exception_handler(Exception)
    async def unhandled_exception(request: Request, exc: Exception):
        logger.exception("unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            {"detail": f"internal error: {exc.__class__.__name__}",
             "path": request.url.path},
            status_code=500,
        )

    app.include_router(system.router)
    app.include_router(auth_routes.router)
    app.include_router(huggingface.router)
    app.include_router(models.router)
    app.include_router(model_hub.router)
    app.include_router(conversion.router)
    app.include_router(training.router)
    app.include_router(optimizer.router)
    app.include_router(realtime.router)
    app.include_router(tunnel.router)
    app.include_router(vcforge.router)
    app.include_router(vcforge_ws.router)

    # ---- static web UI (multi-page dashboard) ----
    web_dir = Path(__file__).resolve().parent.parent / "web"
    if web_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

        # صفحات لوحة التحكم متعددة الصفحات — روابط نظيفة بلا امتداد.
        # تُسجَّل بعد كل مسارات /api وم Mount الـ static فلا تتعارض معها.
        dashboard_pages = frozenset({
            "login",
            "dashboard", "analytics", "monitor", "models", "modelhub", "evaluate",
            "convert", "batch", "history", "realtime", "optimizer",
            "sessions", "training", "hf", "settings", "guide",
            "vcforge", "forgestream",
        })

        @app.get("/", include_in_schema=False)
        async def index() -> FileResponse:
            return FileResponse(web_dir / "dashboard.html")

        @app.get("/favicon.ico", include_in_schema=False)
        async def favicon() -> Response:
            # 204 MUST be bodyless — a JSONResponse would emit stray body bytes
            # and poison HTTP/1.1 keep-alive framing (reproduced live: the next
            # request on the same connection dies with "Response content
            # longer than Content-Length").
            return Response(status_code=204)

        @app.get("/{page}", include_in_schema=False)
        async def dashboard_page(page: str) -> FileResponse:
            target = web_dir / f"{page}.html"
            if page in dashboard_pages and target.is_file():
                return FileResponse(target)
            raise HTTPException(status_code=404, detail="page not found")

    @app.on_event("startup")
    async def on_startup() -> None:
        # live system metrics for the monitor view (daemon; degrades safely)
        try:
            metrics_collector.start()
        except Exception:
            logger.exception("metrics collector failed to start")
        # default voice model: download-if-missing + auto-load into the engine
        # (all failures degrade to a status the UI renders — never crash boot)
        try:
            hf_model_service.ensure_default()
        except Exception:
            logger.exception("HuggingFace default-model bootstrap failed")
        # VCClient Forge unit: purely passive at boot (status only) — the
        # full setup (clone/uv sync/PipeWire/model import/server) is an
        # explicit user action via /api/vcforge/setup or the CLI, never an
        # automatic heavyweight download on every dashboard start.
        try:
            vcforge_service.ensure_ready()
        except Exception:
            logger.exception("VCForge status probe failed at boot")
        # preload default f0 model + HuBERT + FAISS once into persistent realtime memory
        try:
            preferred = hf_model_service.cfg.local_name if hf_model_service.model_present() else None
            if realtime_service.prewarm_default(preferred, shared_hubert=inference_engine._hubert):
                inference_engine.share_hubert(realtime_service._shared_hubert)
        except Exception:
            logger.exception("realtime startup preload failed")

    @app.on_event("shutdown")
    async def on_shutdown() -> None:
        try:
            metrics_collector.stop()
        except Exception:
            pass
        try:
            tunnel_service.stop()
        except Exception:
            logger.exception("tunnel stop failed on shutdown")
        try:
            process_manager.stop_all()
        except Exception:
            logger.exception("process cleanup failed on shutdown")
        try:
            # the optimizer thread is a daemon and always checkpoint-safe
            # (state.json is written after every trial); an explicit nudge
            # still lets the current trial finish recording on best effort.
            optimizer_service.cancel()
        except Exception:
            logger.exception("optimizer cancel on shutdown failed")
        inference_engine.unload()

    return app
