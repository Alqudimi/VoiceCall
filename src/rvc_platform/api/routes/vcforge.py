"""VCClient Forge Unit routes — وحدة تكامل خادم VCClient Forge.

All additive, under their own prefix (mirrors the hf/unit pattern):

    GET  /api/vcforge/status        — حالة الوحدة (خادم Forge + PipeWire + نموذج)
    POST /api/vcforge/setup         — المسار الكامل: clone → uv sync → PipeWire → نموذج → خادم
    POST /api/vcforge/pipewire      — تثبيت/تشغيل PipeWire فقط (user-space)
    POST /api/vcforge/server/start  — تشغيل خادم Forge فقط (بعد التثبيت)
    POST /api/vcforge/server/stop   — إيقاف خادم Forge
    POST /api/vcforge/model/import   — استيراد النموذج إلى كتالوج Forge (تحويل ONNX)
    GET  /api/vcforge/verify        — فحص فعلي لكل نقاط REST الخاصة بـ Forge
    GET  /api/vcforge/api           — وكيل للوصول إلى API الخادم من نفس الأصل
"""
from __future__ import annotations

import logging

import httpx
from fastapi import APIRouter, HTTPException, Request, Response

from rvc_platform.application.vcforge_service import (
    VCForgeService,
    forge_base_url,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/vcforge", tags=["vcforge-unit"])


def _unit(request: Request) -> VCForgeService:
    unit = request.app.state.services.get("vcforge")
    if unit is None:
        raise HTTPException(status_code=503, detail="وحدة VCClient Forge غير مهيأة على هذا الخادم")
    return unit


# ---------------------------------------------------------------- status
@router.get("/status")
def forge_status(request: Request):
    return _unit(request).status()


# ---------------------------------------------------------------- setup
@router.post("/setup")
def forge_setup(request: Request):
    return _unit(request).start()


# ---------------------------------------------------------------- pipewire
@router.post("/pipewire")
def forge_pipewire(request: Request):
    unit = _unit(request)
    try:
        from rvc_platform.application.vcforge_service import install_pipewire

        status = install_pipewire()
        return {"ok": True, "pipewire": status}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)[:400]) from exc


# ---------------------------------------------------------------- server
@router.post("/server/start")
def forge_server_start(request: Request):
    unit = _unit(request)
    if not unit.installed():
        raise HTTPException(status_code=409, detail="Forge غير مثبت — نفّذ /api/vcforge/setup أولاً")
    if unit._server_running():
        return {"started": False, "message": "server already running",
                "base_url": forge_base_url()}
    # run the launch path synchronously enough for API semantics:
    # reuse pipeline worker which is idempotent per-step
    resp = unit.start()
    return resp


@router.post("/server/stop")
def forge_server_stop(request: Request):
    unit = _unit(request)
    return unit.stop()


# ---------------------------------------------------------------- model
@router.post("/model/import")
def forge_model_import(request: Request):
    unit = _unit(request)
    if not unit._server_running():
        raise HTTPException(status_code=409,
                            detail="خادم Forge غير مشغّل — شغّله أولاً")
    try:
        unit._download_model()
        unit._import_model()
        return {"ok": True, "model": unit.status()["model"]}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)[:400]) from exc


# ---------------------------------------------------------------- verify
@router.get("/verify")
def forge_verify(request: Request):
    unit = _unit(request)
    return unit.verify_api()


# ---------------------------------------------------------------- proxy
@router.api_route("/api/{rest:path}", methods=["GET", "POST", "PUT", "DELETE"])
def forge_api_proxy(request: Request, rest: str = ""):
    """Thin read/write proxy to the Forge REST API (single-origin UI).

    `rest` is the sub-path AFTER /api/vcforge/api — e.g. the request
    `/api/vcforge/api/api/session` is forwarded to Forge `/api/session`.
    Query string and body are forwarded as-is.
    """
    unit = _unit(request)
    if not unit._server_running():
        raise HTTPException(status_code=502, detail="خادم Forge غير مشغّل")
    url = forge_base_url() + "/" + rest
    if request.url.query:
        url += "?" + request.url.query
    body = request.stream
    headers = {k: v for k, v in request.headers.items()
               if k.lower() not in ("host", "content-length", "connection")}
    upstream = httpx.Client(timeout=60.0)
    try:
        req = upstream.build_request(request.method, url,
                                     headers=headers,
                                     content=body if request.method in
                                     ("POST", "PUT", "DELETE") else None)
        resp = upstream.send(req)
        passthrough = {k: v for k, v in resp.headers.items()
                       if k.lower() not in ("content-length", "transfer-encoding",
                                            "connection")}
        return Response(content=resp.content, status_code=resp.status_code,
                        headers=passthrough, media_type=resp.headers.get("content-type"))
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"proxy error: {exc}") from exc
