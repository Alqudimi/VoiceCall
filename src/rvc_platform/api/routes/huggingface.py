"""HuggingFace Unit routes — وحدة إعداد ورفع ومزامنة أصول المشروع.

Dashboard v2.1 additions (all additive, under their own prefix):

    GET  /api/hf/unit/status         — حالة الوحدة (توكن، بيئة مكتشفة، مهام)
    GET  /api/hf/unit/assets         — جرد الأصول المحلية بالفئات الخمس
    POST /api/hf/unit/assets/scan    — إعادة فحص كامل
    GET  /api/hf/unit/adapters       — ملخص بيئات التشغيل الخمس
    GET  /api/hf/unit/adapters/{env} — دليل بيئة كامل بالأوامر المُعرَّضة
    POST /api/hf/unit/verify         — فحص التوكن عبر whoami (لا يُظهر التوكن)
    POST /api/hf/unit/cards          — توليد بطاقة (نموذج/بيانات/مشروع)
    POST /api/hf/unit/push           — رفع أهداف إلى مستودع (أو محاكاة dry-run)
    POST /api/hf/unit/pull           — مزامنة أهداف من مستودع إلى البيئة
    GET  /api/hf/unit/jobs           — آخر المهام وتقدمها
    GET  /api/hf/unit/remote         — عرض ملفات مستودع بعيد
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from rvc_platform.application import hf_envs

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/hf/unit", tags=["huggingface-unit"])


def _unit(request: Request):
    unit = request.app.state.services.get("hf_unit")
    if unit is None:
        raise HTTPException(status_code=503, detail="وحدة HuggingFace غير مهيأة على هذا الخادم")
    return unit


# ---------------------------------------------------------------- schemas
class CardRequest(BaseModel):
    kind: str = Field(..., description="model | dataset | repo")
    name: str = Field("", description="اسم النموذج أو مجموعة البيانات")


class PushRequest(BaseModel):
    repo_id: str
    targets: list[str] | str | None = None
    private: bool = True
    dry_run: bool = False
    checksums: bool = False
    separate_dataset_repo: bool = True


class PullRequest(BaseModel):
    repo_id: str
    targets: list[str] | str | None = None
    env: str | None = None
    dest: str | None = None


# ---------------------------------------------------------------- status
@router.get("/status")
def unit_status(request: Request):
    return _unit(request).status()


@router.get("/assets")
def unit_assets(request: Request):
    unit = _unit(request)
    return unit._last_scan or unit.scan_assets()


@router.post("/assets/scan")
def unit_rescan(request: Request):
    return _unit(request).scan_assets()


@router.get("/jobs")
def unit_jobs(request: Request):
    return {"jobs": _unit(request).jobs()}


# ---------------------------------------------------------------- adapters
@router.get("/adapters")
def unit_adapters(request: Request):
    detected = _unit(request).status()["detected_env"]
    return {"detected": detected, "adapters": hf_envs.adapters_summary(detected)}


@router.get("/adapters/{env_id}")
def unit_adapter_guide(env_id: str, request: Request, repo_id: str = ""):
    unit = _unit(request)
    repo = repo_id.strip() or unit.status().get("default_repo") or "<user>/<repo>"
    try:
        return hf_envs.render_guide(env_id, repo)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# ---------------------------------------------------------------- token
@router.post("/verify")
def unit_verify(request: Request):
    return _unit(request).verify_token()


# ---------------------------------------------------------------- cards
@router.post("/cards")
def unit_cards(body: CardRequest, request: Request):
    unit = _unit(request)
    kind = (body.kind or "").strip().lower()
    try:
        if kind == "model":
            return {"kind": "model", "name": body.name, "text": unit.build_model_card(body.name)}
        if kind == "dataset":
            return {"kind": "dataset", "name": body.name, "text": unit.build_dataset_card(body.name)}
        if kind == "repo":
            return {"kind": "repo", "name": "README.md", "text": unit.build_repo_readme()}
        raise HTTPException(
            status_code=422,
            detail="نوع البطاقة يجب أن يكون model أو dataset أو repo",
        )
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# ---------------------------------------------------------------- push
@router.post("/push")
def unit_push(body: PushRequest, request: Request):
    unit = _unit(request)
    try:
        result = unit.start_push(
            body.repo_id, body.targets,
            private=body.private, dry_run=body.dry_run,
            checksums=body.checksums,
            separate_dataset_repo=body.separate_dataset_repo,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        return JSONResponse({"detail": str(exc), "started": False}, status_code=400)
    if not result.get("started"):
        return JSONResponse(result, status_code=202)
    return result


# ---------------------------------------------------------------- pull
@router.post("/pull")
def unit_pull(body: PullRequest, request: Request):
    unit = _unit(request)
    try:
        result = unit.start_pull(
            body.repo_id, body.targets, env=body.env, dest=body.dest,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        return JSONResponse({"detail": str(exc), "started": False}, status_code=400)
    if not result.get("started"):
        return JSONResponse(result, status_code=202)
    return result


# ---------------------------------------------------------------- remote
@router.get("/remote")
def unit_remote(request: Request, repo_id: str, repo_type: str = "model"):
    unit = _unit(request)
    try:
        return unit.list_remote(repo_id, repo_type=repo_type)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        return JSONResponse({"detail": str(exc)}, status_code=400)
