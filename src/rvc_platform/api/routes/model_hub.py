"""Model Hub routes — تصفح وتنزيل وتركيب ودمج النماذج من مستودعات الحساب أو العامة.

Endpoints:
    GET  /api/model-hub/status         — حالة الوحدة، الحسابات، Forge، والمهام
    POST /api/model-hub/accounts       — التحقق من حسابات HuggingFace و GitHub
    POST /api/model-hub/repos          — استعراض مستودعات الحساب أو البحث في المستودعات العامة
    POST /api/model-hub/inspect        — فحص ملفات وحزم النماذج داخل مستودع
    POST /api/model-hub/install        — بدء مهمة تنزيل + تركيب + دمج مع النظام و Forge
    POST /api/model-hub/integrate      — دمج نموذج محلي مثبت مع النظام والبث اللحظي و Forge
    GET  /api/model-hub/jobs           — سجل المهام
    GET  /api/model-hub/jobs/{job_id}  — حالة مهمة محددة
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from rvc_platform.core.errors import ModelNotFoundError

router = APIRouter(prefix="/api/model-hub", tags=["model-hub"])


def _hub(request: Request):
    hub = request.app.state.services.get("model_hub")
    if hub is None:
        raise HTTPException(status_code=503, detail="خدمة متجر وتنزيل النماذج غير مهيأة")
    return hub


class AccountsRequest(BaseModel):
    hf_token: str | None = None
    github_token: str | None = None


class ReposQueryRequest(BaseModel):
    source: str = Field("hf_public", description="hf_account | hf_public | github_account | github_public")
    query: str = ""
    limit: int = 25
    hf_token: str | None = None
    github_token: str | None = None


class InspectRepoRequest(BaseModel):
    provider: str = Field(..., description="huggingface | github")
    repo_id: str
    repo_type: str = "model"
    hf_token: str | None = None
    github_token: str | None = None


class InstallModelRequest(BaseModel):
    model_url: str
    index_url: str | None = None
    model_name: str = ""
    provider: str = "url"
    repo_id: str = ""
    token: str | None = None
    activate_system: bool = True
    integrate_forge: bool = True
    activate_forge: bool = True
    ensure_assets: bool = True


class IntegrateExistingRequest(BaseModel):
    model_name: str
    activate_system: bool = True
    integrate_forge: bool = True
    activate_forge: bool = True


@router.get("/status")
def hub_status(request: Request):
    return _hub(request).status()


@router.post("/accounts")
def hub_accounts(body: AccountsRequest, request: Request):
    return _hub(request).account_status(hf_token=body.hf_token, github_token=body.github_token)


@router.post("/repos")
def hub_repos(body: ReposQueryRequest, request: Request):
    try:
        return _hub(request).list_repos(
            body.source,
            query=body.query,
            limit=body.limit,
            hf_token=body.hf_token,
            github_token=body.github_token,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"ok": False, "repos": [], "error": str(exc)}, status_code=400)


@router.post("/inspect")
def hub_inspect(body: InspectRepoRequest, request: Request):
    try:
        return _hub(request).inspect_repo(
            body.provider,
            body.repo_id,
            repo_type=body.repo_type,
            hf_token=body.hf_token,
            github_token=body.github_token,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"ok": False, "bundles": [], "files": [], "error": str(exc)}, status_code=400)


@router.post("/install")
def hub_install(body: InstallModelRequest, request: Request):
    try:
        res = _hub(request).start_install(
            model_url=body.model_url,
            index_url=body.index_url,
            model_name=body.model_name,
            provider=body.provider,
            repo_id=body.repo_id,
            token=body.token,
            activate_system=body.activate_system,
            integrate_forge=body.integrate_forge,
            activate_forge=body.activate_forge,
            ensure_assets=body.ensure_assets,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not res.get("started"):
        return JSONResponse(res, status_code=202)
    return res


@router.post("/integrate")
def hub_integrate(body: IntegrateExistingRequest, request: Request):
    try:
        res = _hub(request).start_integrate_existing(
            body.model_name,
            activate_system=body.activate_system,
            integrate_forge=body.integrate_forge,
            activate_forge=body.activate_forge,
        )
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if not res.get("started"):
        return JSONResponse(res, status_code=202)
    return res


@router.get("/jobs")
def hub_jobs(request: Request):
    hub = _hub(request)
    return {"active_job": hub.active_job(), "jobs": hub.jobs()}


@router.get("/jobs/{job_id}")
def hub_job_detail(job_id: str, request: Request):
    job = _hub(request).get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="المهمة غير موجودة")
    return job
