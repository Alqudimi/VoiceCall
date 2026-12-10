"""Model Hub service: browse/search account & public repositories (HuggingFace & GitHub)
plus direct URLs, download voice models with byte-level live progress, register them
into the platform repository, load into the engine/Realtime pipeline, and import them
into VCClient Forge for Forge Realtime streaming.
"""
from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.parse
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from rvc_platform.application.downloads import download_assets
from rvc_platform.core.errors import SecurityError
from rvc_platform.core.events import global_bus
from rvc_platform.engine.rvc import checkpoint as engine_ckpt
from rvc_platform.infrastructure.config.loader import get_config
from rvc_platform.infrastructure.paths import get_paths

logger = logging.getLogger(__name__)

HUB_JOB_TOPIC = "modelhub.job"
MODELS_UPDATED_TOPIC = "models.updated"

_MODEL_EXTS = (".pth", ".onnx", ".zip")
_INDEX_EXT = ".index"
_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_REPO_ID_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
_MAX_JOBS = 25

_INFERENCE_ASSETS = [
    "hubert_base/config.json",
    "hubert_base/preprocessor_config.json",
    "hubert_base/pytorch_model.bin",
    "rmvpe.pt",
]

PUBLIC_SHORTCUTS: list[dict[str, str]] = [
    {"label_ar": "نماذج RVC عربية وعراقية", "label_en": "Arabic & Iraqi RVC", "provider": "huggingface", "query": "arabic rvc"},
    {"label_ar": "نماذج RVC v2 (الأكثر تنزيلًا)", "label_en": "Popular RVC v2 models", "provider": "huggingface", "query": "rvc v2"},
    {"label_ar": "نماذج أصوات RVC عامة", "label_en": "Public RVC voice models", "provider": "huggingface", "query": "rvc"},
    {"label_ar": "مستودعات RVC على GitHub", "label_en": "RVC voice repos on GitHub", "provider": "github", "query": "rvc voice model pth"},
]


def sanitize_local_name(raw: str, fallback: str = "custom_voice") -> str:
    """Turn an arbitrary file/repo label into a safe ModelRepository stem."""
    name = (raw or "").strip()
    for ext in (".pth", ".onnx", ".zip", ".index"):
        if name.lower().endswith(ext):
            name = name[: -len(ext)]
    cleaned = _NAME_RE.sub("_", name).strip("._-")
    return cleaned[:64] or fallback


def _is_generic_stem(stem: str) -> bool:
    low = stem.lower()
    return low in {"model", "best", "weights", "latest", "final", "voice", "rvc"} or bool(
        re.match(r"^[dg]_\d+$", low)
    )


def _format_repo_entries_to_bundles(
    repo_id: str,
    files: list[dict[str, Any]],
    provider: str,
) -> list[dict[str, Any]]:
    """Pair remote .pth/.onnx/.zip artifacts with matching .index files cleanly."""
    model_files = [f for f in files if f["kind"] in ("model", "onnx", "archive")]
    index_files = [f for f in files if f["kind"] == "index"]
    repo_tail = repo_id.split("/")[-1] if "/" in repo_id else repo_id
    bundles: list[dict[str, Any]] = []

    for mf in model_files:
        path = mf["path"]
        p = Path(path)
        stem = p.stem
        parent = p.parent.as_posix()

        # Best matching .index priority:
        # 1) Exact same stem in same directory
        # 2) Same directory (e.g. models/ali/model.pth + models/ali/index.index)
        # 3) Any .index whose filename contains stem or vice versa
        # 4) Unique .index in repository when only 1 exists
        matched_idx = None
        same_dir = [ix for ix in index_files if Path(ix["path"]).parent.as_posix() == parent]
        exact = [ix for ix in same_dir if Path(ix["path"]).stem.lower() == stem.lower()]
        if exact:
            matched_idx = exact[0]
        elif same_dir:
            matched_idx = same_dir[0]
        else:
            sl = stem.lower()
            fuzzy = [
                ix for ix in index_files
                if (not _is_generic_stem(sl) and (sl in Path(ix["path"]).stem.lower() or Path(ix["path"]).stem.lower() in sl))
            ]
            if fuzzy:
                matched_idx = fuzzy[0]
            elif len(index_files) == 1 and len(model_files) == 1:
                matched_idx = index_files[0]

        if not _is_generic_stem(stem):
            suggested = sanitize_local_name(stem, fallback=repo_tail)
        elif parent not in ("", ".", "models", "best", "release"):
            suggested = sanitize_local_name(Path(parent).name, fallback=repo_tail)
        else:
            suggested = sanitize_local_name(repo_tail, fallback="voice_model")

        bundles.append({
            "id": path,
            "provider": provider,
            "repo_id": repo_id,
            "suggested_name": suggested,
            "kind": mf["kind"],
            "model_path": path,
            "model_name": p.name,
            "model_url": mf["url"],
            "model_size_bytes": mf.get("size_bytes", 0),
            "index_path": matched_idx["path"] if matched_idx else None,
            "index_name": Path(matched_idx["path"]).name if matched_idx else None,
            "index_url": matched_idx["url"] if matched_idx else None,
            "index_size_bytes": matched_idx.get("size_bytes", 0) if matched_idx else 0,
            "source_tag": mf.get("source_tag", "repo"),
            "is_training_ckpt": bool(re.match(r"^[DG]_\d+\.pth$", p.name, re.I)),
        })

    # Order bundles: inference .pth -> .zip -> .onnx, de-prioritize raw G_/D_ training checkpoints
    kind_rank = {"model": 0, "archive": 1, "onnx": 2}
    bundles.sort(key=lambda b: (1 if b["is_training_ckpt"] else 0, kind_rank.get(b["kind"], 9), b["model_path"]))
    return bundles


def _safe_extract_zip(zip_path: Path, extract_dir: Path) -> None:
    """Safely extract archive guarding against zip-slip traversal."""
    root = extract_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            target = (root / member.filename).resolve()
            if root != target and root not in target.parents:
                raise SecurityError(f"unsafe zip member path: {member.filename}")
        zf.extractall(root)


def _select_extracted_artifacts(extract_dir: Path, preferred_name: str = "") -> tuple[Path | None, Path | None]:
    """Locate primary .pth (or .onnx) + .index inside an extracted archive."""
    candidates_pth = [
        p for p in extract_dir.rglob("*")
        if p.is_file() and p.suffix.lower() == ".pth" and "__MACOSX" not in p.parts
    ]
    candidates_onnx = [
        p for p in extract_dir.rglob("*")
        if p.is_file() and p.suffix.lower() == ".onnx" and "__MACOSX" not in p.parts
    ]
    candidates_idx = [
        p for p in extract_dir.rglob("*")
        if p.is_file() and p.suffix.lower() == ".index" and "__MACOSX" not in p.parts
    ]

    def _pick_model(paths_list: list[Path]) -> Path | None:
        if not paths_list:
            return None
        pref = preferred_name.lower()
        scored: list[tuple[int, int, Path]] = []
        for p in paths_list:
            nm = p.name.lower()
            is_train = 1 if re.match(r"^[dg]_\d+\.pth$", nm) else 0
            pref_hit = 0 if (pref and pref in p.stem.lower()) else 1
            scored.append((is_train, pref_hit, p))
        scored.sort(key=lambda t: (t[0], t[1], -t[2].stat().st_size))
        return scored[0][2]

    model_file = _pick_model(candidates_pth) or _pick_model(candidates_onnx)
    index_file: Path | None = None
    if candidates_idx:
        if model_file is not None:
            same_parent = [p for p in candidates_idx if p.parent == model_file.parent]
            pool = same_parent or candidates_idx
            pool.sort(key=lambda p: -p.stat().st_size)
            index_file = pool[0]
        else:
            candidates_idx.sort(key=lambda p: -p.stat().st_size)
            index_file = candidates_idx[0]
    return model_file, index_file


@dataclass
class ModelHubJob:
    """Background download/install/integration job state (JSON-safe, never stores secrets)."""

    id: str
    kind: str  # "install" | "integrate"
    model_name: str
    provider: str
    repo_id: str = ""
    model_url: str = ""
    index_url: str = ""
    state: str = "queued"  # queued | downloading | extracting | validating | assets | system_integrate | forge_integrate | done | error
    phase: str = "في قائمة الانتظار"
    progress: float = 0.0
    current_file: str = ""
    received_bytes: int = 0
    total_bytes: int = 0
    speed_bps: float = 0.0
    activate_system: bool = True
    integrate_forge: bool = True
    activate_forge: bool = True
    result: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "model_name": self.model_name,
            "provider": self.provider,
            "repo_id": self.repo_id,
            "state": self.state,
            "phase": self.phase,
            "progress": round(min(1.0, max(0.0, self.progress)), 4),
            "percent": int(round(min(100.0, max(0.0, self.progress * 100.0)))),
            "current_file": self.current_file,
            "received_bytes": self.received_bytes,
            "total_bytes": self.total_bytes,
            "speed_bps": round(self.speed_bps, 1),
            "activate_system": self.activate_system,
            "integrate_forge": self.integrate_forge,
            "activate_forge": self.activate_forge,
            "result": self.result,
            "error": self.error,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


class ModelHubService:
    """Discover, download, validate, register, and integrate external voice models."""

    def __init__(self, model_service, repository, vcforge_service=None) -> None:
        self.model_service = model_service
        self.repo = repository
        self.vcforge = vcforge_service
        self._lock = threading.Lock()
        self._jobs: dict[str, ModelHubJob] = {}
        self._order: list[str] = []
        self._worker_thread: threading.Thread | None = None
        self._last_emit_at: float = 0.0
        self.active_forge_model_id: str | None = None
        self.active_forge_model_name: str | None = None
        self.forge_activated_at: float = 0.0
        self.system_activated_at: float = 0.0

    # ---------------------------------------------------------------- tokens
    @staticmethod
    def resolve_hf_token(override: str | None = None) -> str | None:
        if override and override.strip():
            return override.strip()
        for env in ("RVC_HF_TOKEN", "HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
            val = os.environ.get(env, "").strip()
            if val:
                return val
        try:
            cfg_tok = (get_config().huggingface.token or "").strip()
            if cfg_tok:
                return cfg_tok
        except Exception:
            pass
        for candidate in (Path.home() / ".cache/huggingface/token", Path("/root/.cache/huggingface/token")):
            try:
                if candidate.is_file():
                    val = candidate.read_text(encoding="utf-8").strip()
                    if val:
                        return val
            except OSError:
                continue
        return None

    @staticmethod
    def resolve_github_token(override: str | None = None) -> str | None:
        if override and override.strip():
            return override.strip()
        for env in ("RVC_GITHUB_TOKEN", "GITHUB_TOKEN", "GH_TOKEN", "GITHUB_PAT"):
            val = os.environ.get(env, "").strip()
            if val:
                return val
        return None

    @staticmethod
    def default_github_user() -> str:
        for env in ("RVC_GITHUB_USER", "GITHUB_USER", "GITHUB_USERNAME"):
            val = os.environ.get(env, "").strip()
            if val:
                return val
        try:
            root = get_paths().root
            out = subprocess.run(
                ["git", "-C", str(root), "remote", "get-url", "origin"],
                capture_output=True, text=True, timeout=3,
            )
            if out.returncode == 0:
                url = out.stdout.strip()
                m = re.search(r"github\.com[:/]([A-Za-z0-9._-]+)/", url)
                if m:
                    return m.group(1)
        except Exception:
            pass
        return ""

    @staticmethod
    def _import_hf():
        try:
            from huggingface_hub import HfApi, hf_hub_url
            return HfApi, hf_hub_url
        except ImportError as exc:
            raise RuntimeError("مكتبة huggingface_hub غير مثبتة على الخادم") from exc

    # ---------------------------------------------------------------- status / accounts
    def account_status(self, *, hf_token: str | None = None, github_token: str | None = None) -> dict[str, Any]:
        hf_tok = self.resolve_hf_token(hf_token)
        hf_info: dict[str, Any] = {
            "configured": bool(hf_tok),
            "authenticated": False,
            "username": None,
            "error": None,
        }
        if hf_tok:
            try:
                HfApi, _ = self._import_hf()
                who = HfApi(token=hf_tok).whoami() or {}
                hf_info["username"] = who.get("name") or who.get("user", {}).get("username")
                hf_info["authenticated"] = bool(hf_info["username"])
            except Exception as exc:
                hf_info["error"] = str(exc)[:200]

        gh_tok = self.resolve_github_token(github_token)
        gh_default_user = self.default_github_user()
        gh_info: dict[str, Any] = {
            "configured": bool(gh_tok),
            "authenticated": False,
            "username": gh_default_user or None,
            "error": None,
        }
        if gh_tok:
            try:
                with httpx.Client(timeout=12.0, headers=self._gh_headers(gh_tok)) as client:
                    resp = client.get("https://api.github.com/user")
                    if resp.status_code == 200:
                        data = resp.json()
                        gh_info["username"] = data.get("login") or gh_default_user or None
                        gh_info["authenticated"] = True
                    else:
                        gh_info["error"] = f"HTTP {resp.status_code}"
            except Exception as exc:
                gh_info["error"] = str(exc)[:200]

        return {"huggingface": hf_info, "github": gh_info}

    def status(self) -> dict[str, Any]:
        loaded = self.model_service.loaded()
        forge_status = self.vcforge.status() if self.vcforge is not None else {}
        forge_running = bool(forge_status.get("forge", {}).get("running"))
        forge_models: list[dict[str, Any]] = []
        forge_default_id: str | None = None
        if forge_running:
            from rvc_platform.application.vcforge_service import forge_base_url
            try:
                with httpx.Client(timeout=8.0) as client:
                    mr = client.get(f"{forge_base_url()}/api/models")
                    if mr.status_code == 200 and isinstance(mr.json(), list):
                        forge_models = mr.json()
                    sr = client.get(f"{forge_base_url()}/api/settings")
                    if sr.status_code == 200 and isinstance(sr.json(), dict):
                        forge_default_id = sr.json().get("model_id")
            except Exception:
                pass

        return {
            "hf_token_configured": bool(self.resolve_hf_token()),
            "github_token_configured": bool(self.resolve_github_token()),
            "default_github_user": self.default_github_user(),
            "default_hf_repo": get_config().huggingface.repo_id,
            "shortcuts": PUBLIC_SHORTCUTS,
            "system_loaded_model": loaded.name if loaded else None,
            "system_activated_at": self.system_activated_at,
            "forge_running": forge_running,
            "forge_default_model_id": forge_default_id or self.active_forge_model_id,
            "forge_activated_at": self.forge_activated_at,
            "forge_models": forge_models,
            "active_job": self.active_job(),
            "jobs": self.jobs()[:8],
        }

    # ---------------------------------------------------------------- browse / search
    @staticmethod
    def _gh_headers(token: str | None = None) -> dict[str, str]:
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "VoiceCall-ModelHub",
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

    def list_repos(
        self,
        source: str,
        *,
        query: str = "",
        limit: int = 25,
        hf_token: str | None = None,
        github_token: str | None = None,
    ) -> dict[str, Any]:
        """Browse account repos or search public repos on HuggingFace or GitHub."""
        source = (source or "hf_public").strip().lower()
        limit = max(1, min(50, int(limit or 25)))

        if source in ("hf_account", "hf_public"):
            HfApi, _ = self._import_hf()
            tok = self.resolve_hf_token(hf_token)
            api = HfApi(token=tok) if tok else HfApi()
            if source == "hf_account":
                if not tok:
                    return {
                        "ok": False,
                        "source": source,
                        "provider": "huggingface",
                        "repos": [],
                        "error": "توكن HuggingFace غير مضبوط — أضف التوكن لعرض مستودعات حسابك الخاصة والعامة.",
                    }
                who = api.whoami() or {}
                username = who.get("name") or who.get("user", {}).get("username")
                if not username:
                    return {"ok": False, "source": source, "provider": "huggingface", "repos": [], "error": "تعذّر تحديد اسم المستخدم"}
                raw_models = list(api.list_models(author=username, limit=limit, sort="lastModified", direction=-1))
            else:
                q = (query or "").strip() or "rvc"
                raw_models = list(api.list_models(search=q, sort="downloads", direction=-1, limit=limit))

            repos: list[dict[str, Any]] = []
            for m in raw_models:
                mid = getattr(m, "id", "") or ""
                if not mid:
                    continue
                if query and source == "hf_account" and query.strip().lower() not in mid.lower():
                    continue
                repos.append({
                    "id": mid,
                    "provider": "huggingface",
                    "repo_type": "model",
                    "owner": mid.split("/")[0] if "/" in mid else "",
                    "name": mid.split("/")[-1],
                    "private": bool(getattr(m, "private", False)),
                    "downloads": int(getattr(m, "downloads", 0) or 0),
                    "likes": int(getattr(m, "likes", 0) or 0),
                    "updated_at": str(getattr(m, "last_modified", "") or getattr(m, "created_at", "") or ""),
                    "tags": list(getattr(m, "tags", []) or [])[:8],
                    "url": f"https://huggingface.co/{mid}",
                })
            return {"ok": True, "source": source, "provider": "huggingface", "repos": repos, "count": len(repos)}

        if source in ("github_account", "github_public"):
            tok = self.resolve_github_token(github_token)
            headers = self._gh_headers(tok)
            with httpx.Client(timeout=20.0, headers=headers, follow_redirects=True) as client:
                if source == "github_account":
                    if tok:
                        resp = client.get(
                            "https://api.github.com/user/repos",
                            params={"affiliation": "owner,collaborator", "sort": "updated", "per_page": limit},
                        )
                    else:
                        gh_user = self.default_github_user()
                        if not gh_user:
                            return {
                                "ok": False,
                                "source": source,
                                "provider": "github",
                                "repos": [],
                                "error": "أدخل توكن GitHub أو حدّد اسم مستخدم GitHub لعرض مستودعات الحساب.",
                            }
                        resp = client.get(
                            f"https://api.github.com/users/{urllib.parse.quote(gh_user)}/repos",
                            params={"sort": "updated", "per_page": limit},
                        )
                    if resp.status_code >= 400:
                        return {"ok": False, "source": source, "provider": "github", "repos": [], "error": f"GitHub HTTP {resp.status_code}: {resp.text[:200]}"}
                    items = resp.json() if isinstance(resp.json(), list) else []
                else:
                    q = (query or "").strip() or "rvc voice model"
                    resp = client.get(
                        "https://api.github.com/search/repositories",
                        params={"q": q, "sort": "stars", "order": "desc", "per_page": limit},
                    )
                    if resp.status_code >= 400:
                        return {"ok": False, "source": source, "provider": "github", "repos": [], "error": f"GitHub HTTP {resp.status_code}: {resp.text[:200]}"}
                    items = (resp.json() or {}).get("items", [])

            repos = []
            for r in items:
                full = r.get("full_name") or ""
                if not full:
                    continue
                if query and source == "github_account" and query.strip().lower() not in (full + " " + (r.get("description") or "")).lower():
                    continue
                repos.append({
                    "id": full,
                    "provider": "github",
                    "owner": (r.get("owner") or {}).get("login", full.split("/")[0]),
                    "name": r.get("name", full.split("/")[-1]),
                    "description": (r.get("description") or "")[:180],
                    "private": bool(r.get("private", False)),
                    "stars": int(r.get("stargazers_count", 0) or 0),
                    "default_branch": r.get("default_branch") or "main",
                    "updated_at": r.get("updated_at") or r.get("pushed_at") or "",
                    "url": r.get("html_url") or f"https://github.com/{full}",
                })
            return {"ok": True, "source": source, "provider": "github", "repos": repos, "count": len(repos)}

        raise ValueError(f"مصدر غير مدعوم: {source}")

    def inspect_repo(
        self,
        provider: str,
        repo_id: str,
        *,
        repo_type: str = "model",
        hf_token: str | None = None,
        github_token: str | None = None,
    ) -> dict[str, Any]:
        """Inspect a HuggingFace or GitHub repo & return detected RVC bundles + raw files."""
        provider = (provider or "").strip().lower()
        repo_id = (repo_id or "").strip().strip("/")
        if repo_id.startswith("http://") or repo_id.startswith("https://"):
            parsed = urllib.parse.urlparse(repo_id)
            parts = [x for x in parsed.path.split("/") if x]
            if "huggingface.co" in parsed.netloc and len(parts) >= 2:
                provider = "huggingface"
                if parts[0] in ("datasets", "spaces") and len(parts) >= 3:
                    repo_type = parts[0][:-1]
                    repo_id = f"{parts[1]}/{parts[2]}"
                else:
                    repo_id = f"{parts[0]}/{parts[1]}"
            elif "github.com" in parsed.netloc and len(parts) >= 2:
                provider = "github"
                repo_id = f"{parts[0]}/{parts[1].removesuffix('.git')}"
        if not _REPO_ID_RE.match(repo_id):
            raise ValueError("معرّف المستودع يجب أن يكون بصيغة owner/repo")

        files: list[dict[str, Any]] = []
        if provider == "huggingface":
            HfApi, hf_hub_url = self._import_hf()
            tok = self.resolve_hf_token(hf_token)
            api = HfApi(token=tok) if tok else HfApi()
            tree = api.list_repo_tree(repo_id=repo_id, repo_type=repo_type, recursive=True)
            for entry in tree:
                path = getattr(entry, "path", None) or getattr(entry, "rfilename", None)
                if not path or getattr(entry, "tree_id", None) is not None and not hasattr(entry, "size"):
                    continue
                low = path.lower()
                kind = self._classify_ext(low)
                if not kind:
                    continue
                files.append({
                    "path": path,
                    "name": Path(path).name,
                    "kind": kind,
                    "size_bytes": int(getattr(entry, "size", 0) or 0),
                    "url": hf_hub_url(repo_id=repo_id, filename=path, repo_type=repo_type),
                    "source_tag": "repo",
                })
        elif provider == "github":
            tok = self.resolve_github_token(github_token)
            headers = self._gh_headers(tok)
            with httpx.Client(timeout=20.0, headers=headers, follow_redirects=True) as client:
                repo_resp = client.get(f"https://api.github.com/repos/{repo_id}")
                if repo_resp.status_code >= 400:
                    raise RuntimeError(f"تعذّر قراءة مستودع GitHub ({repo_resp.status_code}): {repo_resp.text[:180]}")
                repo_meta = repo_resp.json()
                branch = repo_meta.get("default_branch") or "main"
                is_private = bool(repo_meta.get("private", False))

                # 1) Releases assets (most common place for .pth / .zip models on GitHub)
                rel_resp = client.get(f"https://api.github.com/repos/{repo_id}/releases", params={"per_page": 15})
                if rel_resp.status_code == 200 and isinstance(rel_resp.json(), list):
                    for rel in rel_resp.json():
                        tag = rel.get("tag_name") or "release"
                        for asset in rel.get("assets") or []:
                            aname = asset.get("name") or ""
                            kind = self._classify_ext(aname.lower())
                            if not kind:
                                continue
                            dl_url = asset.get("url") if (is_private and asset.get("url")) else (
                                asset.get("browser_download_url") or asset.get("url")
                            )
                            files.append({
                                "path": f"releases/{tag}/{aname}",
                                "name": aname,
                                "kind": kind,
                                "size_bytes": int(asset.get("size", 0) or 0),
                                "url": dl_url,
                                "source_tag": f"release:{tag}",
                            })

                # 2) Repository tree files
                tree_resp = client.get(
                    f"https://api.github.com/repos/{repo_id}/git/trees/{urllib.parse.quote(branch)}",
                    params={"recursive": "1"},
                )
                if tree_resp.status_code == 200:
                    for item in (tree_resp.json() or {}).get("tree", []):
                        if item.get("type") != "blob":
                            continue
                        tpath = item.get("path") or ""
                        kind = self._classify_ext(tpath.lower())
                        if not kind:
                            continue
                        encoded = "/".join(urllib.parse.quote(seg) for seg in tpath.split("/"))
                        url = (
                            f"https://api.github.com/repos/{repo_id}/contents/{encoded}?ref={urllib.parse.quote(branch)}"
                            if is_private
                            else f"https://raw.githubusercontent.com/{repo_id}/{urllib.parse.quote(branch)}/{encoded}"
                        )
                        files.append({
                            "path": tpath,
                            "name": Path(tpath).name,
                            "kind": kind,
                            "size_bytes": int(item.get("size", 0) or 0),
                            "url": url,
                            "source_tag": f"branch:{branch}",
                        })
        else:
            raise ValueError("provider يجب أن يكون huggingface أو github")

        bundles = _format_repo_entries_to_bundles(repo_id, files, provider)
        return {
            "ok": True,
            "provider": provider,
            "repo_id": repo_id,
            "repo_type": repo_type,
            "files": files,
            "bundles": bundles,
            "counts": {
                "models": sum(1 for f in files if f["kind"] in ("model", "onnx")),
                "archives": sum(1 for f in files if f["kind"] == "archive"),
                "indexes": sum(1 for f in files if f["kind"] == "index"),
                "bundles": len(bundles),
            },
        }

    @staticmethod
    def _classify_ext(low: str) -> str | None:
        if low.endswith(".pth"):
            return "model"
        if low.endswith(".onnx"):
            return "onnx"
        if low.endswith(".zip"):
            return "archive"
        if low.endswith(".index"):
            return "index"
        return None

    # ---------------------------------------------------------------- jobs API
    def _record(self, job: ModelHubJob) -> None:
        with self._lock:
            self._jobs[job.id] = job
            self._order.append(job.id)
            while len(self._order) > _MAX_JOBS:
                old = self._order.pop(0)
                self._jobs.pop(old, None)
        self._emit(job, force=True)

    def _update(self, job: ModelHubJob, *, force: bool = True, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            setattr(job, k, v)
        self._emit(job, force=force)

    def _emit(self, job: ModelHubJob, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_emit_at) < 0.2:
            return
        self._last_emit_at = now
        try:
            global_bus().publish(HUB_JOB_TOPIC, job.to_dict())
        except Exception:
            pass

    def jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            ordered = [self._jobs[jid] for jid in self._order if jid in self._jobs]
        return [j.to_dict() for j in reversed(ordered)]

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.to_dict() if job else None

    def active_job(self) -> dict[str, Any] | None:
        with self._lock:
            for jid in reversed(self._order):
                job = self._jobs.get(jid)
                if job and job.state not in ("done", "error"):
                    return job.to_dict()
        return None

    def _worker_busy(self) -> bool:
        return self._worker_thread is not None and self._worker_thread.is_alive()

    # ---------------------------------------------------------------- install & integrate
    def start_install(
        self,
        *,
        model_url: str,
        index_url: str | None = None,
        model_name: str = "",
        provider: str = "url",
        repo_id: str = "",
        token: str | None = None,
        activate_system: bool = True,
        integrate_forge: bool = True,
        activate_forge: bool = True,
        ensure_assets: bool = True,
    ) -> dict[str, Any]:
        model_url = (model_url or "").strip()
        index_url = (index_url or "").strip()
        if not model_url or not (model_url.startswith("http://") or model_url.startswith("https://")):
            raise ValueError("رابط النموذج يجب أن يبدأ بـ http:// أو https://")

        url_stem = Path(urllib.parse.urlparse(model_url).path).stem or "custom_voice"
        safe_name = sanitize_local_name(model_name or url_stem)

        with self._lock:
            if self._worker_busy():
                return {"started": False, "message": "مهمة تثبيت/دمج أخرى تعمل حالياً — انتظر اكتمالها", "active_job": self.active_job()}

            job = ModelHubJob(
                id=uuid.uuid4().hex[:12],
                kind="install",
                model_name=safe_name,
                provider=provider or "url",
                repo_id=repo_id or "",
                model_url=model_url,
                index_url=index_url,
                activate_system=bool(activate_system),
                integrate_forge=bool(integrate_forge),
                activate_forge=bool(activate_forge),
            )
            self._record(job)
            self._worker_thread = threading.Thread(
                target=self._install_worker,
                args=(job, token, ensure_assets),
                name=f"modelhub-install:{job.id}",
                daemon=True,
            )
            self._worker_thread.start()
            return {"started": True, "job": job.to_dict()}

    def start_integrate_existing(
        self,
        model_name: str,
        *,
        activate_system: bool = True,
        integrate_forge: bool = True,
        activate_forge: bool = True,
    ) -> dict[str, Any]:
        """Integrate an already installed local model into Engine/Realtime and VCClient Forge."""
        info = self.repo.get(model_name)
        with self._lock:
            if self._worker_busy():
                return {"started": False, "message": "مهمة تثبيت/دمج أخرى تعمل حالياً — انتظر اكتمالها", "active_job": self.active_job()}
            job = ModelHubJob(
                id=uuid.uuid4().hex[:12],
                kind="integrate",
                model_name=info.name,
                provider="local",
                activate_system=bool(activate_system),
                integrate_forge=bool(integrate_forge),
                activate_forge=bool(activate_forge),
            )
            self._record(job)
            self._worker_thread = threading.Thread(
                target=self._integrate_existing_worker,
                args=(job,),
                name=f"modelhub-integrate:{job.id}",
                daemon=True,
            )
            self._worker_thread.start()
            return {"started": True, "job": job.to_dict()}

    def _headers_for_url(self, url: str, provider: str, explicit_token: str | None) -> dict[str, str]:
        host = urllib.parse.urlparse(url).netloc.lower()
        headers: dict[str, str] = {"User-Agent": "VoiceCall-ModelHub"}
        if "huggingface.co" in host or provider == "huggingface":
            tok = self.resolve_hf_token(explicit_token)
            if tok:
                headers["Authorization"] = f"Bearer {tok}"
        elif "github" in host or provider == "github":
            tok = self.resolve_github_token(explicit_token)
            if tok:
                headers["Authorization"] = f"Bearer {tok}"
            if "api.github.com" in host and "/releases/assets/" in url:
                headers["Accept"] = "application/octet-stream"
            elif "api.github.com" in host and "/contents/" in url:
                headers["Accept"] = "application/vnd.github.raw+json"
        elif explicit_token:
            headers["Authorization"] = f"Bearer {explicit_token.strip()}"
        return headers

    def _stream_download(
        self,
        job: ModelHubJob,
        url: str,
        dest: Path,
        headers: dict[str, str],
        p_from: float,
        p_to: float,
        phase_label: str,
    ) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        if tmp.exists():
            tmp.unlink()
        t0 = time.monotonic()
        with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(30.0, read=180.0)) as client:
            with client.stream("GET", url, headers=headers) as resp:
                if resp.status_code >= 400:
                    raise RuntimeError(f"فشل تنزيل {dest.name} (HTTP {resp.status_code})")
                total = int(resp.headers.get("content-length") or 0)
                done = 0
                self._update(
                    job, force=True, state="downloading", phase=phase_label,
                    current_file=dest.name, received_bytes=0, total_bytes=total,
                    progress=p_from,
                )
                with open(tmp, "wb") as fh:
                    for chunk in resp.iter_bytes(256 * 1024):
                        if not chunk:
                            continue
                        fh.write(chunk)
                        done += len(chunk)
                        elapsed = max(0.05, time.monotonic() - t0)
                        speed = done / elapsed
                        frac = (done / total) if total > 0 else min(0.95, done / (100 * 1024 * 1024))
                        self._update(
                            job,
                            force=False,
                            received_bytes=done,
                            total_bytes=total or done,
                            speed_bps=speed,
                            progress=p_from + (p_to - p_from) * min(1.0, frac),
                        )
        tmp.replace(dest)

    def _install_worker(self, job: ModelHubJob, token: str | None, ensure_assets: bool) -> None:
        paths = get_paths()
        work_dir = paths.temp / f"hub_{job.id}"
        work_dir.mkdir(parents=True, exist_ok=True)
        try:
            self._update(job, state="downloading", phase="بدء تنزيل ملفات النموذج",
                         started_at=time.time(), progress=0.04)

            url_path = urllib.parse.urlparse(job.model_url).path.lower()
            if url_path.endswith(".zip"):
                dl_name = f"{job.model_name}.zip"
            elif url_path.endswith(".onnx"):
                dl_name = f"{job.model_name}.onnx"
            else:
                dl_name = f"{job.model_name}.pth"

            dl_model_path = work_dir / dl_name
            has_idx_url = bool(job.index_url)
            self._stream_download(
                job,
                job.model_url,
                dl_model_path,
                self._headers_for_url(job.model_url, job.provider, token),
                0.05,
                0.48 if has_idx_url else 0.60,
                f"جارٍ تنزيل {dl_name}",
            )

            staged_idx: Path | None = None
            if has_idx_url:
                dl_idx_path = work_dir / f"{job.model_name}.index"
                self._stream_download(
                    job,
                    job.index_url,
                    dl_idx_path,
                    self._headers_for_url(job.index_url, job.provider, token),
                    0.48,
                    0.60,
                    f"جارٍ تنزيل الفهرس {dl_idx_path.name}",
                )
                staged_idx = dl_idx_path

            staged_pth: Path | None = None
            staged_onnx: Path | None = None
            if dl_model_path.suffix.lower() == ".zip":
                self._update(job, state="extracting", phase="فك ضغط أرشيف النموذج", progress=0.63)
                extract_dir = work_dir / "extracted"
                _safe_extract_zip(dl_model_path, extract_dir)
                picked_model, picked_idx = _select_extracted_artifacts(extract_dir, job.model_name)
                if picked_model is None:
                    raise RuntimeError("لم يتم العثور على ملف .pth أو .onnx صالح داخل الأرشيف")
                if picked_model.suffix.lower() == ".pth":
                    staged_pth = picked_model
                else:
                    staged_onnx = picked_model
                if staged_idx is None and picked_idx is not None:
                    staged_idx = picked_idx
            elif dl_model_path.suffix.lower() == ".onnx":
                staged_onnx = dl_model_path
            else:
                staged_pth = dl_model_path

            self._update(job, state="validating", phase="فحص وتسجيل النموذج في النظام", progress=0.69)
            info_dict: dict[str, Any] = {}
            if staged_pth is not None:
                ckpt_meta = engine_ckpt.inspect_checkpoint(staged_pth)
                model_info = self.repo.register(staged_pth, f"{job.model_name}.pth")
                if staged_idx is not None and staged_idx.is_file() and staged_idx.stat().st_size > 0:
                    self.repo.register_index(staged_idx, model_info.name)
                    model_info = self.repo.get(model_info.name)
                self._write_source_metadata(model_info.name, job, ckpt_meta=ckpt_meta)
                info_dict = model_info.to_dict()

            if ensure_assets and staged_pth is not None:
                self._update(job, state="assets", phase="التحقق من ملفات HuBERT و RMVPE", progress=0.76)
                self._ensure_inference_assets()

            system_loaded = False
            if job.activate_system and staged_pth is not None:
                self._update(job, state="system_integrate", phase="تحميل النموذج في النظام والبث اللحظي", progress=0.81)
                if info_dict.get("f0", True):
                    self.model_service.load(job.model_name)
                    system_loaded = True
                    self.system_activated_at = time.time()

            forge_result: dict[str, Any] = {"status": "skipped", "model_id": None}
            if job.integrate_forge:
                forge_file = staged_pth or staged_onnx
                if forge_file is not None:
                    forge_result = self._integrate_into_forge(
                        job,
                        forge_file,
                        staged_idx,
                        job.model_name,
                        set_default=job.activate_forge,
                        force_reimport=True,
                        p_from=0.84,
                        p_to=0.99,
                    )

            if staged_pth is not None and forge_result.get("model_id"):
                self._write_source_metadata(job.model_name, job, forge_model_id=forge_result["model_id"])

            self._emit_models_updated(
                model_name=job.model_name,
                forge_model_id=forge_result.get("model_id"),
                system_loaded=system_loaded,
            )

            self._update(
                job,
                state="done",
                phase="اكتمل التنزيل والتركيب والدمج بنجاح",
                progress=1.0,
                speed_bps=0.0,
                finished_at=time.time(),
                result={
                    "model_name": job.model_name,
                    "registered": staged_pth is not None,
                    "model_info": info_dict,
                    "system_loaded": system_loaded,
                    "forge": forge_result,
                    "onnx_only": staged_pth is None and staged_onnx is not None,
                },
            )
            logger.info("ModelHub install finished: %s (system=%s, forge=%s)", job.model_name, system_loaded, forge_result)
        except Exception as exc:  # noqa: BLE001
            logger.exception("ModelHub install failed for %s", job.model_name)
            self._update(
                job,
                state="error",
                phase="فشل التثبيت/الدمج",
                error=str(exc),
                speed_bps=0.0,
                finished_at=time.time(),
            )
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    def _integrate_existing_worker(self, job: ModelHubJob) -> None:
        try:
            self._update(job, state="validating", phase="تجهيز النموذج للدمج", started_at=time.time(), progress=0.1)
            info = self.repo.get(job.model_name)

            self._update(job, state="assets", phase="التحقق من ملفات HuBERT و RMVPE", progress=0.25)
            self._ensure_inference_assets()

            system_loaded = False
            if job.activate_system and info.f0:
                self._update(job, state="system_integrate", phase="تفعيل النموذج في النظام والبث اللحظي", progress=0.45)
                self.model_service.load(info.name)
                system_loaded = True
                self.system_activated_at = time.time()

            forge_result: dict[str, Any] = {"status": "skipped", "model_id": None}
            if job.integrate_forge:
                idx = info.index_path if info.index_path and info.index_path.is_file() else None
                forge_result = self._integrate_into_forge(
                    job,
                    info.path,
                    idx,
                    info.name,
                    set_default=job.activate_forge,
                    force_reimport=False,
                    p_from=0.50,
                    p_to=0.98,
                )

            if forge_result.get("model_id"):
                self._write_source_metadata(info.name, job, forge_model_id=forge_result["model_id"])

            self._emit_models_updated(
                model_name=info.name,
                forge_model_id=forge_result.get("model_id"),
                system_loaded=system_loaded,
            )

            self._update(
                job,
                state="done",
                phase="اكتمل الدمج والتفعيل بنجاح",
                progress=1.0,
                finished_at=time.time(),
                result={
                    "model_name": info.name,
                    "registered": True,
                    "model_info": info.to_dict(),
                    "system_loaded": system_loaded,
                    "forge": forge_result,
                },
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("ModelHub integration failed for %s", job.model_name)
            self._update(
                job,
                state="error",
                phase="فشل الدمج",
                error=str(exc),
                finished_at=time.time(),
            )

    def _ensure_inference_assets(self) -> None:
        try:
            paths = get_paths()
            files_cfg = get_config().downloads.files
            missing = [
                remote for remote in _INFERENCE_ASSETS
                if not (paths.assets / files_cfg.get(remote, remote)).is_file()
            ]
            if missing:
                download_assets(only=missing)
        except Exception as exc:
            logger.warning("inference asset check failed (continuing): %s", exc)

    def _write_source_metadata(
        self,
        model_name: str,
        job: ModelHubJob,
        *,
        ckpt_meta: dict[str, Any] | None = None,
        forge_model_id: str | None = None,
    ) -> None:
        try:
            reg = self.repo._read_registry()
            entry = reg["models"].setdefault(model_name, {})
            if job.provider and job.provider != "local":
                entry["source_provider"] = job.provider
            if job.repo_id:
                entry["source_repo"] = job.repo_id
            entry["installed_at"] = entry.get("installed_at") or time.time()
            if ckpt_meta:
                entry.setdefault("sample_rate", ckpt_meta.get("sr"))
                entry.setdefault("version", ckpt_meta.get("version"))
                entry.setdefault("f0", bool(int(ckpt_meta.get("f0", 1))))
            if forge_model_id:
                entry["forge_model_id"] = forge_model_id
            self.repo._write_registry(reg)
        except Exception as exc:
            logger.warning("registry metadata update failed: %s", exc)

    def _integrate_into_forge(
        self,
        job: ModelHubJob,
        model_path: Path,
        index_path: Path | None,
        local_name: str,
        *,
        set_default: bool,
        force_reimport: bool,
        p_from: float,
        p_to: float,
    ) -> dict[str, Any]:
        if self.vcforge is None or not self.vcforge._server_running():
            return {
                "status": "server_not_running",
                "imported": False,
                "model_id": None,
                "message": "خادم VCClient Forge غير مشغّل حالياً — شغّله من /vcforge ثم اضغط «دمج في Forge»",
            }

        from rvc_platform.application.vcforge_service import forge_base_url

        base = forge_base_url()
        self._update(job, state="forge_integrate", phase="دمج وتحويل النموذج في VCClient Forge (ONNX)", progress=p_from)
        with httpx.Client(timeout=900.0) as client:
            mr = client.get(f"{base}/api/models")
            catalog = mr.json() if mr.status_code == 200 and isinstance(mr.json(), list) else []
            existing = next((m for m in catalog if isinstance(m, dict) and m.get("name") == local_name), None)

            model_id: str | None = None
            reused = False
            if existing is not None:
                if not force_reimport:
                    model_id = existing.get("id")
                    reused = True
                else:
                    # Try removing old entry cleanly if not currently held by active session
                    try:
                        gr = client.get(f"{base}/api/models/{existing['id']}")
                        etag = gr.headers.get("etag")
                        del_headers = {"If-Match": etag} if etag else {}
                        dr = client.delete(f"{base}/api/models/{existing['id']}", headers=del_headers)
                        if dr.status_code >= 400:
                            local_name = f"{local_name}_{int(time.time()) % 10000}"
                    except Exception:
                        local_name = f"{local_name}_{int(time.time()) % 10000}"

            if model_id is None:
                stop_tick = threading.Event()
                mid_target = p_from + (p_to - p_from) * 0.8

                def _tick() -> None:
                    while not stop_tick.wait(1.0):
                        if job.progress < mid_target:
                            self._update(job, force=True, progress=min(mid_target, job.progress + 0.01))

                ticker = threading.Thread(target=_tick, name="hub-forge-import", daemon=True)
                ticker.start()
                try:
                    with open(model_path, "rb") as mf:
                        files: dict[str, tuple[str, Any, str]] = {
                            "model_file": (model_path.name, mf, "application/octet-stream"),
                        }
                        if index_path is not None and index_path.is_file() and index_path.stat().st_size > 0:
                            with open(index_path, "rb") as inf:
                                files["index_file"] = (index_path.name, inf, "application/octet-stream")
                                resp = client.post(f"{base}/api/models", files=files, data={"name": local_name})
                        else:
                            resp = client.post(f"{base}/api/models", files=files, data={"name": local_name})
                finally:
                    stop_tick.set()
                    ticker.join(timeout=2.0)

                if resp.status_code != 201:
                    raise RuntimeError(f"فشل استيراد النموذج في Forge (HTTP {resp.status_code}): {resp.text[:300]}")
                model_id = resp.json().get("id")

            default_updated = False
            if set_default and model_id:
                self._update(job, phase="تعيين النموذج كافتراضي في Forge Stream", progress=p_to - 0.02)
                sresp = client.get(f"{base}/api/settings")
                if sresp.status_code == 200:
                    etag = sresp.headers.get("etag")
                    settings = sresp.json()
                    settings["model_id"] = model_id
                    if settings.get("compute_device_id", 0) == 0:
                        try:
                            cdev_resp = client.get(f"{base}/api/devices/compute")
                            if cdev_resp.status_code == 200 and isinstance(cdev_resp.json(), list):
                                gpu = next(
                                    (d for d in cdev_resp.json()
                                     if isinstance(d, dict) and (
                                         d.get("device_type") == "GPU"
                                         or d.get("provider") in ("cuda", "tensorrt_rtx", "directml")
                                     )),
                                    None,
                                )
                                if gpu and gpu.get("id") is not None:
                                    settings["compute_device_id"] = int(gpu["id"])
                        except Exception:
                            pass
                    headers = {"If-Match": etag} if etag else {}
                    put_resp = client.put(f"{base}/api/settings", json=settings, headers=headers)
                    if put_resp.status_code in (200, 409):
                        default_updated = put_resp.status_code == 200
                        self.active_forge_model_id = model_id
                        self.active_forge_model_name = local_name
                        self.forge_activated_at = time.time()

            return {
                "status": "imported",
                "imported": True,
                "reused": reused,
                "model_id": model_id,
                "name": local_name,
                "default_set": default_updated,
            }

    @staticmethod
    def _emit_models_updated(*, model_name: str, forge_model_id: str | None, system_loaded: bool) -> None:
        try:
            global_bus().publish(
                MODELS_UPDATED_TOPIC,
                {
                    "model_name": model_name,
                    "forge_model_id": forge_model_id,
                    "system_loaded": system_loaded,
                    "ts": time.time(),
                },
            )
        except Exception:
            pass
