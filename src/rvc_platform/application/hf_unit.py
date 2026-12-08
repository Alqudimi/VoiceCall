"""وحدة HuggingFace — إعداد كل أصول المشروع ورفعها ومزامنتها عبر البيئات.

هذه الوحدة هي «غرفة التحكم» في كل ما يخص المشروع على HuggingFace:

* **الفحص** — جرد كامل لأصول المشروع القابلة للنشر: النماذج (.pth +
  فهارس FAISS)، مجموعات البيانات، التوثيقات، الأمثلة الصوتية والدفاتر،
  والإعدادات — مع الأحجام والتفاصيل.
* **البطاقات** — توليد بطاقات HuggingFace المعيارية (YAML frontmatter +
  توثيق عربي كامل): بطاقة لكل نموذج، بطاقة لكل مجموعة بيانات، وبطاقة
  المشروع (README المستودع) مع دليل الاستخدام لكل بيئة تشغيل.
* **الرفع** — دفعة واحدة ذرّية (Atomic Commit) لكل مستودع عبر
  ``huggingface_hub``: النماذج والأمثلة والتوثيقات والإعدادات إلى مستودع
  النماذج، ومجموعات البيانات (مضغوطة zip) إلى مستودع بيانات منفصل —
  مع ملف manifest كامل بالأحجام والبصمات.
* **المزامنة** — سحب كل شيء من المستودع إلى أي بيئة (Colab / Kaggle /
  Ubuntu / Windows / macOS) عبر ``snapshot_download`` مع تسجيل النماذج
  المسحوبة محلياً وفك ضغط مجموعات البيانات تلقائياً.

كل المهام تعمل في خيوط خلفية وتنشر تقدمها على ناقل الأحداث العام
(``hf.unit.job``) فيصل إلى الواجهة عبر بث SSE الحي. التوكن لا يظهر أبداً
في أي مخرجات — فقط علم ``token_configured``.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rvc_platform import __version__
from rvc_platform.application.hf_envs import (
    DEFAULT_LICENSE,
    ENV_IDS,
    adapters_summary,
    detect_environment,
    render_guide,
)
from rvc_platform.core.events import global_bus
from rvc_platform.infrastructure.config.loader import get_config
from rvc_platform.infrastructure.paths import get_paths

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ constants
TARGETS = ("models", "datasets", "docs", "examples", "configs")

TARGET_LABELS_AR = {
    "models": "النماذج (.pth + فهارس FAISS)",
    "datasets": "مجموعات البيانات (zip)",
    "docs": "التوثيقات (.md)",
    "examples": "الأمثلة الصوتية والدفاتر",
    "configs": "الإعدادات والوصفات",
}

# أنماط المسح للسحب من المستودع — تطابق تخطيط الرفع تماماً
TARGET_PATTERNS = {
    "models": ["models/*", "best/*"],
    "datasets": ["datasets/*"],
    "docs": ["docs/*"],
    "examples": ["examples/*"],
    "configs": ["configs/*"],
}

_CATEGORY_LABELS = {
    "models": "نموذج",
    "datasets": "مجموعة بيانات",
    "docs": "توثيق",
    "examples": "مثال",
    "configs": "إعداد",
}

AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".opus", ".aac", ".wma"}
MAX_JOBS_KEPT = 20
_SHA_CHUNK = 1024 * 1024

_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}(?:/[A-Za-z0-9][A-Za-z0-9._-]{0,95})?$")

JOB_EVENT_TOPIC = "hf.unit.job"


def validate_repo_id(repo_id: str) -> str:
    """تحقق من صيغة معرّف المستودع — يقبل ``user/repo`` أو ``repo`` فقط."""
    repo_id = (repo_id or "").strip().strip("/")
    if not repo_id:
        raise ValueError("معرّف المستودع فارغ — أدخل مثلًا: myuser/VoiceCall-assets")
    if not _REPO_ID_RE.match(repo_id):
        raise ValueError(
            "صيغة معرّف المستودع غير صالحة — استخدم أحرفاً إنجليزية وأرقاماً و - _ . فقط "
            "(مثال: myuser/VoiceCall-assets)"
        )
    return repo_id


def normalize_targets(targets: list[str] | str | None) -> list[str]:
    """تحويل الأهداف إلى قائمة صالحة — يدعم \"all\" والفواصل."""
    if targets is None:
        return list(TARGETS)
    if isinstance(targets, str):
        targets = [t.strip() for t in targets.split(",") if t.strip()]
    cleaned: list[str] = []
    for t in targets:
        t = (t or "").strip().lower()
        if t == "all":
            cleaned.extend(x for x in TARGETS if x not in cleaned)
        elif t in TARGETS and t not in cleaned:
            cleaned.append(t)
    if not cleaned:
        raise ValueError(f"لا توجد أهداف صالحة — المسموح: {', '.join(TARGETS)} أو all")
    return cleaned


# ------------------------------------------------------------------ job model
@dataclass
class HFJob:
    """مهمة رفع أو مزامنة — تُحدَّث من الخيط العامل وتُبَث لحظياً."""

    id: str
    kind: str                     # "push" | "pull"
    repo_id: str
    targets: list[str]
    state: str = "queued"         # queued | running | done | error | cancelled
    phase: str = ""
    progress: float = 0.0         # 0..1
    dry_run: bool = False
    private: bool = True
    checksums: bool = False
    separate_dataset_repo: bool = True
    env: str | None = None
    dest: str | None = None
    plan: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "repo_id": self.repo_id,
            "targets": list(self.targets),
            "state": self.state,
            "phase": self.phase,
            "progress": round(self.progress, 3),
            "dry_run": self.dry_run,
            "private": self.private,
            "checksums": self.checksums,
            "separate_dataset_repo": self.separate_dataset_repo,
            "env": self.env,
            "dest": self.dest,
            "total_files": len(self.plan.get("files", [])),
            "total_bytes": self.plan.get("total_bytes", 0),
            "result": self.result,
            "error": self.error,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


# ------------------------------------------------------------------ the unit
class HFUnit:
    """وحدة HuggingFace — خدمة الجرد والبطاقات والرفع والمزامنة."""

    def __init__(self, repository=None) -> None:
        self.repository = repository     # ModelRepository | None (اختياري للفحص والتسجيل)
        self._lock = threading.Lock()
        self._jobs: dict[str, HFJob] = {}
        self._order: list[str] = []
        self._push_thread: threading.Thread | None = None
        self._pull_thread: threading.Thread | None = None
        self._last_scan: dict[str, Any] | None = None

    # ------------------------------------------------------------ token
    def resolve_token(self) -> str | None:
        """ترتيب المصادر: RVC_HF_TOKEN ← HF_TOKEN ← HUGGINGFACE_HUB_TOKEN ←
        config.huggingface.token ← ملف التوكن المخزن في ذاكرة hf."""
        for env in ("RVC_HF_TOKEN", "HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
            value = __import__("os").environ.get(env, "").strip()
            if value:
                return value
        try:
            cfg_token = (get_config().huggingface.token or "").strip()
        except Exception:
            cfg_token = ""
        if cfg_token:
            return cfg_token
        for candidate in (Path.home() / ".cache/huggingface/token",
                          Path("/root/.cache/huggingface/token")):
            try:
                if candidate.is_file():
                    value = candidate.read_text(encoding="utf-8").strip()
                    if value:
                        return value
            except OSError:
                continue
        return None

    def token_configured(self) -> bool:
        return bool(self.resolve_token())

    # ------------------------------------------------------------ hub api
    def _import_hub(self):
        try:
            from huggingface_hub import CommitOperationAdd, HfApi
        except ImportError as exc:
            raise RuntimeError(
                "مكتبة huggingface_hub غير مثبتة — ثبّتها بـ: pip install huggingface_hub"
            ) from exc
        return HfApi, CommitOperationAdd

    def _make_api(self, token: str | None = None):
        token = token or self.resolve_token()
        if not token:
            raise RuntimeError(
                "توكن HuggingFace غير مضبوط — أضف RVC_HF_TOKEN أو HF_TOKEN كمتغير بيئة "
                "أو نفّذ huggingface-cli login ثم أعد المحاولة"
            )
        HfApi, _ = self._import_hub()
        return HfApi(token=token)

    def hub_library_available(self) -> bool:
        try:
            self._import_hub()
            return True
        except RuntimeError:
            return False

    def verify_token(self) -> dict[str, Any]:
        """فحص التوكن عبر whoami — لا يعيد التوكن نفسه أبداً."""
        try:
            api = self._make_api()
            who = api.whoami() or {}
        except RuntimeError as exc:
            return {"ok": False, "reason": str(exc)}
        except Exception as exc:
            return {"ok": False, "reason": f"فشل الاتصال بـ HuggingFace: {exc}"}
        name = who.get("name") or who.get("user", {}).get("username") or ""
        auth = who.get("auth", {}) or {}
        token_role = auth.get("accessToken", {}).get("role", "")
        return {
            "ok": True,
            "username": name,
            "type": who.get("type", "user"),
            "token_role": token_role,
            "can_write": token_role in ("write", "fineGrained", ""),
        }

    # ------------------------------------------------------------ scan
    def _registry_metadata(self) -> dict[str, dict]:
        """قراءة registry.json مباشرة — فحص خفيف بدون تحميل checkpoints.

        تعمل مع أو بدون ModelRepository: الملف في models/registry.json دائماً.
        """
        try:
            data = json.loads((get_paths().models / "registry.json").read_text(encoding="utf-8"))
            models = data.get("models")
            return models if isinstance(models, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def scan_assets(self) -> dict[str, Any]:
        """جرد كامل لأصول المشروع حسب الفئات الخمس — سريع (بدون تحميل أوزان)."""
        paths = get_paths()
        registry = self._registry_metadata()

        # ---- models: *.pth + *.index مع بيانات registry إن وجدت
        models_items: list[dict[str, Any]] = []
        for pth in sorted(paths.models.glob("*.pth")):
            index = self._find_local_index(pth)
            meta = registry.get(pth.stem, {})
            models_items.append({
                "name": pth.stem,
                "path": str(pth),
                "kind": "pth",
                "size_bytes": pth.stat().st_size,
                "has_index": index is not None,
                "index_path": str(index) if index else None,
                "index_size_bytes": index.stat().st_size if index else 0,
                "sample_rate": meta.get("sample_rate"),
                "version": meta.get("version"),
                "f0": meta.get("f0"),
                "is_default": pth.stem == get_config().huggingface.local_name,
            })
        extra_indexes = [
            {"name": idx.stem, "path": str(idx), "kind": "index",
             "size_bytes": idx.stat().st_size, "unpaired": True}
            for idx in sorted(paths.models.glob("*.index"))
            if not (paths.models / f"{idx.stem}.pth").is_file()
        ]

        # ---- datasets: مجلدات data/raw/* (كل مجلد = مجموعة بيانات)
        datasets_items: list[dict[str, Any]] = []
        raw_dir = paths.datasets_raw
        if raw_dir.is_dir():
            for d in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
                files = [f for f in d.rglob("*") if f.is_file()]
                total = sum(f.stat().st_size for f in files)
                exts = sorted({f.suffix.lower() for f in files if f.suffix})
                datasets_items.append({
                    "name": d.name,
                    "path": str(d),
                    "files": len(files),
                    "size_bytes": total,
                    "extensions": exts,
                    "audio_files": sum(1 for f in files if f.suffix.lower() in AUDIO_SUFFIXES),
                })

        # ---- docs: ملفات *.md في جذر المشروع
        docs_items = [
            {"name": md.name, "path": str(md), "size_bytes": md.stat().st_size}
            for md in sorted(paths.root.glob("*.md"))
            if md.is_file()
        ]

        # ---- examples: عينات صوتية التقارير + الدفاتر
        examples_items: list[dict[str, Any]] = []
        if paths.root.is_dir():
            for f in sorted(paths.root.glob("reports/**/audio_examples/*")):
                if f.is_file() and f.suffix.lower() in AUDIO_SUFFIXES:
                    examples_items.append({
                        "name": f.name, "path": str(f), "size_bytes": f.stat().st_size,
                        "kind": "audio", "group": f.parent.parent.name,
                    })
            for f in sorted(paths.root.glob("notebooks/*.ipynb")):
                examples_items.append({
                    "name": f.name, "path": str(f), "size_bytes": f.stat().st_size,
                    "kind": "notebook", "group": "notebooks",
                })

        # ---- configs: شجرة configs/ + وصفات best_settings
        configs_items: list[dict[str, Any]] = []
        cfg_dir = paths.root / "configs"
        if cfg_dir.is_dir():
            for f in sorted(p for p in cfg_dir.rglob("*") if p.is_file()):
                configs_items.append({
                    "name": str(f.relative_to(cfg_dir)), "path": str(f),
                    "size_bytes": f.stat().st_size, "kind": "config",
                })
        for f in sorted(paths.root.glob("reports/**/best_settings*.json")):
            if f.is_file():
                configs_items.append({
                    "name": str(f.relative_to(paths.root)), "path": str(f),
                    "size_bytes": f.stat().st_size, "kind": "recipe",
                })

        categories = {
            "models": {"label": TARGET_LABELS_AR["models"], "items": models_items + extra_indexes},
            "datasets": {"label": TARGET_LABELS_AR["datasets"], "items": datasets_items},
            "docs": {"label": TARGET_LABELS_AR["docs"], "items": docs_items},
            "examples": {"label": TARGET_LABELS_AR["examples"], "items": examples_items},
            "configs": {"label": TARGET_LABELS_AR["configs"], "items": configs_items},
        }
        totals = {
            cat: {
                "count": len(data["items"]),
                "size_bytes": sum(i.get("size_bytes", 0) for i in data["items"]),
            }
            for cat, data in categories.items()
        }
        scan = {
            "generated_at": time.time(),
            "categories": categories,
            "totals": totals,
            "total_size_bytes": sum(t["size_bytes"] for t in totals.values()),
        }
        self._last_scan = scan
        return scan

    @staticmethod
    def _find_local_index(pth: Path) -> Path | None:
        exact = pth.with_suffix(".index")
        if exact.is_file():
            return exact
        candidates = sorted(pth.parent.glob(f"{pth.stem}_*.index"))
        return candidates[0] if candidates else None

    # ------------------------------------------------------------ cards
    def _model_facts(self, name: str) -> dict[str, Any]:
        """حقائق النموذج — من registry أولاً ثم فحص checkpoint كامل عند الطلب."""
        facts: dict[str, Any] = {"name": name, "found": False}
        pth = get_paths().models / f"{name}.pth"
        if not pth.is_file():
            return facts
        facts.update({
            "found": True,
            "size_mb": round(pth.stat().st_size / (1024 * 1024), 1),
            "path": str(pth),
        })
        index = self._find_local_index(pth)
        if index is not None:
            facts["index"] = index.name
        meta = self._registry_metadata().get(name, {})
        facts.update({
            "sample_rate": meta.get("sample_rate"),
            "version": meta.get("version"),
            "f0": meta.get("f0"),
            "registered_at": meta.get("registered_at"),
            "notes": meta.get("notes"),
        })
        if self.repository is not None and (meta.get("sample_rate") is None or meta.get("version") is None):
            try:
                info = self.repository.get(name)
                facts.update({
                    "sample_rate": info.sample_rate, "version": info.version,
                    "f0": info.f0, "info": info.info,
                })
            except Exception:
                pass
        return facts

    def build_model_card(self, name: str) -> str:
        """بطاقة نموذج بمعيار HuggingFace — YAML frontmatter + توثيق عربي."""
        facts = self._model_facts(name)
        if not facts.get("found"):
            raise ValueError(f"النموذج غير موجود محلياً: {name}")
        cfg = get_config().huggingface
        is_default = name == cfg.local_name
        sr = facts.get("sample_rate")
        sr_text = f"{sr // 1000} kHz" if isinstance(sr, int) and sr else "غير معروف"
        version = facts.get("version") or "غير معروف"
        f0 = facts.get("f0")
        f0_text = "مدعوم (تحويل النغمة)" if f0 else "غير مدعوم" if f0 is False else "غير معروف"

        lines: list[str] = []
        lines.append("---")
        lines.append("language:")
        lines.append("  - ar")
        lines.append(f"license: {DEFAULT_LICENSE}")
        lines.append("tags:")
        for tag in ("rvc", "voice-conversion", "voice-cloning", "arabic", "iraqi", "voicecall"):
            lines.append(f"- {tag}")
        lines.append("pipeline_tag: audio-to-audio")
        lines.append("---")
        lines.append("")
        lines.append(f"# نموذج {name} — استوديو الصوت العراقي (VoiceCall)")
        lines.append("")
        lines.append(
            f"نموذج تحويل صوت RVC {'v2' if version == 'v2' else version} مدرَّب ضمن منصة "
            "استوديو الصوت العراقي — منصة تحويل صوت عراقية متخصصة تعمل محلياً بالكامل."
        )
        lines.append("")
        lines.append("## نظرة عامة")
        lines.append("")
        lines.append("| الخاصية | القيمة |")
        lines.append("| --- | --- |")
        lines.append(f"| معدل العينة | {sr_text} |")
        lines.append(f"| إصدار البنية | {version} |")
        lines.append(f"| دعم النغمة (f0) | {f0_text} |")
        lines.append(f"| حجم الأوزان | {facts.get('size_mb', 0)} MB |")
        index = facts.get("index")
        lines.append(f"| فهرس FAISS | {index if index else 'غير مقترن'} |")
        if is_default:
            lines.append("| الدور | النموذج الافتراضي للمنصة |")
        lines.append("")
        lines.append("## الاستخدام")
        lines.append("")
        lines.append("### عبر أداة المزامنة المرفقة (الموصى به)")
        lines.append("")
        lines.append("```bash")
        lines.append("python tools/hf_sync.py pull --repo <user>/<repo> --targets models")
        lines.append("```")
        lines.append("")
        lines.append("### عبر مكتبة huggingface_hub مباشرة")
        lines.append("")
        lines.append("```python")
        lines.append("from huggingface_hub import hf_hub_download")
        lines.append("")
        lines.append("model = hf_hub_download(repo_id=\"<user>/<repo>\",")
        lines.append(f"                      filename=\"models/{name}/model.pth\")")
        if index:
            lines.append("index = hf_hub_download(repo_id=\"<user>/<repo>\",")
            lines.append(f"                        filename=\"models/{name}/index.index\")")
        lines.append("```")
        lines.append("")
        lines.append("## المعاملات الموصى بها")
        lines.append("")
        rec_index = cfg.recommended_index_rate if is_default else 0.75
        rec_f0 = cfg.recommended_f0_method if is_default else "rmvpe"
        rec_rms = cfg.recommended_rms_mix_rate if is_default else 0.25
        lines.append("| المعامل | القيمة الموصى بها |")
        lines.append("| --- | --- |")
        lines.append(f"| طريقة استخراج النغمة (f0_method) | {rec_f0} |")
        lines.append(f"| نسبة الفهرس (index_rate) | {rec_index} |")
        lines.append(f"| مزج الطاقة (rms_mix_rate) | {rec_rms} |")
        lines.append(f"| انزياح النغمة (pitch_shift) | 0 (مطابقة تلقائية) |")
        lines.append("")
        lines.append("> هذه نقاط انطلاق — شغّل «التحسين الذكي» في المنصة لضبطها لهذا النموذج تلقائياً.")
        lines.append("")
        notes = facts.get("notes")
        if notes:
            lines.append("## ملاحظات")
            lines.append("")
            lines.append(str(notes))
            lines.append("")
        lines.append("## القيود والاستخدام الأخلاقي")
        lines.append("")
        lines.append(
            "هذا النموذج مخصص لتحويل الصوت لأغراض مشروعة فقط: إنتاج المحتوى بأصوات "
            "تملك حق استخدامها، الدبلجة، خصوصية الصوت، والتجارب البحثية. لا تستخدمه "
            "انتحالاً أو خداعاً — أنت مسؤول عن الاستخدام."
        )
        lines.append("")
        lines.append("## الترخيص")
        lines.append("")
        lines.append("MIT — نفس ترخيص المنصة الأم (استوديو الصوت العراقي / VoiceCall).")
        lines.append("")
        return "\n".join(lines)

    def build_dataset_card(self, name: str) -> str:
        """بطاقة مجموعة بيانات بمعيار HuggingFace Datasets."""
        d = get_paths().datasets_raw / name
        if not d.is_dir():
            raise ValueError(f"مجموعة البيانات غير موجودة: {name}")
        files = [f for f in d.rglob("*") if f.is_file()]
        total = sum(f.stat().st_size for f in files)
        exts = sorted({f.suffix.lower() for f in files if f.suffix})
        audio_count = sum(1 for f in files if f.suffix.lower() in AUDIO_SUFFIXES)

        lines: list[str] = []
        lines.append("---")
        lines.append("language:")
        lines.append("  - ar")
        lines.append(f"license: {DEFAULT_LICENSE}")
        lines.append("task_categories:")
        lines.append("- audio-to-audio")
        lines.append("tags:")
        for tag in ("audio", "speech", "rvc", "voice-cloning", "arabic", "iraqi", "voicecall"):
            lines.append(f"- {tag}")
        lines.append("---")
        lines.append("")
        lines.append(f"# مجموعة بيانات {name} — استوديو الصوت العراقي")
        lines.append("")
        lines.append("مجموعة صوتية لتدريب نماذج RVC ضمن منصة استوديو الصوت العراقي — "
                     "تُرفع مضغوطة (zip) وتُفك تلقائياً عند المزامنة.")
        lines.append("")
        lines.append("## المحتوى")
        lines.append("")
        lines.append("| الخاصية | القيمة |")
        lines.append("| --- | --- |")
        lines.append(f"| عدد الملفات | {len(files)} |")
        lines.append(f"| ملفات صوتية | {audio_count} |")
        lines.append(f"| الحجم (غير مضغوط) | {total / (1024 * 1024):.1f} MB |")
        lines.append(f"| الصيغ | {', '.join(exts) if exts else '—'} |")
        lines.append("")
        lines.append("## الاستخدام")
        lines.append("")
        lines.append("```bash")
        lines.append("python tools/hf_sync.py pull --repo <user>/<repo> --targets datasets")
        lines.append("```")
        lines.append("")
        lines.append("## المصدر والملكية")
        lines.append("")
        lines.append(
            "يجب أن تكون جميع التسجيلات مملوكة أو مرخّصة لصاحب المشروع — لا ترفع "
            "أصواتاً لا تملك حق استخدامها. راجع «القيود والاستخدام الأخلاقي» في README المشروع."
        )
        lines.append("")
        lines.append(f"## الترخيص\n\n{DEFAULT_LICENSE.upper()}")
        lines.append("")
        return "\n".join(lines)

    def build_repo_readme(self) -> str:
        """بطاقة المشروع (README المستودع) — الهوية الكاملة مع دليل كل بيئة."""
        scan = self._last_scan or self.scan_assets()
        totals = scan["totals"]

        lines: list[str] = []
        lines.append("---")
        lines.append("language:")
        lines.append("  - ar")
        lines.append(f"license: {DEFAULT_LICENSE}")
        lines.append("tags:")
        for tag in ("rvc", "voice-conversion", "voice-cloning", "arabic", "iraqi",
                    "voicecall", "iraqi-voice-studio"):
            lines.append(f"- {tag}")
        lines.append("pipeline_tag: audio-to-audio")
        lines.append("---")
        lines.append("")
        lines.append("# أصول استوديو الصوت العراقي — VoiceCall Assets")
        lines.append("")
        lines.append(
            f"مستودع أصول منصة [استوديو الصوت العراقي (VoiceCall)]"
            "(https://github.com/Alqudimi/VoiceCall) — منصة تحويل صوت RVC v2 "
            "متخصصة بالصوت العراقي تعمل محلياً بالكامل: تدريب، تحويل ملفات، "
            "بث لحظي، وتحسين ذكي لمعاملات الصوت."
        )
        lines.append("")
        lines.append(f"**إصدار المنصة عند الرفع:** {__version__}")
        lines.append("")
        lines.append("## محتويات المستودع")
        lines.append("")
        lines.append("| المسار | المحتوى |")
        lines.append("| --- | --- |")
        if totals["models"]["count"]:
            lines.append(f"| `models/<name>/` | النماذج ({totals['models']['count']} عنصر) — model.pth + index.index + بطاقة النموذج |")
            lines.append("| `best/` | نسخة النموذج الافتراضي بالتخطيط المتوافق مع أداة التنزيل الافتراضية |")
        if totals["datasets"]["count"]:
            lines.append(f"| `datasets/` | مجموعات البيانات ({totals['datasets']['count']}) مضغوطة zip — في مستودع بيانات منفصل عند تفعيل الفصل |")
        if totals["docs"]["count"]:
            lines.append(f"| `docs/` | التوثيقات ({totals['docs']['count']} ملف) |")
        if totals["examples"]["count"]:
            lines.append(f"| `examples/` | أمثلة صوتية ودفاتر تشغيل ({totals['examples']['count']}) |")
        if totals["configs"]["count"]:
            lines.append(f"| `configs/` | الإعدادات ووصفات التدريب ({totals['configs']['count']}) |")
        lines.append("| `metadata/manifest.json` | بيان كل ملف مرفوع: المسار والحجم والبصمة |")
        lines.append("")
        lines.append("## المزامنة إلى بيئتك")
        lines.append("")
        lines.append("أداة `tools/hf_sync.py` المرفقة بالمستودع المصدر تزامن كل شيء بأمر واحد:")
        lines.append("")
        lines.append("```bash")
        lines.append("git clone https://github.com/Alqudimi/VoiceCall.git && cd VoiceCall")
        lines.append("python tools/hf_sync.py pull --repo <user>/<repo> --targets all")
        lines.append("```")
        lines.append("")
        lines.append("### الأوامر لكل بيئة")
        for env_id in ENV_IDS:
            guide = render_guide(env_id, "<user>/<repo>")
            lines.append("")
            lines.append(f"#### {guide['label_ar']}")
            lines.append("")
            lines.append("```" + ("powershell" if env_id == "windows" else "bash"))
            lines.append(guide["pull_snippet"])
            lines.append("```")
        lines.append("")
        lines.append("## القيود والاستخدام الأخلاقي")
        lines.append("")
        lines.append(
            "كل الأصوات في هذه الأصول يجب أن تكون مملوكة أو مرخّصة — المنصة تذكّر "
            "دائماً بموافقة مالك الصوت قبل أي رفع أو تدريب. لا تستخدم التحويل "
            "انتحالاً أو خداعاً."
        )
        lines.append("")
        lines.append("## الترخيص")
        lines.append("")
        lines.append(f"{DEFAULT_LICENSE.upper()} — راجع ملف LICENSE في المستودع المصدر.")
        lines.append("")
        return "\n".join(lines)

    # ------------------------------------------------------------ planning
    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(_SHA_CHUNK), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _build_push_plan(self, repo_id: str, targets: list[str], *,
                         checksums: bool = False,
                         separate_dataset_repo: bool = True) -> dict[str, Any]:
        """بناء خطة الرفع الكاملة — mapping مسار محلي ← مسار في المستودع."""
        paths = get_paths()
        cfg = get_config().huggingface
        scan = self.scan_assets()
        files: list[dict[str, Any]] = []
        dataset_repo_id = ""

        if "models" in targets:
            for item in scan["categories"]["models"]["items"]:
                if item.get("unpaired"):
                    files.append({
                        "path_in_repo": f"models/{item['name']}/index.index",
                        "source": item["path"], "size_bytes": item["size_bytes"],
                        "category": "models",
                        "sha256": self._sha256(Path(item["path"])) if checksums else None,
                    })
                    continue
                name = item["name"]
                files.append({
                    "path_in_repo": f"models/{name}/model.pth",
                    "source": item["path"], "size_bytes": item["size_bytes"],
                    "category": "models",
                    "sha256": self._sha256(Path(item["path"])) if checksums else None,
                })
                if item.get("has_index") and item.get("index_path"):
                    files.append({
                        "path_in_repo": f"models/{name}/index.index",
                        "source": item["index_path"],
                        "size_bytes": item["index_size_bytes"],
                        "category": "models",
                        "sha256": self._sha256(Path(item["index_path"])) if checksums else None,
                    })
                files.append({
                    "path_in_repo": f"models/{name}/README.md",
                    "source": None, "size_bytes": 0, "category": "card",
                    "text": self.build_model_card(name),
                })
                if item.get("is_default") and item.get("has_index"):
                    # مرآة متوافقة مع أداة التنزيل الافتراضية (best/model.pth)
                    files.append({
                        "path_in_repo": "best/model.pth", "source": item["path"],
                        "size_bytes": item["size_bytes"], "category": "models",
                        "sha256": self._sha256(Path(item["path"])) if checksums else None,
                    })
                    files.append({
                        "path_in_repo": "best/index.index", "source": item["index_path"],
                        "size_bytes": item["index_size_bytes"], "category": "models",
                        "sha256": self._sha256(Path(item["index_path"])) if checksums else None,
                    })

        if "docs" in targets:
            for item in scan["categories"]["docs"]["items"]:
                files.append({
                    "path_in_repo": f"docs/{item['name']}",
                    "source": item["path"], "size_bytes": item["size_bytes"],
                    "category": "docs",
                    "sha256": self._sha256(Path(item["path"])) if checksums else None,
                })

        if "examples" in targets:
            for item in scan["categories"]["examples"]["items"]:
                rel = Path(item["path"]).relative_to(paths.root)
                files.append({
                    "path_in_repo": f"examples/{rel.as_posix()}",
                    "source": item["path"], "size_bytes": item["size_bytes"],
                    "category": "examples",
                    "sha256": self._sha256(Path(item["path"])) if checksums else None,
                })

        if "configs" in targets:
            cfg_dir = paths.root / "configs"
            for item in scan["categories"]["configs"]["items"]:
                source = Path(item["path"])
                if item["kind"] == "config":
                    rel = source.relative_to(cfg_dir)
                else:
                    rel = source.relative_to(paths.root)
                files.append({
                    "path_in_repo": f"configs/{rel.as_posix()}",
                    "source": item["path"], "size_bytes": item["size_bytes"],
                    "category": "configs",
                    "sha256": self._sha256(source) if checksums else None,
                })

        # مجموعات البيانات: تُضغط zip قبل الرفع (أفضل ممارسة لآلاف الملفات الصغيرة)
        dataset_files: list[dict[str, Any]] = []
        if "datasets" in targets and scan["categories"]["datasets"]["items"]:
            staging = paths.cache / "hf_staging"
            staging.mkdir(parents=True, exist_ok=True)
            for item in scan["categories"]["datasets"]["items"]:
                zip_path = staging / f"{item['name']}.zip"
                with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                    for f in sorted(Path(item["path"]).rglob("*")):
                        if f.is_file():
                            zf.write(f, arcname=f.relative_to(Path(item["path"])))
                dataset_files.append({
                    "path_in_repo": f"datasets/{item['name']}.zip",
                    "source": str(zip_path), "size_bytes": zip_path.stat().st_size,
                    "category": "datasets", "dataset_name": item["name"],
                    "dataset_files": item["files"],
                    "sha256": self._sha256(zip_path) if checksums else None,
                })
            if separate_dataset_repo:
                dataset_repo_id = self._dataset_repo_id(repo_id)
            else:
                files.extend(dataset_files)
                dataset_files = []

        if not files and not dataset_files:
            raise ValueError(
                "لا توجد أصول محلية قابلة للرفع ضمن الأهداف المختارة — "
                "درّب نموذجاً أو أضف بيانات أولاً"
            )

        # بطاقة المشروع تُرفع دائماً — هي هوية المستودع
        readme = self.build_repo_readme()
        files.append({
            "path_in_repo": "README.md", "source": None, "size_bytes": len(readme.encode("utf-8")),
            "category": "card", "text": readme,
        })

        manifest = {
            "app_version": __version__,
            "generated_at": time.time(),
            "targets": list(targets),
            "layout": {
                "models": "models/<name>/{model.pth,index.index,README.md}",
                "datasets": "datasets/<name>.zip (مضغوطة)",
                "docs": "docs/<file>.md",
                "examples": "examples/<report>/<file>",
                "configs": "configs/<file>",
                "compat": "best/{model.pth,index.index} — مرآة النموذج الافتراضي",
            },
            "files": [
                {
                    "path_in_repo": f["path_in_repo"], "size_bytes": f["size_bytes"],
                    "category": f["category"], "sha256": f.get("sha256"),
                }
                for f in files + dataset_files
            ],
        }
        manifest_text = json.dumps(manifest, ensure_ascii=False, indent=2)
        files.append({
            "path_in_repo": "metadata/manifest.json", "source": None,
            "size_bytes": len(manifest_text.encode("utf-8")), "category": "card",
            "text": manifest_text,
        })

        repos: list[dict[str, Any]] = [
            {"repo_id": repo_id, "repo_type": "model", "files": files},
        ]
        if dataset_repo_id and dataset_files:
            repos.append({
                "repo_id": dataset_repo_id, "repo_type": "dataset", "files": dataset_files,
            })

        return {
            "repo_id": repo_id,
            "repos": repos,
            "files": files + dataset_files,
            "total_files": len(files) + len(dataset_files),
            "total_bytes": sum(f["size_bytes"] for f in files + dataset_files),
            "checksums": checksums,
            "manifest": manifest,
        }

    @staticmethod
    def _dataset_repo_id(repo_id: str) -> str:
        base = repo_id.split("/")[1] if "/" in repo_id else repo_id
        if base.endswith("-data"):
            return repo_id
        return f"{repo_id}-data" if "/" in repo_id else f"{repo_id}-data"

    # ------------------------------------------------------------ push
    def start_push(self, repo_id: str, targets: list[str] | str | None = None, *,
                   private: bool = True, dry_run: bool = False,
                   checksums: bool = False,
                   separate_dataset_repo: bool = True) -> dict[str, Any]:
        """بدء مهمة رفع — أو محاكاة كاملة عند dry_run (بدون شبكة أو توكن)."""
        repo_id = validate_repo_id(repo_id)
        targets = normalize_targets(targets)
        with self._lock:
            if self._push_thread is not None and self._push_thread.is_alive():
                return {"started": False, "message": "مهمة رفع أخرى تعمل حالياً — انتظر اكتمالها"}
        if dry_run:
            pass  # المحاكاة لا تحتاج توكن ولا شبكة
        elif not self.token_configured():
            # فحص التوكن قبل أي عمل — رسالة واضحة بدل فشل متأخر
            raise RuntimeError(
                "توكن HuggingFace غير مضبوط — لا يمكن الرفع. أضف RVC_HF_TOKEN/HF_TOKEN "
                "كمتغير بيئة أو نفّذ huggingface-cli login"
            )
        plan = self._build_push_plan(
            repo_id, targets, checksums=checksums,
            separate_dataset_repo=separate_dataset_repo,
        )
        job = HFJob(
            id=uuid.uuid4().hex[:12], kind="push", repo_id=repo_id, targets=targets,
            dry_run=dry_run, private=private, checksums=checksums,
            separate_dataset_repo=separate_dataset_repo, plan=plan,
        )
        if dry_run:
            job.state = "done"
            job.phase = "محاكاة مكتملة"
            job.progress = 1.0
            job.started_at = job.finished_at = time.time()
            job.result = {
                "dry_run": True,
                "repos": [
                    {"repo_id": r["repo_id"], "repo_type": r["repo_type"],
                     "files": len(r["files"])}
                    for r in plan["repos"]
                ],
                "plan_preview": [
                    {"path_in_repo": f["path_in_repo"], "size_bytes": f["size_bytes"],
                     "category": f["category"]}
                    for f in plan["files"]
                ],
                "manifest": plan["manifest"],
            }
            self._record(job)
            return {"started": True, "dry_run": True, "job": job.to_dict()}
        self._record(job)
        self._push_thread = threading.Thread(
            target=self._push_worker, args=(job,), name=f"hf-unit-push:{job.id}", daemon=True,
        )
        self._push_thread.start()
        return {"started": True, "dry_run": False, "job": job.to_dict()}

    def _push_worker(self, job: HFJob) -> None:
        try:
            self._update(job, state="running", phase="الاتصال بـ HuggingFace",
                         started_at=time.time(), progress=0.05)
            HfApi, CommitOperationAdd = self._import_hub()
            api = self._make_api()

            repo_id = job.repo_id
            if "/" not in repo_id:
                who = api.whoami() or {}
                namespace = who.get("name") or who.get("user", {}).get("username")
                if not namespace:
                    raise RuntimeError("تعذّر تحديد اسم حسابك من HuggingFace لتكملة المعرّف — استخدم الصيغة user/repo")
                repo_id = f"{namespace}/{repo_id}"
                self._update(job, repo_id=repo_id, phase=f"المعرّف المكتمل: {repo_id}")

            for r_idx, repo_spec in enumerate(job.plan["repos"]):
                self._update(job, phase=f"تهيئة المستودع {repo_spec['repo_id']}",
                             progress=0.1 + 0.1 * r_idx)
                api.create_repo(
                    repo_id=repo_spec["repo_id"], repo_type=repo_spec["repo_type"],
                    private=job.private, exist_ok=True,
                )
                operations = []
                ops_total = len(repo_spec["files"])
                for f_idx, f in enumerate(repo_spec["files"]):
                    if f.get("text") is not None:
                        operations.append(CommitOperationAdd(
                            path_in_repo=f["path_in_repo"],
                            path_or_fileobj=f["text"].encode("utf-8"),
                        ))
                    else:
                        operations.append(CommitOperationAdd(
                            path_in_repo=f["path_in_repo"],
                            path_or_fileobj=f["source"],
                        ))
                    self._update(
                        job,
                        phase=f"تجهيز الملفات ({f_idx + 1}/{ops_total}) — {f['path_in_repo']}",
                        progress=0.2 + 0.6 * ((r_idx + (f_idx + 1) / max(ops_total, 1))
                                              / len(job.plan["repos"])),
                    )
                self._update(job, phase=f"تنفيذ الرفع الذرّي إلى {repo_spec['repo_id']} "
                                       f"({ops_total} ملف)", progress=0.85)
                api.create_commit(
                    repo_id=repo_spec["repo_id"], repo_type=repo_spec["repo_type"],
                    operations=operations,
                    commit_message=f"VoiceCall {__version__}: {', '.join(job.targets)} "
                                   f"(وحدة HuggingFace)",
                )
            self._update(
                job, state="done", phase="اكتمل الرفع", progress=1.0,
                finished_at=time.time(),
                result={
                    "urls": [f"https://huggingface.co/{r['repo_id']}" for r in job.plan["repos"]],
                    "repos": [
                        {"repo_id": r["repo_id"], "repo_type": r["repo_type"],
                         "files": len(r["files"])}
                        for r in job.plan["repos"]
                    ],
                    "total_files": job.plan["total_files"],
                    "total_bytes": job.plan["total_bytes"],
                    "manifest_url": f"https://huggingface.co/{repo_id}/blob/main/metadata/manifest.json",
                },
            )
            logger.info("HF unit push done: %s (%s files)", repo_id, job.plan["total_files"])
        except Exception as exc:  # noqa: BLE001 — يُعرض للواجهة ولا يُسقط الخيط
            logger.exception("HF unit push failed")
            self._update(job, state="error", error=str(exc), finished_at=time.time(),
                         phase="فشل الرفع")

    # ------------------------------------------------------------ pull
    def start_pull(self, repo_id: str, targets: list[str] | str | None = None, *,
                   env: str | None = None, dest: str | None = None) -> dict[str, Any]:
        """بدء مهمة مزامنة (سحب) من HuggingFace إلى البيئة الحالية."""
        repo_id = validate_repo_id(repo_id)
        targets = normalize_targets(targets)
        if env is not None and env not in ENV_IDS:
            raise ValueError(f"بيئة غير معروفة: {env}")
        with self._lock:
            if self._pull_thread is not None and self._pull_thread.is_alive():
                return {"started": False, "message": "مهمة مزامنة أخرى تعمل حالياً — انتظر اكتمالها"}
        if not self.token_configured():
            raise RuntimeError(
                "توكن HuggingFace غير مضبوط — لا يمكن السحب من مستودعات خاصة. "
                "أضف RVC_HF_TOKEN/HF_TOKEN أو نفّذ huggingface-cli login"
            )
        paths = get_paths()
        destination = Path(dest).expanduser() if dest else paths.root
        job = HFJob(
            id=uuid.uuid4().hex[:12], kind="pull", repo_id=repo_id, targets=targets,
            env=env or detect_environment(), dest=str(destination),
        )
        self._record(job)
        self._pull_thread = threading.Thread(
            target=self._pull_worker, args=(job,), name=f"hf-unit-pull:{job.id}", daemon=True,
        )
        self._pull_thread.start()
        return {"started": True, "job": job.to_dict()}

    def _pull_worker(self, job: HFJob) -> None:
        try:
            self._update(job, state="running", phase="الاتصال بـ HuggingFace",
                         started_at=time.time(), progress=0.05)
            _, _ = self._import_hub()
            from huggingface_hub import snapshot_download

            token = self.resolve_token()
            destination = Path(job.dest)
            patterns: list[str] = []
            for t in job.targets:
                patterns.extend(TARGET_PATTERNS[t])
            self._update(job, phase="تنزيل الأصول (snapshot_download)", progress=0.3)
            snapshot_download(
                repo_id=job.repo_id, repo_type="model",
                allow_patterns=patterns + ["metadata/manifest.json"],
                local_dir=str(destination), token=token,
            )
            self._update(job, phase="تجهيز الأصول المنزّلة", progress=0.75)

            registered: list[str] = []
            extracted: list[str] = []
            paths = get_paths()

            # فك ضغط مجموعات البيانات إلى data/raw/<name>/
            if "datasets" in job.targets:
                for zip_path in sorted((destination / "datasets").glob("*.zip")):
                    target_dir = paths.datasets_raw / zip_path.stem
                    target_dir.mkdir(parents=True, exist_ok=True)
                    with zipfile.ZipFile(zip_path) as zf:
                        zf.extractall(target_dir)
                    zip_path.unlink()
                    extracted.append(zip_path.stem)

            # تسجيل النماذج المسحوبة في السجل المحلي
            if "models" in job.targets and self.repository is not None:
                for model_dir in sorted((destination / "models").glob("*/")):
                    pth = model_dir / "model.pth"
                    if pth.is_file():
                        try:
                            self.repository.register(pth, f"{model_dir.name}.pth")
                            index = model_dir / "index.index"
                            if index.is_file():
                                self.repository.register_index(index, model_dir.name)
                            registered.append(model_dir.name)
                        except Exception as exc:  # noqa: BLE001 — التسجيل أفضل جهد
                            logger.warning("register pulled model %s failed: %s",
                                           model_dir.name, exc)
                best = destination / "best" / "model.pth"
                if best.is_file():
                    repo_stem = job.repo_id.split("/")[-1]
                    try:
                        self.repository.register(best, f"{repo_stem}_best.pth")
                        best_index = destination / "best" / "index.index"
                        if best_index.is_file():
                            self.repository.register_index(best_index, f"{repo_stem}_best")
                        registered.append(f"{repo_stem}_best")
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("register best model failed: %s", exc)

            self._update(
                job, state="done", phase="اكتملت المزامنة", progress=1.0,
                finished_at=time.time(),
                result={
                    "destination": str(destination),
                    "models_registered": registered,
                    "datasets_extracted": extracted,
                    "patterns": patterns,
                },
            )
            logger.info("HF unit pull done: %s → %s", job.repo_id, destination)
        except Exception as exc:  # noqa: BLE001
            logger.exception("HF unit pull failed")
            self._update(job, state="error", error=str(exc), finished_at=time.time(),
                         phase="فشلت المزامنة")

    # ------------------------------------------------------------ remote
    def list_remote(self, repo_id: str, repo_type: str = "model") -> dict[str, Any]:
        """عرض ملفات مستودع بعيد — بدون تنزيل."""
        repo_id = validate_repo_id(repo_id)
        if repo_type not in ("model", "dataset", "space"):
            raise ValueError("repo_type يجب أن يكون model أو dataset أو space")
        api = self._make_api()
        try:
            files = sorted(api.list_repo_files(repo_id=repo_id, repo_type=repo_type))
        except Exception as exc:
            return {"ok": False, "repo_id": repo_id, "error": str(exc)}
        return {
            "ok": True, "repo_id": repo_id, "repo_type": repo_type,
            "files": files, "count": len(files),
            "url": f"https://huggingface.co/{repo_id}",
        }

    # ------------------------------------------------------------ jobs
    def _record(self, job: HFJob) -> None:
        with self._lock:
            self._jobs[job.id] = job
            self._order.append(job.id)
            while len(self._order) > MAX_JOBS_KEPT:
                oldest = self._order.pop(0)
                self._jobs.pop(oldest, None)
        self._emit(job)

    def _update(self, job: HFJob, **kwargs: Any) -> None:
        for key, value in kwargs.items():
            setattr(job, key, value)
        self._emit(job)

    def _emit(self, job: HFJob) -> None:
        try:
            global_bus().publish(JOB_EVENT_TOPIC, job.to_dict())
        except Exception:  # noqa: BLE001 — الناقل لا يعطل المهام
            pass

    def jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            ordered = [self._jobs[jid] for jid in self._order if jid in self._jobs]
        return [j.to_dict() for j in reversed(ordered)]

    def active_job(self) -> dict[str, Any] | None:
        with self._lock:
            for jid in reversed(self._order):
                job = self._jobs.get(jid)
                if job and job.state in ("queued", "running"):
                    return job.to_dict()
        return None

    # ------------------------------------------------------------ status
    def status(self) -> dict[str, Any]:
        paths = get_paths()
        scan = self._last_scan
        return {
            "unit_version": 1,
            "app_version": __version__,
            "token_configured": self.token_configured(),
            "hub_library_available": self.hub_library_available(),
            "default_repo": get_config().huggingface.repo_id,
            "detected_env": detect_environment(),
            "supported_envs": list(ENV_IDS),
            "targets": list(TARGETS),
            "target_labels": TARGET_LABELS_AR,
            "models_dir": str(paths.models),
            "datasets_dir": str(paths.datasets_raw),
            "last_scan_at": scan.get("generated_at") if scan else None,
            "active_job": self.active_job(),
            "jobs_count": len(self.jobs()),
        }
