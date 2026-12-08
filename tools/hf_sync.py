#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""أداة مزامنة HuggingFace المستقلة — تعمل بدون خادم وبدون تثبيت الحزمة.

مصممة لتكون أول ما تشغّله على استنساخ جديد في Colab أو Kaggle أو أي نظام
تشغيل: تجرد الأصول، ترفعها إلى مستودع HuggingFace بتنسيق المنصة الرسمي،
وتسحبها من المستودع إلى البيئة الحالية — كل ذلك بأوامر بسيطة.

الأوامر:
    doctor   فحص البيئة: بايثون، المكتبة، التوكن، القرص، GPU
    scan     جرد الأصول المحلية القابلة للرفع
    push     رفع أهداف إلى مستودع HuggingFace (رفع ذرّي واحد لكل مستودع)
    pull     سحب أهداف من مستودع إلى المجلد المحلي + فك مجموعات البيانات
    envs     عرض أدلة البيئات الخمس بأوامرها الجاهزة

أمثلة:
    python tools/hf_sync.py doctor
    python tools/hf_sync.py push --repo myuser/VoiceCall-assets --dry-run
    python tools/hf_sync.py push --repo myuser/VoiceCall-assets --targets models,docs
    python tools/hf_sync.py pull --repo myuser/VoiceCall-assets --targets all
    python tools/hf_sync.py envs --env colab --repo myuser/VoiceCall-assets

ملاحظة: عند تثبيت الحزمة (pip install -e .) تعمل الأداة بالوضع الغني —
بطاقات نموذج كاملة وتسجيل النماذج المسحوبة في سجل المنصة تلقائياً.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
import time
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TARGETS = ("models", "datasets", "docs", "examples", "configs")
ENV_CHOICES = ["colab", "kaggle", "ubuntu", "windows", "macos"]
AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".opus", ".aac", ".wma"}
TARGET_PATTERNS = {
    "models": ["models/*", "best/*"],
    "datasets": ["datasets/*"],
    "docs": ["docs/*"],
    "examples": ["examples/*"],
    "configs": ["configs/*"],
}

OK, WARN, ERR, INFO = "[OK]", "[تنبيه]", "[خطأ]", "[معلومة]"


def say(level: str, message: str) -> None:
    print(f"{level} {message}", flush=True)


# ------------------------------------------------------------------ imports
def load_envs():
    """تحميل وحدة البيئات الصرفة — من الحزمة المثبتة أو مباشرة من المصدر."""
    try:
        from rvc_platform.application import hf_envs

        return hf_envs, True
    except ImportError:
        pass
    src = REPO_ROOT / "src" / "rvc_platform" / "application" / "hf_envs.py"
    if not src.is_file():
        say(ERR, f"ملف البيئات مفقود: {src}")
        sys.exit(1)
    import importlib.util

    spec = importlib.util.spec_from_file_location("hf_envs_standalone", src)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, False


def ensure_hub(auto_install: bool) -> bool:
    """استيراد huggingface_hub أو تثبيتها عند الطلب."""
    try:
        import huggingface_hub  # noqa: F401

        return True
    except ImportError:
        pass
    if not auto_install:
        say(ERR, "مكتبة huggingface_hub غير مثبتة — ثبّتها بـ:")
        say(ERR, "    pip install huggingface_hub")
        say(ERR, "أو مرّر --auto-install لتثبيتها الآن تلقائياً")
        return False
    say(INFO, "تثبيت huggingface_hub تلقائياً…")
    import subprocess

    code = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"],
    ).returncode
    if code != 0:
        say(ERR, "فشل تثبيت huggingface_hub")
        return False
    return True


def resolve_token(explicit: str | None) -> str | None:
    if explicit and explicit.strip():
        return explicit.strip()
    for env in ("RVC_HF_TOKEN", "HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        value = os.environ.get(env, "").strip()
        if value:
            return value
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


def rich_unit():
    """الوضع الغني: خدمة HFUnit الكاملة إن كانت الحزمة مثبتة."""
    try:
        from rvc_platform.application.hf_unit import HFUnit
        from rvc_platform.infrastructure.persistence.model_repository import ModelRepository

        return HFUnit(repository=ModelRepository())
    except Exception:
        return None


# ------------------------------------------------------------------ scan
def standalone_scan(root: Path) -> dict:
    """جرد نظام ملفات فقط — نفس فئات الوحدة الخمس، بدون أي اعتماديات."""
    models_items = []
    models_dir = root / "models"
    if models_dir.is_dir():
        for pth in sorted(models_dir.glob("*.pth")):
            index = pth.with_suffix(".index")
            models_items.append({
                "name": pth.stem, "path": str(pth), "size_bytes": pth.stat().st_size,
                "has_index": index.is_file(),
                "index_path": str(index) if index.is_file() else None,
                "index_size_bytes": index.stat().st_size if index.is_file() else 0,
            })
        for idx in sorted(models_dir.glob("*.index")):
            if not (models_dir / f"{idx.stem}.pth").is_file():
                models_items.append({
                    "name": idx.stem, "path": str(idx), "size_bytes": idx.stat().st_size,
                    "has_index": False, "index_path": None, "index_size_bytes": 0,
                    "unpaired": True,
                })

    datasets_items = []
    raw = root / "data" / "raw"
    if raw.is_dir():
        for d in sorted(p for p in raw.iterdir() if p.is_dir()):
            files = [f for f in d.rglob("*") if f.is_file()]
            datasets_items.append({
                "name": d.name, "path": str(d), "files": len(files),
                "size_bytes": sum(f.stat().st_size for f in files),
                "extensions": sorted({f.suffix.lower() for f in files if f.suffix}),
            })

    docs_items = [
        {"name": md.name, "path": str(md), "size_bytes": md.stat().st_size}
        for md in sorted(root.glob("*.md")) if md.is_file()
    ]
    examples_items = []
    for f in sorted(root.glob("reports/**/audio_examples/*")):
        if f.is_file() and f.suffix.lower() in AUDIO_SUFFIXES:
            examples_items.append({"name": f.name, "path": str(f),
                                   "size_bytes": f.stat().st_size})
    for f in sorted(root.glob("notebooks/*.ipynb")):
        examples_items.append({"name": f.name, "path": str(f),
                               "size_bytes": f.stat().st_size})
    configs_items = []
    cfg_dir = root / "configs"
    if cfg_dir.is_dir():
        for f in sorted(p for p in cfg_dir.rglob("*") if p.is_file()):
            configs_items.append({"name": str(f.relative_to(cfg_dir)), "path": str(f),
                                  "size_bytes": f.stat().st_size})
    for f in sorted(root.glob("reports/**/best_settings*.json")):
        if f.is_file():
            configs_items.append({"name": str(f.relative_to(root)), "path": str(f),
                                  "size_bytes": f.stat().st_size})

    categories = {
        "models": models_items, "datasets": datasets_items, "docs": docs_items,
        "examples": examples_items, "configs": configs_items,
    }
    return {
        "categories": categories,
        "totals": {k: {"count": len(v),
                       "size_bytes": sum(i.get("size_bytes", 0) for i in v)}
                   for k, v in categories.items()},
    }


def normalize_targets(raw: str | None) -> list[str]:
    if not raw:
        return list(TARGETS)
    out: list[str] = []
    for t in (x.strip().lower() for x in raw.split(",")):
        if t == "all":
            out.extend(x for x in TARGETS if x not in out)
        elif t in TARGETS and t not in out:
            out.append(t)
    if not out:
        say(ERR, f"أهداف غير صالحة — المسموح: {', '.join(TARGETS)} أو all")
        sys.exit(2)
    return out


def fmt_mb(n: float) -> str:
    return f"{n / (1024 * 1024):.1f} MB"


# ------------------------------------------------------------------ commands
def cmd_doctor(args) -> int:
    envs, from_pkg = load_envs()
    detected = envs.detect_environment()
    say(OK, f"البيئة المكتشفة: {detected}" + (" (من الحزمة المثبتة)" if from_pkg else " (من شجرة المصدر)"))
    say(INFO, f"النظام: {platform.system()} {platform.release()} · بايثون {platform.python_version()}")
    try:
        import huggingface_hub

        say(OK, f"huggingface_hub مثبتة — الإصدار {huggingface_hub.__version__}")
        hub_ok = True
    except ImportError:
        say(WARN, "huggingface_hub غير مثبتة — الرفع والسحب لن يعملا حتى تثبيتها")
        hub_ok = False
    token = resolve_token(args.token)
    say(OK if token else WARN,
        "التوكن: مضبوط" if token else
        "التوكن: غير مضبوط — أضف HF_TOKEN كمتغير بيئة أو نفّذ huggingface-cli login")
    if hub_ok and token:
        try:
            from huggingface_hub import HfApi

            who = HfApi(token=token).whoami() or {}
            name = who.get("name") or who.get("user", {}).get("username")
            say(OK, f"الحساب على HuggingFace: {name or 'غير معروف'}")
        except Exception as exc:
            say(ERR, f"فشل التحقق من التوكن: {exc}")
    free = shutil.disk_usage(str(REPO_ROOT)).free / (1024 ** 3)
    say(OK if free > 2 else WARN, f"المساحة الحرة: {free:.1f} GB")
    try:
        import torch

        gpu = "CUDA متاح" if torch.cuda.is_available() else (
            "MPS متاح" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
            else "CPU فقط")
        say(OK, f"torch {torch.__version__} — {gpu}")
    except ImportError:
        say(WARN, "torch غير مثبت (الوضع الغني للتسجيل يحتاجه بعد التثبيت الكامل)")
    say(OK, f"جذر المشروع: {REPO_ROOT}")
    return 0


def cmd_scan(args) -> int:
    scan = standalone_scan(args.root)
    print()
    labels = {"models": "النماذج", "datasets": "مجموعات البيانات", "docs": "التوثيقات",
              "examples": "الأمثلة", "configs": "الإعدادات"}
    for cat, items in scan["categories"].items():
        total = scan["totals"][cat]
        print(f"— {labels[cat]}: {total['count']} عنصر · {fmt_mb(total['size_bytes'])}")
        for item in items[:args.limit]:
            extra = ""
            if cat == "models":
                extra = " + فهرس" if item.get("has_index") else ""
                if item.get("unpaired"):
                    extra = " (فهرس غير مقترن)"
            if cat == "datasets":
                extra = f" · {item['files']} ملف · {', '.join(item['extensions'])}"
            print(f"    · {item['name']}{extra} — {fmt_mb(item['size_bytes'])}")
        if len(items) > args.limit:
            print(f"    … و{len(items) - args.limit} آخر (زد --limit لعرضها)")
    grand = sum(t["size_bytes"] for t in scan["totals"].values())
    print(f"\nالإجمالي: {fmt_mb(grand)} عبر كل الفئات")
    return 0


def cmd_envs(args) -> int:
    envs, _ = load_envs()
    repo = args.repo or "<user>/<repo>"
    if args.env:
        guides = [envs.render_guide(args.env, repo)]
    else:
        guides = [envs.render_guide(e, repo) for e in envs.ENV_IDS]
    detected = envs.detect_environment()
    for guide in guides:
        mark = " ← بيئتك الحالية" if guide["id"] == detected else ""
        print(f"\n{'=' * 62}\n{guide['label_ar']}{mark}\n{'=' * 62}")
        print(f"مسار المشروع: {guide['project_root']}")
        print(f"التخزين الدائم: {guide['persistent_root']}")
        print(f"\n— إعداد التوكن:")
        for i, step in enumerate(guide["token_setup"], 1):
            print(f"  {i}. {step}")
        print(f"\n  {guide['token_snippet']}")
        print(f"\n— التثبيت:\n  {guide['install_cmd']}")
        print(f"\n— المزامنة من HuggingFace:\n  {guide['pull_snippet']}")
        print(f"\n— بديل عبر huggingface_hub مباشرة:\n  {guide['pull_snippet_hub']}")
        print(f"\n— التحقق بعد المزامنة:\n  {guide['verify_snippet']}")
        print("\n— ملاحظات:")
        for note in guide["notes"]:
            print(f"  · {note}")
        print(f"  · المعالج: {guide['gpu_note']}")
    return 0


def _standalone_card(name: str, item: dict) -> str:
    """بطاقة نموذج مبسطة للوضع المستقل — الحقائق من نظام الملفات فقط."""
    lines = [
        "---", "language:", "  - ar", "license: mit", "tags:",
        "- rvc", "- voice-conversion", "- voice-cloning", "- arabic", "- iraqi",
        "- voicecall", "pipeline_tag: audio-to-audio", "---", "",
        f"# نموذج {name} — استوديو الصوت العراقي (VoiceCall)", "",
        "نموذج تحويل صوت RVC من منصة استوديو الصوت العراقي — رُفع عبر أداة "
        "المزامنة المستقلة (tools/hf_sync.py).", "",
        "| الخاصية | القيمة |", "| --- | --- |",
        f"| حجم الأوزان | {fmt_mb(item['size_bytes'])} |",
        f"| فهرس FAISS | {'مقترن' if item.get('has_index') else 'غير مقترن'} |", "",
        "## الاستخدام", "", "```bash",
        "python tools/hf_sync.py pull --repo <user>/<repo> --targets models",
        "```", "", "## الاستخدام الأخلاقي", "",
        "للاستخدامات المشروعة فقط — يجب تملك حقوق الصوت أو إذن مالكه.", "",
    ]
    return "\n".join(lines)


def _build_standalone_plan(root: Path, targets: list[str], separate_data: bool,
                           repo_id: str):
    scan = standalone_scan(root)
    files: list[dict] = []
    if "models" in targets:
        for item in scan["categories"]["models"]:
            if item.get("unpaired"):
                files.append({"path_in_repo": f"models/{item['name']}/index.index",
                              "source": item["path"], "size_bytes": item["size_bytes"],
                              "category": "models"})
                continue
            files.append({"path_in_repo": f"models/{item['name']}/model.pth",
                          "source": item["path"], "size_bytes": item["size_bytes"],
                          "category": "models"})
            if item.get("has_index"):
                files.append({"path_in_repo": f"models/{item['name']}/index.index",
                              "source": item["index_path"],
                              "size_bytes": item["index_size_bytes"],
                              "category": "models"})
            files.append({"path_in_repo": f"models/{item['name']}/README.md",
                          "source": None, "size_bytes": 0, "category": "card",
                          "text": _standalone_card(item["name"], item)})
    if "docs" in targets:
        for item in scan["categories"]["docs"]:
            files.append({"path_in_repo": f"docs/{item['name']}", "source": item["path"],
                          "size_bytes": item["size_bytes"], "category": "docs"})
    if "examples" in targets:
        for item in scan["categories"]["examples"]:
            rel = Path(item["path"]).relative_to(root)
            files.append({"path_in_repo": f"examples/{rel.as_posix()}",
                          "source": item["path"], "size_bytes": item["size_bytes"],
                          "category": "examples"})
    if "configs" in targets:
        for item in scan["categories"]["configs"]:
            source = Path(item["path"])
            cfg_dir = root / "configs"
            rel = source.relative_to(cfg_dir) if cfg_dir in source.parents \
                else source.relative_to(root)
            files.append({"path_in_repo": f"configs/{rel.as_posix()}",
                          "source": item["path"], "size_bytes": item["size_bytes"],
                          "category": "configs"})

    dataset_files: list[dict] = []
    if "datasets" in targets and scan["categories"]["datasets"]:
        staging = root / ".cache" / "hf_staging"
        staging.mkdir(parents=True, exist_ok=True)
        for item in scan["categories"]["datasets"]:
            zip_path = staging / f"{item['name']}.zip"
            with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for f in sorted(Path(item["path"]).rglob("*")):
                    if f.is_file():
                        zf.write(f, arcname=f.relative_to(Path(item["path"])))
            dataset_files.append({"path_in_repo": f"datasets/{item['name']}.zip",
                                  "source": str(zip_path),
                                  "size_bytes": zip_path.stat().st_size,
                                  "category": "datasets", "dataset_name": item["name"]})
        if not separate_data:
            files.extend(dataset_files)
            dataset_files = []

    if not files and not dataset_files:
        say(ERR, "لا توجد أصول ضمن الأهداف المختارة")
        return None

    manifest = {
        "generated_at": time.time(),
        "targets": list(targets),
        "pushed_with": "tools/hf_sync.py (standalone)",
        "files": [{"path_in_repo": f["path_in_repo"], "size_bytes": f["size_bytes"],
                   "category": f["category"]} for f in files + dataset_files],
    }
    text = json.dumps(manifest, ensure_ascii=False, indent=2)
    files.append({"path_in_repo": "metadata/manifest.json", "source": None,
                  "size_bytes": len(text.encode("utf-8")), "category": "card", "text": text})

    repos = [{"repo_id": repo_id, "repo_type": "model", "files": files}]
    if dataset_files:
        repos.append({"repo_id": f"{repo_id}-data", "repo_type": "dataset",
                      "files": dataset_files})
    return {"repos": repos, "files": files + dataset_files,
            "total_files": len(files) + len(dataset_files),
            "total_bytes": sum(f["size_bytes"] for f in files + dataset_files)}


def cmd_push(args) -> int:
    repo_id = args.repo.strip().strip("/")
    if not repo_id or "/" not in repo_id:
        say(ERR, "استخدم الصيغة الكاملة user/repo — مثال: myuser/VoiceCall-assets")
        return 2
    targets = normalize_targets(args.targets)

    unit = rich_unit() if not args.standalone else None
    if unit is not None:
        say(INFO, "الوضع الغني: بطاقات كاملة عبر حزمة المنصة المثبتة")
        try:
            result = unit.start_push(repo_id, targets, private=not args.public,
                                     dry_run=args.dry_run, checksums=args.checksums,
                                     separate_dataset_repo=not args.no_separate_data)
        except (ValueError, RuntimeError) as exc:
            say(ERR, str(exc))
            return 1
        job = result.get("job", {})
        if result.get("dry_run"):
            plan = job.get("result", {}).get("plan_preview", [])
            say(OK, f"محاكاة اكتملت — سيُرفع {len(plan)} ملف:")
            for f in plan:
                print(f"    · {f['path_in_repo']} ({fmt_mb(f['size_bytes'])})")
            return 0
        if not result.get("started"):
            say(ERR, result.get("message", "تعذّر بدء الرفع"))
            return 1
        say(OK, f"بدأت مهمة الرفع ({job.get('id')}) — راقب التقدم من لوحة التحكم أو /api/hf/unit/jobs")
        return 0

    if not ensure_hub(args.auto_install):
        return 1
    token = resolve_token(args.token)
    if not token and not args.dry_run:
        say(ERR, "التوكن غير مضبوط — راجع: python tools/hf_sync.py envs")
        return 1

    plan = _build_standalone_plan(args.root, targets, not args.no_separate_data, repo_id)
    if plan is None:
        return 1
    if args.dry_run:
        say(OK, f"محاكاة اكتملت — سيُرفع {plan['total_files']} ملف "
                f"({fmt_mb(plan['total_bytes'])}):")
        for f in plan["files"]:
            print(f"    · [{f['category']}] {f['path_in_repo']} ({fmt_mb(f['size_bytes'])})")
        return 0

    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi(token=token)
    for repo_spec in plan["repos"]:
        say(INFO, f"تهيئة المستودع {repo_spec['repo_id']} ({repo_spec['repo_type']})…")
        api.create_repo(repo_id=repo_spec["repo_id"], repo_type=repo_spec["repo_type"],
                        private=not args.public, exist_ok=True)
        operations = []
        for f in repo_spec["files"]:
            if f.get("text") is not None:
                operations.append(CommitOperationAdd(
                    path_in_repo=f["path_in_repo"],
                    path_or_fileobj=f["text"].encode("utf-8")))
            else:
                operations.append(CommitOperationAdd(
                    path_in_repo=f["path_in_repo"], path_or_fileobj=f["source"]))
        say(INFO, f"رفع {len(operations)} ملف إلى {repo_spec['repo_id']} (عملية ذرّية واحدة)…")
        api.create_commit(
            repo_id=repo_spec["repo_id"], repo_type=repo_spec["repo_type"],
            operations=operations,
            commit_message=f"VoiceCall assets: {', '.join(targets)} (hf_sync.py)",
        )
        say(OK, f"اكتمل الرفع إلى https://huggingface.co/{repo_spec['repo_id']}")
    return 0


def cmd_pull(args) -> int:
    repo_id = args.repo.strip().strip("/")
    if not repo_id:
        say(ERR, "حدد المستودع --repo user/name")
        return 2
    targets = normalize_targets(args.targets)
    dest = Path(args.dest).expanduser() if args.dest else REPO_ROOT
    envs, _ = load_envs()
    env_id = args.env or envs.detect_environment()
    say(INFO, f"البيئة: {env_id} · الوجهة: {dest}")

    unit = rich_unit() if not args.standalone else None
    if unit is not None:
        try:
            result = unit.start_pull(repo_id, targets, env=env_id, dest=str(dest))
        except (ValueError, RuntimeError) as exc:
            say(ERR, str(exc))
            return 1
        if not result.get("started"):
            say(ERR, result.get("message", "تعذّر بدء المزامنة"))
            return 1
        say(OK, f"بدأت مهمة المزامنة ({result['job'].get('id')}) — راقب التقدم من /api/hf/unit/jobs")
        return 0

    if not ensure_hub(args.auto_install):
        return 1
    token = resolve_token(args.token)
    if not token:
        say(WARN, "لا يوجد توكن — المستودعات الخاصة ستفشل؛ نتابع للمستودعات العامة…")
    from huggingface_hub import snapshot_download

    patterns: list[str] = []
    for t in targets:
        patterns.extend(TARGET_PATTERNS[t])
    patterns.append("metadata/manifest.json")
    say(INFO, f"تنزيل الأنماط: {', '.join(patterns)}")
    snapshot_download(repo_id=repo_id, repo_type="model", allow_patterns=patterns,
                      local_dir=str(dest), token=token)
    say(OK, f"نُزّلت الأصول إلى {dest}")

    if "datasets" in targets:
        for zip_path in sorted((dest / "datasets").glob("*.zip")):
            target_dir = dest / "data" / "raw" / zip_path.stem
            target_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(target_dir)
            zip_path.unlink()
            say(OK, f"فُكّت مجموعة البيانات «{zip_path.stem}» إلى {target_dir}")

    if "models" in targets:
        models_dir = dest / "models"
        if models_dir.is_dir():
            for d in sorted(models_dir.glob("*/")):
                if (d / "model.pth").is_file():
                    say(OK, f"نموذج جاهز: {d.name} → {d / 'model.pth'}")
        say(INFO, "للتسجيل الكامل في سجل المنصة (فحص البنية تلقائياً) ثبّت الحزمة "
                  "ثم أعد تشغيل الأمر بالوضع الغني")
    return 0


# ------------------------------------------------------------------ parser
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hf_sync.py",
        description="أداة مزامنة HuggingFace المستقلة لمشروع VoiceCall — تعمل قبل تثبيت الحزمة",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--root", type=Path, default=REPO_ROOT,
                        help="جذر المشروع (افتراضي: مجلد الأداة الأب)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("doctor", help="فحص البيئة والمكتبة والتوكن")
    p.add_argument("--token", default=None, help="توكن HuggingFace (أو متغير البيئة)")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("scan", help="جرد الأصول المحلية")
    p.add_argument("--limit", type=int, default=15, help="أقصى عدد عناصر معروضة لكل فئة")
    p.set_defaults(func=cmd_scan)

    p = sub.add_parser("envs", help="أدلة البيئات الخمس")
    p.add_argument("--env", choices=ENV_CHOICES, default=None,
                   help="بيئة واحدة فقط")
    p.add_argument("--repo", default=None, help="معرّف المستودع لتعرية الأوامر")
    p.set_defaults(func=cmd_envs)

    p = sub.add_parser("push", help="رفع الأصول إلى HuggingFace")
    p.add_argument("--repo", required=True, help="معرّف المستودع user/name")
    p.add_argument("--targets", default="all",
                   help="قائمة مفصولة بفواصل: models,datasets,docs,examples,configs أو all")
    p.add_argument("--token", default=None, help="توكن HuggingFace (أو متغير البيئة)")
    p.add_argument("--auto-install", action="store_true",
                   help="تثبيت huggingface_hub تلقائياً عند غيابها")
    p.add_argument("--standalone", action="store_true",
                   help="إجبار الوضع المستقل حتى لو كانت الحزمة مثبتة")
    p.add_argument("--dry-run", action="store_true",
                   help="محاكاة دون أي شبكة أو توكن")
    p.add_argument("--public", action="store_true",
                   help="مستودع عام (الافتراضي خاص)")
    p.add_argument("--checksums", action="store_true",
                   help="حساب sha256 لكل ملف (أبطأ لكن أدق)")
    p.add_argument("--no-separate-data", action="store_true",
                   help="رفع مجموعات البيانات داخل مستودع النماذج نفسه")
    p.set_defaults(func=cmd_push)

    p = sub.add_parser("pull", help="سحب الأصول من HuggingFace")
    p.add_argument("--repo", required=True, help="معرّف المستودع user/name")
    p.add_argument("--targets", default="all",
                   help="قائمة مفصولة بفواصل: models,datasets,docs,examples,configs أو all")
    p.add_argument("--token", default=None, help="توكن HuggingFace (أو متغير البيئة)")
    p.add_argument("--auto-install", action="store_true",
                   help="تثبيت huggingface_hub تلقائياً عند غيابها")
    p.add_argument("--standalone", action="store_true",
                   help="إجبار الوضع المستقل حتى لو كانت الحزمة مثبتة")
    p.add_argument("--dest", default=None, help="مجلد الوجهة (افتراضي: جذر المشروع)")
    p.add_argument("--env", choices=ENV_CHOICES, default=None,
                   help="بيئة الوجهة لعرض إعداداتها")
    p.set_defaults(func=cmd_pull)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if hasattr(args, "root"):
        args.root = Path(args.root).expanduser().resolve()
    try:
        return args.func(args)
    except KeyboardInterrupt:
        say(ERR, "أُلغي بواسطة المستخدم")
        return 130


if __name__ == "__main__":
    sys.exit(main())
