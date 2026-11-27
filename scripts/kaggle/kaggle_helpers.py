"""Iraqi Voice Studio — Kaggle notebook helpers (v2).

Imported by the Kaggle notebook after installation:

    import sys; sys.path.insert(0, "/kaggle/working/iraqi-voice-platform/scripts/kaggle")
    import kaggle_helpers as kh

Everything here is pure-stdlib and side-effect free on import: the notebook
calls the functions explicitly. Designed for the Kaggle constraints verified
in 2026-11: T4 x2 (single-GPU training), 12h sessions, 20GB saved output,
ipywidgets unreliable -> text/progressbar/matplotlib only.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

# --------------------------------------------------------------------------- #
# canonical Kaggle paths (must match scripts/kaggle/install_kaggle.sh)
# --------------------------------------------------------------------------- #
WORKING = Path("/kaggle/working")
TEMP = Path("/kaggle/temp")
INPUT = Path("/kaggle/input")
PROJECT_DIR = Path(os.environ.get("KAGGLE_PROJECT_DIR", WORKING / "iraqi-voice-platform"))
OUTPUT_DIR = Path(os.environ.get("KAGGLE_OUTPUT_DIR", WORKING / "iraqi_voice_output"))
RUNTIME_DIR = Path(os.environ.get("KAGGLE_RUNTIME_DIR", TEMP / "iraqi_voice_runtime"))
RUNS_DIR = Path(os.environ.get("RVC_RUNS_DIR", RUNTIME_DIR / "runs"))

DEFAULT_VOICE_ZIP_URL = (
    "https://drive.usercontent.google.com/download"
    "?id=1dXino3_rN6uV6RUGJpyfo3U4_bxxBXs8&export=download&authuser=0&confirm=t"
)


# --------------------------------------------------------------------------- #
# environment report
# --------------------------------------------------------------------------- #
def env_report() -> dict:
    """Collect a one-shot report of the session (GPU, disk, paths, python)."""
    info: dict = {"python": "", "kaggle": os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "interactive"),
                  "project": str(PROJECT_DIR), "output": str(OUTPUT_DIR),
                  "runtime": str(RUNTIME_DIR), "runs": str(RUNS_DIR)}
    try:
        import sys
        info["python"] = sys.version.split()[0]
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu",
             "--format=csv,noheader"], text=True, timeout=10).strip()
        info["gpus"] = [line.strip() for line in out.splitlines() if line.strip()]
    except Exception:
        info["gpus"] = []
    for label, path in (("working", WORKING), ("temp", TEMP)):
        try:
            usage = subprocess.check_output(["du", "-sBG", str(path)],
                                            text=True, timeout=30).split()[0]
        except Exception:
            usage = "?"
        try:
            free = subprocess.check_output(["df", "-BG", "--output=avail", str(path)],
                                           text=True, timeout=10).strip().splitlines()[-1].strip()
        except Exception:
            free = "?"
        info[f"disk_{label}"] = {"used": usage, "free": free}
    return info


def print_env_report() -> None:
    r = env_report()
    print("=" * 70)
    print("🔍 تقرير بيئة الجلسة (Kaggle Session Environment Report)")
    print("=" * 70)
    print(f"نوع الجلسة:      {r['kaggle']}")
    print(f"Python:          {r['python']}")
    for gpu in r.get("gpus", []) or ["(لا توجد GPU — الجلسة CPU فقط)"]:
        print(f"GPU:             {gpu}")
    print(f"مشروع المنصة:    {r['project']}")
    print(f"مخرجات دائمة:    {r['output']}  (تبقى فقط مع Save Version، حد ~20GB)")
    print(f"مساحة العمل:     {r['runtime']}  (سريعة لكن تُمسح بنهاية الجلسة)")
    print(f"مجلد التدريب:    {r['runs']}")
    print(f"working:         مستخدم {r['disk_working']['used']} / متاح {r['disk_working']['free']}")
    print(f"temp:            مستخدم {r['disk_temp']['used']} / متاح {r['disk_temp']['free']}")
    print("=" * 70)


# --------------------------------------------------------------------------- #
# dataset discovery / acquisition
# --------------------------------------------------------------------------- #
AUDIO_EXTS = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".opus", ".aac", ".webm"}


def count_audio(folder: Path) -> int:
    return sum(1 for p in Path(folder).rglob("*") if p.suffix.lower() in AUDIO_EXTS)


def find_input_dataset() -> Path | None:
    """Locate an audio dataset attached under /kaggle/input.

    Matches, in order: a folder/zip that looks like a voice dataset (audio
    files inside, or a name containing 'voice'/'dataset'/'iraqi').
    """
    if not INPUT.is_dir():
        return None
    candidates: list[Path] = []
    for child in sorted(INPUT.iterdir()):
        if not child.is_dir():
            continue
        if (child / "iraqi_voice_output").is_dir():
            continue  # that is a restored-session output, not a dataset
        zips = [z for z in child.rglob("*.zip") if "voice" in z.name.lower() or True]
        audio = count_audio(child)
        if audio >= 3 or zips:
            candidates.append(child)
    return candidates[0] if candidates else None


def acquire_dataset(source: str = "auto", zip_path: str = "",
                    dest: Path | None = None, default_url: str = DEFAULT_VOICE_ZIP_URL) -> Path:
    """Bring the raw dataset into the fast runtime workspace and return it.

    source: "auto" (search /kaggle/input, else download the default Voice.zip),
            "input" (force /kaggle/input search), "download" (default zip),
            or "zip" with zip_path pointing at a .zip file.
    """
    dest = dest or (RUNTIME_DIR / "dataset")
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / "Voice"

    if source in ("auto", "input"):
        found = find_input_dataset()
        if found is not None:
            zips = sorted(found.rglob("*.zip"))
            if zips and count_audio(found) < 3:
                print(f"📦 فك ضغط {zips[0]} ...")
                subprocess.run(["unzip", "-q", "-o", str(zips[0]), "-d", str(dest)],
                               check=True)
            else:
                print(f"📁 استخدام مجلد البيانات المرفق مباشرة: {found}")
                return found
            if target.is_dir():
                print(f"🎉 {count_audio(target):,} مقطع صوتي في {target}")
                return target
        if source == "input":
            raise FileNotFoundError("لم يُعثر على مجموعة بيانات صوتية تحت /kaggle/input")
    if source == "zip" or zip_path:
        zp = Path(zip_path)
        if not zp.is_file():
            raise FileNotFoundError(f"الملف غير موجود: {zp}")
        subprocess.run(["unzip", "-q", "-o", str(zp), "-d", str(dest)], check=True)
        if target.is_dir():
            print(f"🎉 {count_audio(target):,} مقطع صوتي في {target}")
            return target
        # zip may have extracted directly into dest
        if count_audio(dest) >= 1:
            return dest
        raise RuntimeError("لم يُعثر على ملفات صوتية بعد فك الضغط")
    # default download
    print("⚡ تنزيل مجموعة الصوت العراقي الافتراضية (Voice.zip) ...")
    zip_file = dest / "Voice.zip"
    subprocess.run(["wget", "-q", "--show-progress", "-O", str(zip_file), default_url],
                   check=True)
    return acquire_dataset(source="zip", zip_path=str(zip_file), dest=dest)


# --------------------------------------------------------------------------- #
# training progress reading
# --------------------------------------------------------------------------- #
def read_progress(experiment: str = "iraqi_voice") -> dict | None:
    """Return the current progress.json payload for the experiment."""
    p = RUNS_DIR / experiment / "progress.json"
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def read_events(experiment: str = "iraqi_voice") -> list[dict]:
    """Return the append-only events.jsonl journal as a list of dicts."""
    p = RUNS_DIR / experiment / "events.jsonl"
    events: list[dict] = []
    if not p.is_file():
        return events
    with p.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except Exception:
                continue
    return events


def latest_export(experiment: str = "iraqi_voice") -> Path | None:
    """Newest export checkpoint (.pth) of the experiment, if any."""
    exp = RUNS_DIR / experiment
    candidates: list[Path] = []
    for sub in ("exports",):
        d = exp / sub
        if d.is_dir():
            candidates += [p for p in d.glob("*.pth")]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def display_audio(path, rate: int | None = None):
    """Render an inline audio player (numpy+rate path avoids Kaggle file-descriptor quirks)."""
    import numpy as np
    from IPython.display import Audio, display

    path = Path(path)
    try:
        import soundfile as sf
        data, sr = sf.read(path, dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        display(Audio(data=data, rate=sr))
    except Exception:
        display(Audio(filename=str(path), rate=rate or 48000))


# --------------------------------------------------------------------------- #
# snapshot (runtime -> /kaggle/working) + budget guard
# --------------------------------------------------------------------------- #
def _du_gb(path: Path) -> float:
    try:
        out = subprocess.check_output(["du", "-sB1", str(path)], text=True, timeout=120)
        return int(out.split()[0]) / 1e9
    except Exception:
        return 0.0


def snapshot(project_dir: Path | None = None, quiet: bool = False) -> dict:
    """Copy runs/models/assets into /kaggle/working and write a manifest.

    Prunes old export checkpoints (keeps newest 2 per experiment) to respect
    the ~20GB saved-output budget. Safe to call repeatedly.
    """
    project_dir = project_dir or PROJECT_DIR
    script = project_dir / "kaggle_snapshot.sh"
    if script.is_file():
        res = subprocess.run(["bash", str(script)], capture_output=True, text=True)
        if not quiet and res.stdout:
            print(res.stdout[-2000:])
        if res.returncode == 0:
            return {"ok": True}
    # Fallback (script missing): minimal python-side snapshot
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    copied = 0
    for name, src in (("runs", RUNS_DIR),
                      ("models", Path(os.environ.get("RVC_MODELS_DIR", OUTPUT_DIR / "models"))),
                      ("assets", Path(os.environ.get("RVC_ASSETS_DIR", OUTPUT_DIR / "assets")))):
        if src.is_dir():
            dst = OUTPUT_DIR / name
            dst.mkdir(parents=True, exist_ok=True)
            for item in src.glob("*"):
                if item.is_dir():
                    shutil.copytree(item, dst / item.name, dirs_exist_ok=True)
                    copied += 1
                elif item.is_file() and not item.name.endswith(".part"):
                    shutil.copy2(item, dst / item.name)
                    copied += 1
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "items": copied,
        "output_gb": round(_du_gb(OUTPUT_DIR), 2),
        "note": "Attach this output as a Kaggle input in a later session to resume.",
    }
    (OUTPUT_DIR / "kaggle_snapshot_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if not quiet:
        print(f"[snapshot] fallback copy done: {copied} items, {manifest['output_gb']}GB")
    return {"ok": True, **manifest}


def session_time_report() -> str:
    """Human-readable reminder about the session/persistence model."""
    return (
        "تذكير الجلسة: الحد الأقصى 12 ساعة (GPU)، و/kaggle/working يُحفظ فقط عند\n"
        "Save Version (بحد ~20GB). شغّل kh.snapshot() دوريًا ثم احفظ نسخة،\n"
        "وفي الجلسة التالية أرفق مخرجات هذه النسخة كـ Input للاستئناف التلقائي."
    )
