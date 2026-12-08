"""بيئات التشغيل المدعومة لوحدة مزامنة HuggingFace — بيانات صرفة بلا أي اعتماديات.

هذا الملف عمداً لا يستورد أي شيء خارج المكتبة القياسية، حتى تستطيع أداة
سطر الأوامر المستقلة ``tools/hf_sync.py`` تحميله مباشرة من شجرة المصدر
على استنساخ جديد (Clone) قبل تثبيت الحزمة نفسها.

كل مُحوِّل بيئة (Adapter) يصف:
* مسار المشروع الافتراضي ومسار التخزين الدائم إن وُجد،
* أمر بايثون والصدفة المستخدمة،
* خطوات إعداد التوكن بالطريقة الصحيحة لكل بيئة (Colab secrets / Kaggle
  secrets / متغيرات بيئة أنظمة التشغيل)،
* أوامر التثبيت (تعيد استخدام سكربتات التثبيت الموجودة في المستودع)،
* أوامر المزامنة من/إلى HuggingFace،
* ملاحظات واحتياطات خاصة بكل بيئة (GPU، مسارات للقراءة فقط، طول المسار
  في ويندوز… إلخ).
"""
from __future__ import annotations

import os
import platform

ENV_IDS = ("colab", "kaggle", "ubuntu", "windows", "macos")

# الترخيص المعروض في البطاقات — من ملف الترخيص الفعلي للمشروع (MIT).
DEFAULT_LICENSE = "mit"

# ---------------------------------------------------------------- adapters
ENV_ADAPTERS: dict[str, dict] = {
    "colab": {
        "id": "colab",
        "label": "Google Colab",
        "label_ar": "كولاب — Google Colab",
        "os_family": "linux",
        "shell": "bash",
        "python_cmd": "python3",
        "project_root": "/content/VoiceCall",
        "persistent_root": "/content/drive/MyDrive/VoiceCall",
        "persistence_hint": "قرص الجلسة يُمحى عند انتهائها — ثبت RVC_PLATFORM_ROOT "
                            "على مجلد في Google Drive ليبقى كل شيء بين الجلسات.",
        "install_cmd": "bash scripts/colab/install_colab.sh",
        "update_cmd": "bash scripts/colab/update_colab.sh",
        "token_setup": [
            "أنشئ توكن وصول من https://huggingface.co/settings/tokens بصلاحية كتابة على المستودعات (fine-grained يُنصح به).",
            "في كولاب: أيقونة المفتاح (Secrets) في الشريط الجانبي ← أضف سراً باسم HF_TOKEN وقيمته التوكن وفعّل تخصيصه لهذه الدفترية.",
            "الدفترية تقرأ السر عبر google.colab.userdata ثم تضبطه كمتغير بيئة قبل أي عملية رفع أو سحب.",
        ],
        "token_snippet": (
            "from google.colab import userdata\n"
            "import os\n"
            'os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")   # اضبطه مرة واحدة في أول خلية'
        ),
        "pull_snippet": (
            "%cd /content/VoiceCall\n"
            "!python3 tools/hf_sync.py pull --repo {repo} --targets models,datasets,configs"
        ),
        "pull_snippet_hub": (
            "from huggingface_hub import snapshot_download\n"
            'snapshot_download(repo_id="{repo}", repo_type="model",\n'
            '                  allow_patterns=["models/*", "configs/*", "best/*"],\n'
            '                  local_dir="/content/VoiceCall")'
        ),
        "verify_snippet": (
            "!python3 tools/hf_sync.py doctor   &&   ls -lh /content/VoiceCall/models"
        ),
        "notes": [
            "اختر مسرّع GPU (T4 أو L4) من قائمة Runtime ← Change runtime type قبل التدريب أو التحويل الكثيف.",
            "أوامر الصدفة تبدأ بـ ! و أوامر بايثون تُكتب مباشرة داخل الدفترية.",
            "نفق الوصول العام (cloudflared) متاح من تبويب الإعدادات لفتح لوحة التحكم من خارج كولاب.",
        ],
        "gpu_note": "T4/L4 عبر قائمة Runtime — CUDA متاح تلقائياً مع torch المثبّت.",
    },
    "kaggle": {
        "id": "kaggle",
        "label": "Kaggle Notebooks",
        "label_ar": "كاغل — Kaggle Notebooks",
        "os_family": "linux",
        "shell": "bash",
        "python_cmd": "python3",
        "project_root": "/kaggle/working/VoiceCall",
        "persistent_root": "/kaggle/working/VoiceCall",
        "persistence_hint": "فقط مجلد /kaggle/working يُحفظ مع ناتج الجلسة (Output) — "
                            "لا تكتب أبداً داخل /kaggle/input فهو للقراءة فقط.",
        "install_cmd": "bash scripts/kaggle/install_kaggle.sh",
        "update_cmd": "bash scripts/kaggle/update_kaggle.sh",
        "token_setup": [
            "أنشئ توكن وصول من https://huggingface.co/settings/tokens بصلاحية كتابة على المستودعات.",
            "في كاغل: تبويب Add-ons ← Secrets ← Add a new secret باسم HF_TOKEN وقيمته التوكن واربطه بالدفترية (Attach).",
            "الدفترية تقرأ السر عبر kaggle_secrets.UserSecretsClient ثم تضبطه كمتغير بيئة قبل أي عملية.",
        ],
        "token_snippet": (
            "from kaggle_secrets import UserSecretsClient\n"
            "import os\n"
            'os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")'
        ),
        "pull_snippet": (
            "%cd /kaggle/working/VoiceCall\n"
            "!python3 tools/hf_sync.py pull --repo {repo} --targets models,datasets,configs"
        ),
        "pull_snippet_hub": (
            "from huggingface_hub import snapshot_download\n"
            'snapshot_download(repo_id="{repo}", repo_type="model",\n'
            '                  allow_patterns=["models/*", "configs/*", "best/*"],\n'
            '                  local_dir="/kaggle/working/VoiceCall")'
        ),
        "verify_snippet": (
            "!python3 tools/hf_sync.py doctor   &&   ls -lh /kaggle/working/VoiceCall/models"
        ),
        "notes": [
            "شغّل الجلسة بـ GPU T4/P100 من Settings ← Accelerator.",
            "إن أرفقت مستودعاً كـ Dataset Input فسيظهر للقراءة فقط في /kaggle/input — انسخ منه إلى working قبل الاستخدام.",
            "حدود الإنترنت في كاغل قد تتطلب تفعيل Internet في إعدادات الدفترية (يتطلب تأكيد الهاتفية).",
        ],
        "gpu_note": "T4 ×2 أو P100 من إعدادات الجلسة — CUDA متاح مع torch المثبّت.",
    },
    "ubuntu": {
        "id": "ubuntu",
        "label": "Ubuntu / Linux",
        "label_ar": "أوبونتو — Ubuntu / Linux",
        "os_family": "linux",
        "shell": "bash",
        "python_cmd": "python3",
        "project_root": "~/VoiceCall",
        "persistent_root": "~/VoiceCall",
        "persistence_hint": "القرص محلي ودائم — خصص RVC_PLATFORM_ROOT لوضع الأصول على قرص منفصل إن أردت.",
        "install_cmd": "bash scripts/ubuntu/install_ubuntu.sh",
        "update_cmd": "bash scripts/ubuntu/update_ubuntu.sh",
        "token_setup": [
            "أنشئ توكن وصول من https://huggingface.co/settings/tokens بصلاحية كتابة على المستودعات.",
            "طريقة موصى بها: huggingface-cli login ثم الصق التوكن مرة واحدة — يُحفظ في ~/.cache/huggingface/token.",
            "أو ضعه كمتغير بيئة دائم في ~/.profile أو ~/.bashrc ثم أعد فتح الطرفية.",
        ],
        "token_snippet": (
            "# الخيار 1: حفظ دائم في ذاكرة huggingface-cli\n"
            "huggingface-cli login\n\n"
            "# الخيار 2: متغير بيئة دائم\n"
            "echo 'export HF_TOKEN=\"hf_ضع_التوكن_هنا\"' >> ~/.profile\n"
            "source ~/.profile"
        ),
        "pull_snippet": (
            "cd ~/VoiceCall\n"
            "python3 tools/hf_sync.py pull --repo {repo} --targets models,datasets,configs"
        ),
        "pull_snippet_hub": (
            "python3 -c 'from huggingface_hub import snapshot_download; "
            "snapshot_download(repo_id=\"{repo}\", allow_patterns=[\"models/*\",\"configs/*\",\"best/*\"], "
            "local_dir=\"$HOME/VoiceCall\")'"
        ),
        "verify_snippet": (
            "python3 tools/hf_sync.py doctor   &&   ls -lh ~/VoiceCall/models"
        ),
        "notes": [
            "ثبّت ffmpeg أولاً: sudo apt update && sudo apt install -y ffmpeg.",
            "على خوادم بلا GPU يعمل المحرك على CPU تلقائياً (أبطأ لكنه كامل الوظائف).",
            "يمكن تشغيل الخادم كخدمة systemd دائمة باستخدام سكربت التثبيت المرفق.",
        ],
        "gpu_note": "مطلوب تعريف NVIDIA + CUDA toolkit — يُكتشف تلقائياً عند توفره.",
    },
    "windows": {
        "id": "windows",
        "label": "Windows 10/11",
        "label_ar": "ويندوز — Windows 10/11",
        "os_family": "windows",
        "shell": "powershell",
        "python_cmd": "python",
        "project_root": "%USERPROFILE%\\VoiceCall",
        "persistent_root": "%USERPROFILE%\\VoiceCall",
        "persistence_hint": "استخدم مساراً قصيراً (مثل C:\\VoiceCall) إن واجهت حدود طول المسار في ويندوز.",
        "install_cmd": "powershell -ExecutionPolicy Bypass -File scripts/windows/install_windows.ps1",
        "update_cmd": "powershell -ExecutionPolicy Bypass -File scripts/windows/update_windows.ps1",
        "token_setup": [
            "أنشئ توكن وصول من https://huggingface.co/settings/tokens بصلاحية كتابة على المستودعات.",
            "طريقة موصى بها (دائمة لكل الطرفيات الجديدة): setx HF_TOKEN \"hf_ضع_التوكن_هنا\" ثم أعد فتح PowerShell.",
            "أو مؤقتة للجلسة الحالية فقط: $env:HF_TOKEN = \"hf_ضع_التوكن_هنا\".",
        ],
        "token_snippet": (
            "# دائمة — لكل الطرفيات الجديدة (أعد فتح PowerShell بعدها)\n"
            'setx HF_TOKEN "hf_ضع_التوكن_هنا"\n\n'
            "# مؤقتة — للجلسة الحالية فقط\n"
            '$env:HF_TOKEN = "hf_ضع_التوكن_هنا"'
        ),
        "pull_snippet": (
            "cd $env:USERPROFILE\\VoiceCall\n"
            "python tools\\hf_sync.py pull --repo {repo} --targets models,datasets,configs"
        ),
        "pull_snippet_hub": (
            "python -c \"from huggingface_hub import snapshot_download; "
            "snapshot_download(repo_id='{repo}', allow_patterns=['models/*','configs/*','best/*'], "
            "local_dir=r'%USERPROFILE%\\\\VoiceCall')\""
        ),
        "verify_snippet": (
            "python tools\\hf_sync.py doctor   ;   dir $env:USERPROFILE\\VoiceCall\\models"
        ),
        "notes": [
            "فعّل Long Paths إن ظهرت أخطاء مسار: gpedit.msc ← Computer Configuration ← Administrative Templates ← File System ← Enable Win32 long paths.",
            "ffmpeg: ثبّته بـ winget install Gyan.FFmpeg أو نزّله وأضفه إلى PATH.",
            "استخدم PowerShell (وليس cmd) لنسخ الأوامر كما هي.",
        ],
        "gpu_note": "تعريف NVIDIA الرسمي يكفي لـ CUDA داخل torch المثبّت مسبقاً.",
    },
    "macos": {
        "id": "macos",
        "label": "macOS",
        "label_ar": "ماك أو إس — macOS",
        "os_family": "darwin",
        "shell": "zsh",
        "python_cmd": "python3",
        "project_root": "~/VoiceCall",
        "persistent_root": "~/VoiceCall",
        "persistence_hint": "القرص محلي ودائم — على أجهزة Apple Silicon يمكن إسناد الأصول لقرص خارجي عبر RVC_PLATFORM_ROOT.",
        "install_cmd": "brew install ffmpeg && python3 -m venv .venv && source .venv/bin/activate && pip install -e .",
        "update_cmd": "git pull && pip install -U -e .",
        "token_setup": [
            "أنشئ توكن وصول من https://huggingface.co/settings/tokens بصلاحية كتابة على المستودعات.",
            "طريقة موصى بها: huggingface-cli login ثم الصق التوكن — يُحفظ في ~/.cache/huggingface/token.",
            "أو أضفه إلى ~/.zshrc كسطر export ثم نفّذ source ~/.zshrc.",
        ],
        "token_snippet": (
            "# الخيار 1: حفظ دائم في ذاكرة huggingface-cli\n"
            "huggingface-cli login\n\n"
            "# الخيار 2: متغير بيئة دائم\n"
            "echo 'export HF_TOKEN=\"hf_ضع_التوكن_هنا\"' >> ~/.zshrc\n"
            "source ~/.zshrc"
        ),
        "pull_snippet": (
            "cd ~/VoiceCall\n"
            "python3 tools/hf_sync.py pull --repo {repo} --targets models,datasets,configs"
        ),
        "pull_snippet_hub": (
            "python3 -c 'from huggingface_hub import snapshot_download; "
            "snapshot_download(repo_id=\"{repo}\", allow_patterns=[\"models/*\",\"configs/*\",\"best/*\"], "
            "local_dir=\"$HOME/VoiceCall\")'"
        ),
        "verify_snippet": (
            "python3 tools/hf_sync.py doctor   &&   ls -lh ~/VoiceCall/models"
        ),
        "notes": [
            "لا يوجد CUDA على ماك — المحرك يعمل على CPU أو MPS (تسريع Apple Silicon) تلقائياً.",
            "ffmpeg: brew install ffmpeg.",
            "على Apple Silicon استخدم بايثون الأصلي (arm64) لا نسخة Rosetta.",
        ],
        "gpu_note": "بدون CUDA — CPU/MPS تلقائياً حسب اكتشاف الجهاز.",
    },
}


# ---------------------------------------------------------------- detection
def detect_environment() -> str:
    """اكتشاف البيئة الحالية — تُستدعى بلا معاملات وتعيد أحد معرّفات ENV_IDS.

    الترتيب مقصود: بيئات الدفاتر أولاً (علاماتها الصريحة)، ثم أنظمة
    التشغيل، والافتراضي لأي لينكس آخر هو ubuntu (نفس السلوكيات).
    """
    # Colab: العلامة الرسمية COLAB_GPU أو وجود وحدة google.colab
    if os.environ.get("COLAB_GPU") or _module_loaded("google.colab"):
        return "colab"
    # Kaggle: علامات كاغل الرسمية أو بنية المجلدات المميزة
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or os.environ.get("KAGGLE_URL_BASE") \
            or os.path.isdir("/kaggle/working"):
        return "kaggle"
    system = (platform.system() or "").lower()
    if system == "windows":
        return "windows"
    if system == "darwin":
        return "macos"
    return "ubuntu"


def _module_loaded(name: str) -> bool:
    import sys

    return name in sys.modules


# ---------------------------------------------------------------- accessors
def adapter(env_id: str) -> dict:
    """إرجاع مُحوِّل بيئة واحد — يرفع ValueError لمعرّف غير معروف."""
    try:
        return ENV_ADAPTERS[env_id]
    except KeyError:
        known = ", ".join(ENV_IDS)
        raise ValueError(f"بيئة غير معروفة: {env_id!r} — المعروفة: {known}") from None


def adapters_summary(detected: str | None = None) -> list[dict]:
    """ملخص خفيف لكل البيئات (للواجهة) — بدون الأوامر الطويلة."""
    if detected is None:
        detected = detect_environment()
    return [
        {
            "id": a["id"],
            "label": a["label"],
            "label_ar": a["label_ar"],
            "os_family": a["os_family"],
            "shell": a["shell"],
            "project_root": a["project_root"],
            "detected": a["id"] == detected,
            "notes_count": len(a["notes"]),
        }
        for a in ENV_ADAPTERS.values()
    ]


def render_guide(env_id: str, repo_id: str, *, token_env: str = "HF_TOKEN",
                 targets: str = "models,datasets,configs") -> dict:
    """دليل كامل لبيئة واحدة مع الأوامر مُعرَّضة بمعرّف المستودع الفعلي."""
    a = adapter(env_id)
    return {
        **{k: v for k, v in a.items()},
        "token_env": token_env,
        "repo_id": repo_id,
        "pull_snippet": a["pull_snippet"].format(repo=repo_id),
        "pull_snippet_hub": a["pull_snippet_hub"].format(repo=repo_id),
        "verify_snippet": a["verify_snippet"].format(repo=repo_id),
        "install_cmd": a["install_cmd"],
        "targets_default": targets,
    }
