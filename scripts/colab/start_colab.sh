#!/usr/bin/env bash
# VoiceCall / Iraqi Voice Studio — Colab launcher
# Usage: export GITHUB_TOKEN=... HF_TOKEN=...; bash scripts/colab/start_colab.sh
set -Eeuo pipefail
umask 077

say() { printf '\n[VoiceCall/Colab] %s\n' "$*"; }
fail() { printf '[VoiceCall/Colab][خطأ] %s\n' "$*" >&2; exit 1; }

GITHUB_TOKEN="${GITHUB_TOKEN:-${GH_TOKEN:-}}"
HF_TOKEN="${HF_TOKEN:-${HUGGINGFACE_TOKEN:-${RVC_HF_TOKEN:-}}}"
[[ -n "$GITHUB_TOKEN" ]] || fail 'يجب ضبط GITHUB_TOKEN (أو GH_TOKEN) في البيئة.'
[[ -n "$HF_TOKEN" ]] || fail 'يجب ضبط HF_TOKEN (أو HUGGINGFACE_TOKEN) في البيئة.'
export HF_TOKEN RVC_HF_TOKEN="$HF_TOKEN"
if ! command -v uv >/dev/null 2>&1; then
  say 'تثبيت uv لتشغيل Hugging Face CLI...'
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
if ! command -v gh >/dev/null 2>&1; then
  command -v apt-get >/dev/null 2>&1 || fail 'gh غير مثبت ولا يتوفر apt-get لتثبيت GitHub CLI.'
  apt-get update -qq
  apt-get install -y -qq gh
fi
command -v gh >/dev/null 2>&1 || fail 'تعذر تثبيت GitHub CLI (gh).'
say 'تسجيل الدخول عبر GitHub CLI...'
github_token_for_login="$GITHUB_TOKEN"
unset GITHUB_TOKEN GH_TOKEN
printf '%s\n' "$github_token_for_login" | gh auth login --hostname github.com --with-token
unset github_token_for_login
gh auth status --hostname github.com

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
mkdir -p "$HF_HOME"
chmod 0700 "$HF_HOME"
say 'تسجيل الدخول عبر Hugging Face CLI...'
uvx --from 'huggingface-hub==0.36.2' hf auth login --token "$HF_TOKEN"
uvx --from 'huggingface-hub==0.36.2' hf auth whoami

# Verify access to the configured model repository and files.
python3 - <<'PY'
import json, os, sys, urllib.error, urllib.request
request = urllib.request.Request(
    "https://huggingface.co/api/models/eng7mi/Iraqi-v4",
    headers={"Authorization": "Bearer " + os.environ["HF_TOKEN"], "User-Agent": "VoiceCall-launcher/1.0"},
)
try:
    with urllib.request.urlopen(request, timeout=20) as response:
        files = {item.get("rfilename", "") for item in json.load(response).get("siblings", [])}
    missing = {"best/model.pth", "best/index.index"} - files
    if missing:
        print("[auth] Hugging Face repo is accessible, but expected file(s) are missing: " + ", ".join(sorted(missing)), file=sys.stderr)
        sys.exit(1)
    print("[auth] Hugging Face model repo: accessible; both configured files are present")
except urllib.error.HTTPError as exc:
    print(f"[auth] Hugging Face model repo inaccessible (HTTP {exc.code}); verify repo access and read permissions", file=sys.stderr)
    sys.exit(1)
except Exception as exc:
    print(f"[auth] Hugging Face model repo check failed ({exc})", file=sys.stderr)
    sys.exit(1)
PY

export RVC_HF_REPO="eng7mi/Iraqi-v4"
export RVC_HF_MODEL_FILE="best/model.pth"
export RVC_HF_INDEX_FILE="best/index.index"
export RVC_HF_LOCAL_NAME="iraqi_voice"
export RVC_HF_AUTO_DOWNLOAD="true"
export RVC_HF_AUTO_LOAD="true"
export RVC_AUTH_ENABLED="false"
export RVC_DEVICE="auto"
export RVC_F0_METHOD="rmvpe"
export RVC_AUDIO_FORCE_CPU="0"
export RVC_BLOCK_MS="160"
export RVC_TRAIN_SR="48k"
export RVC_PERSISTENT_WORKERS="1"
export RVC_PREFETCH_FACTOR="4"
export RVC_TORCH_COMPILE="0"
export RVC_SPK_SIM="1"
export RVC_F0_EVAL="1"
export RVC_TUNNEL_ENABLED="false"
export RVC_LOG_LEVEL="INFO"
export MOUNT_DRIVE="1"
export DRIVE_DIR="RVC_Iraqi"
export COLAB_LOCAL_WORKSPACE="1"
export EXPERIMENT="iraqi_voice"
export HF_REPO="eng7mi/Iraqi-v4"
export IRAQI_VOICE_REPO="https://github.com/Alqudimi/VoiceCall.git"

if [[ ! -d /content/drive/MyDrive ]]; then
  say 'للاحتفاظ بالملفات، نفّذ في خلية Python قبل هذا السكربت: from google.colab import drive; drive.mount("/content/drive")'
  say 'سيواصل مثبت المشروع العمل، لكن دون Google Drive إذا لم يكن مركّباً.'
fi

say 'تشغيل مُثبّت Colab الأصلي من مستودع VoiceCall...'
if [[ -f pyproject.toml && -d src/rvc_platform ]]; then
  PROJECT_DIR="$(pwd)"
  [[ -f scripts/colab/install_colab.sh ]] || fail 'ملف تثبيت Colab الأصلي غير موجود في النسخة المحلية.'
  (cd "$PROJECT_DIR" && SKIP_VCFORGE=1 bash scripts/colab/install_colab.sh)
elif [[ -f /content/iraqi-voice-platform/pyproject.toml && -d /content/iraqi-voice-platform/src/rvc_platform ]]; then
  PROJECT_DIR="/content/iraqi-voice-platform"
  (cd "$PROJECT_DIR" && SKIP_VCFORGE=1 bash scripts/colab/install_colab.sh)
elif [[ -e /content/iraqi-voice-platform ]]; then
  fail '/content/iraqi-voice-platform موجود لكنه ليس نسخة VoiceCall؛ انقله يدوياً لتجنب استبداله.'
else
  cd /content
  curl -fsSL --proto '=https' --tlsv1.2 --retry 3 \
    https://raw.githubusercontent.com/Alqudimi/VoiceCall/main/scripts/colab/install_colab.sh | SKIP_VCFORGE=1 bash
  PROJECT_DIR="/content/iraqi-voice-platform"
fi

PROJECT_DIR="${RVC_PLATFORM_ROOT:-$PROJECT_DIR}"
[[ -d "$PROJECT_DIR" ]] || fail "لم يُعثر على مجلد المشروع: $PROJECT_DIR"
cd "$PROJECT_DIR"
if [[ -f .colab_env ]]; then
  # shellcheck disable=SC1091
  source ./.colab_env
fi
export PATH="$HOME/.local/bin:$PATH"

if [[ "${SKIP_VCFORGE:-0}" != "1" ]]; then
  [[ -f "$PROJECT_DIR/scripts/colab/setup_vcforge_colab.sh" ]] || fail 'سكربت إعداد VCClient Forge لـ Colab غير موجود.'
  say 'تثبيت وتهيئة VCClient Forge بالكامل ودمج النموذج وتشغيل الخادم...'
  bash "$PROJECT_DIR/scripts/colab/setup_vcforge_colab.sh" --require-model
fi

# Install Cloudflare quick-tunnel client locally (no system package changes).
if ! command -v cloudflared >/dev/null 2>&1 || ! cloudflared --version >/dev/null 2>&1; then
  say 'تنزيل cloudflared الرسمي...'
  mkdir -p "$HOME/.local/bin"
  arch="$(uname -m)"
  case "$arch" in x86_64|amd64) asset=cloudflared-linux-amd64 ;; aarch64|arm64) asset=cloudflared-linux-arm64 ;; *) fail "معمارية cloudflared غير مدعومة: $arch" ;; esac
  if ! read -r asset_url expected_sha < <(python3 - "$asset" <<'PY'
import json, sys, urllib.request
req = urllib.request.Request("https://api.github.com/repos/cloudflare/cloudflared/releases/latest", headers={"User-Agent": "VoiceCall-launcher/1.0"})
with urllib.request.urlopen(req, timeout=20) as response:
    release = json.load(response)
item = next((a for a in release.get("assets", []) if a.get("name") == sys.argv[1]), None)
digest = (item or {}).get("digest", "")
if not item or not digest.startswith("sha256:"):
    raise SystemExit("Official SHA256 digest unavailable for the selected cloudflared asset")
print(item["browser_download_url"], digest.removeprefix("sha256:"))
PY
  ); then fail 'تعذر الحصول على رابط وبصمة SHA256 الرسمية لـ cloudflared.'; fi
  tmp="$(mktemp "$HOME/.local/bin/.cloudflared.XXXXXX")"
  trap 'rm -f "${tmp:-}"' EXIT
  curl -fsSL --proto '=https' --tlsv1.2 --retry 3 \
    "$asset_url" -o "$tmp"
  python3 - "$tmp" "$expected_sha" <<'PY'
import hashlib, pathlib, sys
actual = hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest()
if actual != sys.argv[2]:
    raise SystemExit(f"cloudflared SHA256 mismatch: expected {sys.argv[2]}, got {actual}")
print("[integrity] cloudflared SHA256 verified")
PY
  chmod 0755 "$tmp"
  "$tmp" --version >/dev/null 2>&1 || fail 'تعذر التحقق من تشغيل cloudflared بعد التنزيل.'
  mv -f "$tmp" "$HOME/.local/bin/cloudflared"
  trap - EXIT
fi
say "cloudflared جاهز: $(cloudflared --version 2>&1 | head -n 1)"

# Generate a fresh per-session UI/API key and show it once, in a copy-friendly box.
RVC_AUTH_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(48))')"
export RVC_AUTH_TOKEN RVC_AUTH_ENABLED=true

# Tunnel provider: ngrok when NGROK_TOKEN/NGROK_AUTHTOKEN is present (stable
# domain, verified reachable, none of trycloudflare's NXDOMAIN instability),
# else the free cloudflare quick tunnel — also verified before being printed.
if [[ -n "${NGROK_TOKEN:-${NGROK_AUTHTOKEN:-}}" ]]; then
  export RVC_TUNNEL_PROVIDER=ngrok
  say 'مزوّد النفق: ngrok (توكن موجود في البيئة) — يُتحقق من صلاحية الرابط فعليًا قبل الطباعة.'
else
  export RVC_TUNNEL_PROVIDER=auto
  say 'مزوّد النفق: cloudflare السريع (لا NGROK_TOKEN) — يُتحقق من صلاحية الرابط فعليًا قبل الطباعة.'
fi
export RVC_TUNNEL_VERIFY_TIMEOUT_S=40
export RVC_TUNNEL_WATCHDOG_INTERVAL_S=10
export RVC_TUNNEL_RESTART_LIMIT=12

printf '\n+======================================================================+\n'
printf '|  مفتاح دخول واجهة RVC — انسخه والصقه في صفحة الدخول (/login)       |\n'
printf '+======================================================================+\n'
printf '%s\n' "$RVC_AUTH_TOKEN"
printf '+======================================================================+\n'
printf '| لا تشارك هذا المفتاح؛ صلاحية المفتاح مرتبطة بهذه الجلسة فقط.         |\n'
printf '+======================================================================+\n\n'

# Fallback access that never depends on any tunnel provider: Colab's own
# port proxy works in the signed-in browser with no DNS at all.
if python3 -c 'import google.colab' 2>/dev/null; then
  say 'خطة بديلة إن لم يفتح رابط النفق — شغّل في خلية Python:'
  say '    from google.colab.output import eval_js'
  say '    print(eval_js("google.colab.kernel.proxyPort(8320)"))'
fi

say 'تشغيل RVC Web Studio والنفق العام؛ سيظهر الرابط الحي (بعد التحقق من صلاحيته) أدناه.'
say 'إن سقط النفق لاحقًا سيُعاد تشغيله تلقائيًا ويُطبع الرابط الجديد.'
say 'أوقف الخلية (Interrupt) لإنهاء الخادم والنفق.'
printf '%s\n' '================================================================='
cd "$PROJECT_DIR"
exec uv run rvc-platform web --host 0.0.0.0 --tunnel
