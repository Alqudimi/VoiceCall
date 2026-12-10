#!/usr/bin/env bash
# VoiceCall / Iraqi Voice Studio — RunPod launcher (Ubuntu/Linux GPU pod)
# Usage: export GITHUB_TOKEN=... HF_TOKEN=...; bash scripts/runpod/start_runpod.sh
set -Eeuo pipefail
umask 077

say() { printf '\n[VoiceCall/RunPod] %s\n' "$*"; }
fail() { printf '[VoiceCall/RunPod][خطأ] %s\n' "$*" >&2; exit 1; }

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
  if [[ "$EUID" -eq 0 ]]; then
    apt-get update -qq
    apt-get install -y -qq gh
  elif command -v sudo >/dev/null 2>&1; then
    sudo apt-get update -qq
    sudo apt-get install -y -qq gh
  else
    fail 'تثبيت GitHub CLI يتطلب صلاحية root أو sudo.'
  fi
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
export MOUNT_DRIVE="0"
export DRIVE_DIR="RVC_Iraqi"
export COLAB_LOCAL_WORKSPACE="1"
export EXPERIMENT="iraqi_voice"
export HF_REPO="eng7mi/Iraqi-v4"
export CUDA_VARIANT="${CUDA_VARIANT:-cu128}"

DEFAULT_PROJECT_DIR="$HOME/iraqi-voice-platform"
if [[ -d /workspace && -w /workspace ]]; then
  DEFAULT_PROJECT_DIR="/workspace/iraqi-voice-platform"
fi
PROJECT_DIR="${VOICECALL_DIR:-$DEFAULT_PROJECT_DIR}"
if [[ -f "$PROJECT_DIR/pyproject.toml" && -d "$PROJECT_DIR/src/rvc_platform" ]]; then
  say "استخدام نسخة المشروع الموجودة: $PROJECT_DIR"
else
  command -v git >/dev/null 2>&1 || fail 'git غير مثبت؛ ثبّته أولاً أو استخدم صورة RunPod مبنية على Ubuntu.'
  [[ ! -e "$PROJECT_DIR" ]] || fail "المسار موجود لكنه ليس نسخة VoiceCall؛ اختر VOICECALL_DIR آخر: $PROJECT_DIR"
  say "استنساخ المشروع إلى $PROJECT_DIR..."
  git clone --depth 1 https://github.com/Alqudimi/VoiceCall.git "$PROJECT_DIR"
fi
cd "$PROJECT_DIR"
[[ -f scripts/ubuntu/install_ubuntu.sh ]] || fail 'سكربت تثبيت Ubuntu الأصلي غير موجود في المستودع.'

say 'تثبيت متطلبات المنصة وGPU عبر مثبت Ubuntu الأصلي...'
bash scripts/ubuntu/install_ubuntu.sh --skip-vcforge
export PATH="$HOME/.local/bin:$PATH"
if command -v nvidia-smi >/dev/null 2>&1 && [[ -x .venv/bin/python ]]; then
  TORCH_CUDA="$(.venv/bin/python -c 'import torch; print(torch.version.cuda or "")' 2>/dev/null || true)"
  if [[ -n "$TORCH_CUDA" ]]; then
    export UV_NO_SYNC=1
    say "تثبيت PyTorch CUDA ${TORCH_CUDA} محفوظ؛ تم تعطيل إعادة مزامنة uv إلى حزم CPU."
  fi
fi

if [[ "${SKIP_VCFORGE:-0}" != "1" ]]; then
  [[ -f scripts/runpod/setup_vcforge_runpod.sh ]] || fail 'سكربت إعداد VCClient Forge لـ RunPod غير موجود.'
  say 'تثبيت وتهيئة VCClient Forge بالكامل ودمج النموذج وتشغيل الخادم...'
  bash scripts/runpod/setup_vcforge_runpod.sh --require-model
fi

if ! command -v cloudflared >/dev/null 2>&1 || ! cloudflared --version >/dev/null 2>&1; then
  say 'تثبيت cloudflared الرسمي للمستخدم الحالي...'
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

RVC_AUTH_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(48))')"
export RVC_AUTH_TOKEN RVC_AUTH_ENABLED=true
printf '\n+======================================================================+\n'
printf '|      مفتاح دخول واجهة RVC — انسخه والصقه في إعدادات الواجهة        |\n'
printf '+======================================================================+\n'
printf '%s\n' "$RVC_AUTH_TOKEN"
printf '+======================================================================+\n'
printf '| لا تشارك هذا المفتاح؛ صلاحية المفتاح مرتبطة بهذه الجلسة فقط.         |\n'
printf '+======================================================================+\n\n'

say 'افتح منفذ 8320 في إعدادات HTTP Ports في RunPod إذا أردت استخدام رابط RunPod المباشر.'
say 'تشغيل RVC Web Studio والنفق العام؛ مخرجات الخادم ورابط trycloudflare ستظهر مباشرة.'
say 'لإيقاف الخدمة اضغط Ctrl-C.'
printf '%s\n' '================================================================='
exec uv run rvc-platform web --host 0.0.0.0 --port "${RVC_SERVER_PORT:-8320}" --tunnel
