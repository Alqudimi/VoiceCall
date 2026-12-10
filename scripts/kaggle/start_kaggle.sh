#!/usr/bin/env bash
# =============================================================================
# scripts/kaggle/start_kaggle.sh
# VoiceCall / Iraqi Voice Studio — Kaggle curl-bash full setup & launcher
# Usage inside a Kaggle Notebook cell:
#   export HF_TOKEN=...  # (or read from kaggle_secrets)
#   curl -fsSL https://raw.githubusercontent.com/Alqudimi/VoiceCall/main/scripts/kaggle/start_kaggle.sh | bash
# =============================================================================
set -Eeuo pipefail
umask 077

say() { printf '\n[VoiceCall/Kaggle] %s\n' "$*"; }
fail() { printf '[VoiceCall/Kaggle][خطأ] %s\n' "$*" >&2; exit 1; }

GITHUB_TOKEN="${GITHUB_TOKEN:-${GH_TOKEN:-}}"
HF_TOKEN="${HF_TOKEN:-${HUGGINGFACE_TOKEN:-${RVC_HF_TOKEN:-}}}"
[[ -n "$HF_TOKEN" ]] || fail 'يجب ضبط HF_TOKEN (أو RVC_HF_TOKEN) في البيئة قبل التشغيل.'
export HF_TOKEN RVC_HF_TOKEN="$HF_TOKEN"

[[ -d /kaggle/working ]] || fail 'يجب تشغيل هذا السكربت داخل Kaggle Notebook (/kaggle/working غير موجود).'
mkdir -p /kaggle/working /kaggle/temp

if [[ -n "$GITHUB_TOKEN" ]] && command -v gh >/dev/null 2>&1; then
  say 'تسجيل الدخول عبر GitHub CLI...'
  printf '%s\n' "$GITHUB_TOKEN" | gh auth login --hostname github.com --with-token
  unset GITHUB_TOKEN GH_TOKEN
fi

if ! command -v uv >/dev/null 2>&1; then
  say 'تثبيت uv...'
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

export RVC_HF_REPO="${RVC_HF_REPO:-eng7mi/Iraqi-v4}"
export RVC_HF_MODEL_FILE="${RVC_HF_MODEL_FILE:-best/model.pth}"
export RVC_HF_INDEX_FILE="${RVC_HF_INDEX_FILE:-best/index.index}"
export RVC_HF_LOCAL_NAME="${RVC_HF_LOCAL_NAME:-iraqi_voice}"
export RVC_HF_AUTO_DOWNLOAD="${RVC_HF_AUTO_DOWNLOAD:-true}"
export RVC_HF_AUTO_LOAD="${RVC_HF_AUTO_LOAD:-true}"
export IRAQI_VOICE_REPO="${IRAQI_VOICE_REPO:-https://github.com/Alqudimi/VoiceCall.git}"

export HF_HOME="${HF_HOME:-/kaggle/temp/iraqi_voice_runtime/cache/huggingface}"
mkdir -p "$HF_HOME"
uvx --from 'huggingface-hub==0.36.2' hf auth login --token "$HF_TOKEN" >/dev/null 2>&1 || true

# Verify model repository accessibility before installation
python3 - <<'PY'
import json, os, sys, urllib.error, urllib.request
repo = os.environ.get("RVC_HF_REPO", "eng7mi/Iraqi-v4")
mfile = os.environ.get("RVC_HF_MODEL_FILE", "best/model.pth")
ifile = os.environ.get("RVC_HF_INDEX_FILE", "best/index.index")
req = urllib.request.Request(
    f"https://huggingface.co/api/models/{repo}",
    headers={"Authorization": "Bearer " + os.environ["HF_TOKEN"], "User-Agent": "VoiceCall-Kaggle/1.0"},
)
try:
    with urllib.request.urlopen(req, timeout=20) as resp:
        files = {item.get("rfilename", "") for item in json.load(resp).get("siblings", [])}
    missing = ({mfile, ifile} - {""}) - files
    if missing:
        print("[auth] HF repo missing configured file(s): " + ", ".join(sorted(missing)), file=sys.stderr)
        sys.exit(1)
    print(f"[auth] Hugging Face repo '{repo}' verified OK")
except urllib.error.HTTPError as exc:
    print(f"[auth] HF repo inaccessible (HTTP {exc.code})", file=sys.stderr)
    sys.exit(1)
PY

say '1/3 — تشغيل مثبت Kaggle الأساسي...'
PROJECT_DIR="${KAGGLE_PROJECT_DIR:-/kaggle/working/iraqi-voice-platform}"
if [[ -f pyproject.toml && -d src/rvc_platform && -f scripts/kaggle/install_kaggle.sh ]]; then
  PROJECT_DIR="$(pwd -P)"
  SKIP_VCFORGE=1 bash scripts/kaggle/install_kaggle.sh
elif [[ -f "$PROJECT_DIR/pyproject.toml" && -f "$PROJECT_DIR/scripts/kaggle/install_kaggle.sh" ]]; then
  (cd "$PROJECT_DIR" && SKIP_VCFORGE=1 bash scripts/kaggle/install_kaggle.sh)
else
  cd /kaggle/working
  curl -fsSL --proto '=https' --tlsv1.2 --retry 3 \
    https://raw.githubusercontent.com/Alqudimi/VoiceCall/main/scripts/kaggle/install_kaggle.sh \
    -o /kaggle/temp/install_kaggle.sh
  SKIP_VCFORGE=1 bash /kaggle/temp/install_kaggle.sh
fi

cd "$PROJECT_DIR"
if [[ -f "$PROJECT_DIR/.kaggle_env" ]]; then
  # shellcheck disable=SC1091
  source "$PROJECT_DIR/.kaggle_env"
fi
export PATH="$PROJECT_DIR/.tools:$HOME/.local/bin:$PATH"
export HF_TOKEN RVC_HF_TOKEN="$HF_TOKEN"
export RVC_HF_REPO RVC_HF_MODEL_FILE RVC_HF_INDEX_FILE RVC_HF_LOCAL_NAME

if [[ "${SKIP_VCFORGE:-0}" != "1" ]]; then
  say '2/3 — تثبيت وتهيئة VCClient Forge داخل /kaggle/temp ودمج النموذج وتشغيل الخادم...'
  bash "$PROJECT_DIR/scripts/kaggle/setup_vcforge_kaggle.sh" --require-model
fi

RVC_AUTH_TOKEN="${RVC_AUTH_TOKEN:-$(python3 -c 'import secrets; print(secrets.token_urlsafe(48))')}"
export RVC_AUTH_TOKEN RVC_AUTH_ENABLED=true

if [[ -n "${NGROK_TOKEN:-${NGROK_AUTHTOKEN:-}}" ]]; then
  export RVC_TUNNEL_PROVIDER=ngrok
else
  export RVC_TUNNEL_PROVIDER=auto
fi
export RVC_TUNNEL_VERIFY_TIMEOUT_S=40
export RVC_TUNNEL_WATCHDOG_INTERVAL_S=10
export RVC_TUNNEL_RESTART_LIMIT=12
export RVC_TUNNEL_VERIFY_LIMIT="${RVC_TUNNEL_VERIFY_LIMIT:-20}"

printf '\n+======================================================================+\n'
printf '| مفتاح دخول واجهة RVC على Kaggle: %s\n' "$RVC_AUTH_TOKEN"
printf '+======================================================================+\n\n'

say "3/3 — تشغيل VoiceCall Web Studio والنفق العام (VCClient Forge يعمل على ${VC_FORGE_PORT:-18888})..."
exec uv run --project "$PROJECT_DIR" rvc-platform web --host 0.0.0.0 --port "${RVC_SERVER_PORT:-8320}" --tunnel
