#!/usr/bin/env bash
# =============================================================================
# scripts/ubuntu/start_ubuntu.sh
# VoiceCall / Iraqi Voice Studio — Ubuntu curl-bash full setup & launcher
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/Alqudimi/VoiceCall/main/scripts/ubuntu/start_ubuntu.sh | bash
# Optional env:
#   HF_TOKEN=...           (enables private HF model download & Forge model merge)
#   GITHUB_TOKEN=...       (optional GitHub CLI login)
#   RVC_TUNNEL=1           (install cloudflared + launch with --tunnel & auth token)
#   RVC_SERVER_PORT=8320   VC_FORGE_PORT=18888   CUDA_VARIANT=cu128
# =============================================================================
set -Eeuo pipefail
umask 077

say() { printf '\n[VoiceCall/Ubuntu] %s\n' "$*"; }
warn() { printf '[VoiceCall/Ubuntu][تنبيه] %s\n' "$*" >&2; }
fail() { printf '[VoiceCall/Ubuntu][خطأ] %s\n' "$*" >&2; exit 1; }

GITHUB_TOKEN="${GITHUB_TOKEN:-${GH_TOKEN:-}}"
HF_TOKEN="${HF_TOKEN:-${HUGGINGFACE_TOKEN:-${RVC_HF_TOKEN:-}}}"
USE_TUNNEL="${RVC_TUNNEL:-0}"
for arg in "$@"; do
  case "$arg" in
    --tunnel) USE_TUNNEL=1 ;;
  esac
done

export RVC_HF_REPO="${RVC_HF_REPO:-eng7mi/Iraqi-v4}"
export RVC_HF_MODEL_FILE="${RVC_HF_MODEL_FILE:-best/model.pth}"
export RVC_HF_INDEX_FILE="${RVC_HF_INDEX_FILE:-best/index.index}"
export RVC_HF_LOCAL_NAME="${RVC_HF_LOCAL_NAME:-iraqi_voice}"
export RVC_HF_AUTO_DOWNLOAD="${RVC_HF_AUTO_DOWNLOAD:-true}"
export RVC_HF_AUTO_LOAD="${RVC_HF_AUTO_LOAD:-true}"

if [[ -n "$HF_TOKEN" ]]; then
  export HF_TOKEN RVC_HF_TOKEN="$HF_TOKEN"
fi

if [[ -n "$GITHUB_TOKEN" ]] && command -v gh >/dev/null 2>&1; then
  say "تسجيل الدخول عبر GitHub CLI..."
  printf '%s\n' "$GITHUB_TOKEN" | gh auth login --hostname github.com --with-token
  unset GITHUB_TOKEN GH_TOKEN
fi

DEFAULT_REPO="${IRAQI_VOICE_REPO:-https://github.com/Alqudimi/VoiceCall.git}"
DEFAULT_PROJECT_DIR="$HOME/iraqi-voice-platform"
if [[ -f pyproject.toml && -d src/rvc_platform ]]; then
  PROJECT_DIR="$(pwd -P)"
  say "استخدام نسخة المشروع الحالية: $PROJECT_DIR"
else
  PROJECT_DIR="${VOICECALL_DIR:-$DEFAULT_PROJECT_DIR}"
  if [[ -f "$PROJECT_DIR/pyproject.toml" && -d "$PROJECT_DIR/src/rvc_platform" ]]; then
    say "استخدام نسخة المشروع الموجودة: $PROJECT_DIR"
  else
    command -v git >/dev/null 2>&1 || fail "git غير مثبت على النظام؛ ثبّته أولاً عبر apt install -y git."
    [[ ! -e "$PROJECT_DIR" ]] || fail "المسار موجود لكنه ليس نسخة VoiceCall: $PROJECT_DIR"
    say "استنساخ المشروع إلى $PROJECT_DIR..."
    git clone --depth 1 "$DEFAULT_REPO" "$PROJECT_DIR"
  fi
fi

cd "$PROJECT_DIR"
export RVC_PLATFORM_ROOT="$PROJECT_DIR"

# Detect best CUDA wheel automatically on NVIDIA hosts when CUDA_VARIANT is unset.
if [[ -z "${CUDA_VARIANT:-}" ]] && command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  DRIVER_CUDA="$(nvidia-smi 2>/dev/null | sed -nE 's/.*CUDA Version: ([0-9.]+).*/\1/p' | head -n 1 || true)"
  case "$DRIVER_CUDA" in
    13.*|12.8*|12.9*) export CUDA_VARIANT="cu128" ;;
    12.[2-7]*)        export CUDA_VARIANT="cu126" ;;
    11.*|12.0*|12.1*) export CUDA_VARIANT="cu118" ;;
    *)                export CUDA_VARIANT="cu128" ;;
  esac
  say "اكتشاف NVIDIA GPU (${DRIVER_CUDA:-CUDA}) -> اختيار $CUDA_VARIANT"
fi

say "1/3 — تثبيت المنصة الأساسية والأصول عبر مثبت Ubuntu..."
bash "$PROJECT_DIR/scripts/ubuntu/install_ubuntu.sh" --skip-vcforge
export PATH="$HOME/.local/bin:$PATH"

if command -v nvidia-smi >/dev/null 2>&1 && [[ -x "$PROJECT_DIR/.venv/bin/python" ]]; then
  TORCH_CUDA="$("$PROJECT_DIR/.venv/bin/python" -c 'import torch; print(torch.version.cuda or "")' 2>/dev/null || true)"
  if [[ -n "$TORCH_CUDA" ]]; then
    export UV_NO_SYNC=1
    say "حفظ عجلات PyTorch CUDA ${TORCH_CUDA} عبر UV_NO_SYNC=1."
  fi
fi

say "2/3 — تثبيت وإعداد VCClient Forge بالكامل ودمج النموذج وتشغيل الخادم..."
VCFORGE_ARGS=()
if [[ -n "${RVC_HF_TOKEN:-}" ]]; then
  VCFORGE_ARGS+=("--require-model")
fi
bash "$PROJECT_DIR/scripts/ubuntu/setup_vcforge_ubuntu.sh" "${VCFORGE_ARGS[@]}"

WEB_ARGS=(web --host "${RVC_HOST:-0.0.0.0}" --port "${RVC_SERVER_PORT:-8320}")
if [[ "$USE_TUNNEL" == "1" ]]; then
  if [[ -f "$PROJECT_DIR/scripts/common/install_cloudflared.sh" ]]; then
    # shellcheck disable=SC1091
    source "$PROJECT_DIR/scripts/common/install_cloudflared.sh"
    install_cloudflared_user "$HOME/.local/bin"
  fi
  RVC_AUTH_TOKEN="${RVC_AUTH_TOKEN:-$(python3 -c 'import secrets; print(secrets.token_urlsafe(48))')}"
  export RVC_AUTH_TOKEN RVC_AUTH_ENABLED=true
  printf '\n+======================================================================+\n'
  printf '| مفتاح دخول واجهة RVC (Token): %s\n' "$RVC_AUTH_TOKEN"
  printf '+======================================================================+\n\n'
  WEB_ARGS+=(--tunnel)
else
  export RVC_AUTH_ENABLED="${RVC_AUTH_ENABLED:-false}"
  export RVC_TUNNEL_ENABLED="${RVC_TUNNEL_ENABLED:-false}"
fi

say "3/3 — تشغيل مشروع VoiceCall بالكامل (الواجهة الرئيسية + خادم VCClient Forge يعمل على ${VC_FORGE_PORT:-18888})..."
exec uv run --project "$PROJECT_DIR" rvc-platform "${WEB_ARGS[@]}"
