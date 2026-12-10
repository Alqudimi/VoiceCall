#!/usr/bin/env bash
# =============================================================================
# scripts/vcforge/setup_vcforge.sh
# Shared VCClient Forge full-setup helper called by platform curl-bash scripts
# (ubuntu, runpod, colab, kaggle).
#
# Performs cleanly in order:
#   1. Resolves VoiceCall root & python (.venv) without disturbing CUDA wheels
#   2. Clones/updates vcclient-forge + syncs isolated Python 3.14 backend
#   3. Configures user-space/system PipeWire (best-effort, headless safe)
#   4. Downloads/reuses HF model & merges (.pth + .index -> ONNX) into Forge
#   5. Starts VCClient Forge server and verifies live REST health
# =============================================================================
set -Eeuo pipefail

log()  { printf '\033[1;36m[vcforge-setup]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[vcforge-warn]\033[0m %s\n' "$*" >&2; }
fail() { printf '\033[1;31m[vcforge-error]\033[0m %s\n' "$*" >&2; exit 1; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PROJECT_DIR="${RVC_PLATFORM_ROOT:-$DEFAULT_ROOT}"

REQUIRE_MODEL=0
NO_START=0
NO_VERIFY=0
PASSTHROUGH=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --project-dir)
      [[ $# -ge 2 ]] || fail "--project-dir requires a path"
      PROJECT_DIR="$2"
      shift 2
      ;;
    --require-model)
      REQUIRE_MODEL=1
      PASSTHROUGH+=("--require-model")
      shift
      ;;
    --no-start)
      NO_START=1
      PASSTHROUGH+=("--no-start")
      shift
      ;;
    --no-verify)
      NO_VERIFY=1
      PASSTHROUGH+=("--no-verify")
      shift
      ;;
    --extra)
      [[ $# -ge 2 ]] || fail "--extra requires standard or nvidia"
      export VC_FORGE_EXTRA="$2"
      shift 2
      ;;
    *)
      warn "ignoring unknown argument: $1"
      shift
      ;;
  esac
done

[[ -f "$PROJECT_DIR/pyproject.toml" && -d "$PROJECT_DIR/src/rvc_platform" ]] || \
  fail "VoiceCall project root not found at: $PROJECT_DIR"

export RVC_PLATFORM_ROOT="$PROJECT_DIR"
export PATH="$HOME/.local/bin:$PATH"
export VC_FORGE_HOST="${VC_FORGE_HOST:-127.0.0.1}"
export VC_FORGE_PORT="${VC_FORGE_PORT:-18888}"
if [[ -z "${VC_FORGE_EXTRA:-}" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L 2>/dev/null | grep -q GPU; then
    VC_FORGE_EXTRA="nvidia"
  else
    VC_FORGE_EXTRA="standard"
  fi
fi
export VC_FORGE_EXTRA

if [[ -z "${RVC_HF_TOKEN:-}" ]]; then
  if [[ -n "${HF_TOKEN:-}" ]]; then
    export RVC_HF_TOKEN="$HF_TOKEN"
  elif [[ -n "${HUGGINGFACE_TOKEN:-}" ]]; then
    export RVC_HF_TOKEN="$HUGGINGFACE_TOKEN"
  fi
fi

command -v git >/dev/null 2>&1 || fail "git is required to install VCClient Forge"
if ! command -v uv >/dev/null 2>&1; then
  log "installing uv (required for VCClient Forge Python 3.14 backend)"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
command -v uv >/dev/null 2>&1 || fail "uv not found in PATH"

# Pick the synced project interpreter directly so `UV_NO_SYNC` / CUDA wheels stay untouched.
PY_BIN=""
for cand in \
  "${UV_PROJECT_ENVIRONMENT:-}/bin/python" \
  "$PROJECT_DIR/.venv/bin/python"
do
  if [[ -n "$cand" && -x "$cand" ]]; then
    PY_BIN="$cand"
    break
  fi
done

log "starting VCClient Forge setup (host=${VC_FORGE_HOST}, port=${VC_FORGE_PORT}, extra=${VC_FORGE_EXTRA})"
if [[ -n "$PY_BIN" ]]; then
  "$PY_BIN" "$PROJECT_DIR/scripts/vcforge/provision_vcforge.py" --project-root "$PROJECT_DIR" "${PASSTHROUGH[@]}"
else
  uv run --project "$PROJECT_DIR" --no-sync python "$PROJECT_DIR/scripts/vcforge/provision_vcforge.py" --project-root "$PROJECT_DIR" "${PASSTHROUGH[@]}"
fi

if [[ "$NO_START" == "0" ]]; then
  log "VCClient Forge server is active at http://${VC_FORGE_HOST}:${VC_FORGE_PORT} (model merged=${REQUIRE_MODEL:-auto})"
else
  log "VCClient Forge installation complete (--no-start)"
fi
