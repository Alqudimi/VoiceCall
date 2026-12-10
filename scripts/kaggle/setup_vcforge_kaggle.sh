#!/usr/bin/env bash
# =============================================================================
# scripts/kaggle/setup_vcforge_kaggle.sh
# Kaggle Notebook VCClient Forge setup wrapper:
#   - Places heavy vcclient-forge checkout + Python 3.14 venv in /kaggle/temp
#     (VC_FORGE_ROOT) so /kaggle/working stays within Kaggle's 20GB quota
#   - Uses headless user-space PipeWire under /kaggle/temp/.../xdgh
#   - Merges restored or HF voice model -> ONNX, starts Forge server, verifies API
# =============================================================================
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${RVC_PLATFORM_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"

if [[ -f "$PROJECT_ROOT/.kaggle_env" ]]; then
  # Preserve caller overrides while loading Kaggle runtime paths
  _saved_hf_token="${RVC_HF_TOKEN:-${HF_TOKEN:-}}"
  _saved_forge_extra="${VC_FORGE_EXTRA:-}"
  _saved_forge_port="${VC_FORGE_PORT:-}"
  # shellcheck disable=SC1091
  source "$PROJECT_ROOT/.kaggle_env"
  [[ -n "$_saved_hf_token" ]] && export RVC_HF_TOKEN="$_saved_hf_token" HF_TOKEN="$_saved_hf_token"
  [[ -n "$_saved_forge_extra" ]] && export VC_FORGE_EXTRA="$_saved_forge_extra"
  [[ -n "$_saved_forge_port" ]] && export VC_FORGE_PORT="$_saved_forge_port"
fi

RUNTIME_DIR="${KAGGLE_RUNTIME_DIR:-/kaggle/temp/iraqi_voice_runtime}"
mkdir -p "$RUNTIME_DIR"

export RVC_PLATFORM_ROOT="$PROJECT_ROOT"
export VC_FORGE_HOST="${VC_FORGE_HOST:-127.0.0.1}"
export VC_FORGE_PORT="${VC_FORGE_PORT:-18888}"
export VC_FORGE_ROOT="${VC_FORGE_ROOT:-$RUNTIME_DIR/vcclient-forge}"
export VC_FORGE_RUNTIME_DIR="${VC_FORGE_RUNTIME_DIR:-$RUNTIME_DIR/xdgh}"
if [[ -z "${VC_FORGE_EXTRA:-}" ]] && command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L 2>/dev/null | grep -q GPU; then
  export VC_FORGE_EXTRA="nvidia"
else
  export VC_FORGE_EXTRA="${VC_FORGE_EXTRA:-standard}"
fi

exec bash "$PROJECT_ROOT/scripts/vcforge/setup_vcforge.sh" --project-dir "$PROJECT_ROOT" "$@"
