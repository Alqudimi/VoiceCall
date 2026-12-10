#!/usr/bin/env bash
# =============================================================================
# scripts/colab/setup_vcforge_colab.sh
# Google Colab VCClient Forge setup wrapper:
#   - Uses fast /content local checkout + /tmp user-space PipeWire runtime
#   - Respects colab_wire_env / .colab_env and keeps UV_NO_SYNC=1 for GPU torch
#   - Clones/syncs vcclient-forge, merges HF model -> ONNX, starts Forge server
# =============================================================================
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${RVC_PLATFORM_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"

export RVC_PLATFORM_ROOT="$PROJECT_ROOT"
export VC_FORGE_HOST="${VC_FORGE_HOST:-127.0.0.1}"
export VC_FORGE_PORT="${VC_FORGE_PORT:-18888}"
export VC_FORGE_RUNTIME_DIR="${VC_FORGE_RUNTIME_DIR:-/tmp/xdgh-colab-${UID:-$(id -u)}}"
if [[ -z "${VC_FORGE_EXTRA:-}" ]] && command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L 2>/dev/null | grep -q GPU; then
  export VC_FORGE_EXTRA="nvidia"
else
  export VC_FORGE_EXTRA="${VC_FORGE_EXTRA:-standard}"
fi

exec bash "$PROJECT_ROOT/scripts/vcforge/setup_vcforge.sh" --project-dir "$PROJECT_ROOT" "$@"
