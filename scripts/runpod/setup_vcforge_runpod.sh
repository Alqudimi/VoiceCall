#!/usr/bin/env bash
# =============================================================================
# scripts/runpod/setup_vcforge_runpod.sh
# RunPod GPU pod VCClient Forge setup wrapper:
#   - Uses persistent /workspace checkout when available
#   - Uses headless user-space PipeWire runtime under /tmp/xdgh-runpod-*
#   - Installs/syncs vcclient-forge (Python 3.14), merges HF model -> ONNX,
#     starts Forge backend server (127.0.0.1:18888) and verifies API health.
# =============================================================================
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${RVC_PLATFORM_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"

export RVC_PLATFORM_ROOT="$PROJECT_ROOT"
export VC_FORGE_HOST="${VC_FORGE_HOST:-127.0.0.1}"
export VC_FORGE_PORT="${VC_FORGE_PORT:-18888}"
export VC_FORGE_RUNTIME_DIR="${VC_FORGE_RUNTIME_DIR:-/tmp/xdgh-runpod-${UID:-$(id -u)}}"
if [[ -z "${VC_FORGE_EXTRA:-}" ]] && command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L 2>/dev/null | grep -q GPU; then
  export VC_FORGE_EXTRA="nvidia"
else
  export VC_FORGE_EXTRA="${VC_FORGE_EXTRA:-standard}"
fi

exec bash "$PROJECT_ROOT/scripts/vcforge/setup_vcforge.sh" --project-dir "$PROJECT_ROOT" "$@"
