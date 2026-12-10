#!/usr/bin/env python3
"""Cross-platform VCClient Forge full provisioner (Linux & Windows).

Runs inside the project's Python environment (called from platform setup
scripts in bash/PowerShell) to:
  1. Clone/update vcclient-forge
  2. Sync its isolated Python 3.14 backend environment
  3. Configure user-space headless PipeWire on Linux (skipped on Windows/macOS)
  4. Download/reuse the configured HuggingFace voice model (when token or local .pth exists)
  5. Start the VCClient Forge backend server and keep it running
  6. Import/merge the model (.pth + .index -> ONNX) and set it as default
  7. Verify all Forge REST API endpoints respond cleanly
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def _bootstrap_sys_path() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    src_dir = repo_root / "src"
    if src_dir.is_dir() and str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Provision VCClient Forge end-to-end")
    parser.add_argument("--project-root", default=None, help="Override RVC_PLATFORM_ROOT")
    parser.add_argument("--require-model", action="store_true",
                        help="Fail if HF token/local model is unavailable")
    parser.add_argument("--no-start", action="store_true",
                        help="Install and prepare Forge without starting its server")
    parser.add_argument("--no-verify", action="store_true",
                        help="Skip live HTTP verification after server startup")
    parser.add_argument("--json", action="store_true",
                        help="Emit final JSON summary on stdout")
    args = parser.parse_args(argv)

    if args.project_root:
        os.environ["RVC_PLATFORM_ROOT"] = str(Path(args.project_root).resolve())
    if not os.environ.get("RVC_HF_TOKEN") and os.environ.get("HF_TOKEN"):
        os.environ["RVC_HF_TOKEN"] = os.environ["HF_TOKEN"]

    _bootstrap_sys_path()
    from rvc_platform.application.vcforge_service import VCForgeError, VCForgeService
    from rvc_platform.infrastructure.config.loader import reset_config
    from rvc_platform.infrastructure.paths import reset_paths

    reset_paths()
    reset_config()

    svc = VCForgeService()

    def _on_progress(stage: str, pct: float, msg: str) -> None:
        print(f"[vcforge] [{stage}] {pct * 100:3.0f}% - {msg}", flush=True)

    try:
        result = svc.provision(
            start_server=not args.no_start,
            require_model=args.require_model,
            verify=not args.no_verify,
            progress_cb=_on_progress,
        )
    except VCForgeError as exc:
        print(f"[vcforge][error] {exc}", file=sys.stderr, flush=True)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"[vcforge][error] unexpected failure: {exc}", file=sys.stderr, flush=True)
        return 1

    st = result["status"]
    forge = st.get("forge", {})
    model = st.get("model", {})
    print(
        "[vcforge][ok] installed=%s running=%s imported=%s default=%s url=%s"
        % (
            forge.get("installed"),
            forge.get("server_running"),
            model.get("imported"),
            model.get("is_default"),
            forge.get("base_url"),
        ),
        flush=True,
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
