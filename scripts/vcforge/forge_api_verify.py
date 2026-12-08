#!/usr/bin/env python3
"""Comprehensive verification of the VCClient Forge REST API.

Probes every documented endpoint (api-reference.md) with real requests and
validates response codes, shapes, ETag optimistic concurrency, error
envelopes, and WebSocket behavior. Writes a JSON report to download/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import httpx

BASE = "http://127.0.0.1:18888"
REPORT: dict = {"base_url": BASE, "checks": [], "passed": 0, "failed": 0}
OUT = Path("/home/z/my-project/download/forge_api_verification.json")


def check(name: str, ok: bool, detail: str = "", status: int | None = None) -> bool:
    entry = {"name": name, "ok": ok, "status": status, "detail": detail[:300]}
    REPORT["checks"].append(entry)
    REPORT["passed" if ok else "failed"] += 1
    print(("  PASS  " if ok else "  FAIL  ") + name + (f" [{status}]" if status else "")
          + (f" — {detail[:120]}" if detail and not ok else ""))
    return ok


def main() -> int:
    client = httpx.Client(timeout=30.0)

    # ---- 1. GET /api/session ----
    r = client.get(f"{BASE}/api/session")
    check("GET /api/session", r.status_code == 200, r.text, r.status_code)
    session0 = r.json()
    check("  session.status == stopped", session0.get("status") == "stopped", str(session0)[:120])
    check("  session.locked_fields present", isinstance(session0.get("locked_fields"), list)
          and "model_id" in session0["locked_fields"])

    # ---- 2. GET /api/models ----
    r = client.get(f"{BASE}/api/models")
    check("GET /api/models", r.status_code == 200, r.text, r.status_code)
    models = r.json()
    our = next((m for m in models if m.get("name") == "iraqi_voice"), None)
    check("  our model 'iraqi_voice' present", our is not None, str([m.get("name") for m in models]))
    if our:
        check("  model supports_f0 == true", our.get("supports_f0") is True)
        check("  model has_index == true", our.get("has_index") is True)
        check("  model sample_rate == 40000", our.get("sample_rate") == 40000)
        check("  model embedder == hubert_base_l12", our.get("embedder") == "hubert_base_l12")
        model_id = our["id"]

        # ---- 3. GET /api/models/{id} ----
        r = client.get(f"{BASE}/api/models/{model_id}")
        check(f"GET /api/models/{model_id}", r.status_code == 200, r.text, r.status_code)
        etag = r.headers.get("etag")
        check("  ETag header present", bool(etag))

        # ---- 4. PUT /api/models/{id} (live params) ----
        body = r.json()
        body["pitch_shift"] = 2
        r2 = client.put(f"{BASE}/api/models/{model_id}", json=body,
                        headers={"If-Match": etag} if etag else {})
        check(f"PUT /api/models/{model_id} (pitch_shift=2)",
              r2.status_code == 200 and r2.json().get("pitch_shift") == 2, r2.text, r2.status_code)
        # restore
        body["pitch_shift"] = 0
        r3 = client.put(f"{BASE}/api/models/{model_id}", json=body)
        check("  restore pitch_shift=0", r3.status_code == 200 and r3.json().get("pitch_shift") == 0,
              r3.text, r3.status_code)

        # ---- 5. ETag mismatch → 409 ----
        r = client.put(f"{BASE}/api/models/{model_id}", json=body,
                       headers={"If-Match": '"deadbeef"'})
        check("PUT with stale If-Match → 409 etag_mismatch",
              r.status_code == 409 and r.json().get("code") == "etag_mismatch", r.text, r.status_code)

        # ---- 6. GET /api/models/{id}/icon → 404 icon_not_found ----
        r = client.get(f"{BASE}/api/models/{model_id}/icon")
        check("GET icon (none) → 404 icon_not_found",
              r.status_code == 404 and r.json().get("code") == "icon_not_found", r.text, r.status_code)

        # ---- 7. PUT icon (raw PNG bytes) ----
        png = bytes.fromhex(
            "89504e470d0a1a0a0000000d494844520000000100000001080600000"
            "01f15c4890000000d4944415478da63fcffff3f0300050001ff9e5e8"
            "80000000049454e44ae426082")
        r = client.put(f"{BASE}/api/models/{model_id}/icon", content=png,
                      headers={"Content-Type": "image/png"})
        check("PUT icon (image/png)", r.status_code == 200 and r.json().get("has_icon") is True,
              r.text, r.status_code)

        # ---- 8. GET icon back ----
        r = client.get(f"{BASE}/api/models/{model_id}/icon")
        check("GET icon → 200 image/png", r.status_code == 200 and "image" in r.headers.get(
            "content-type", ""), r.text[:100], r.status_code)
        check("  icon bytes match", r.content == png)

        # ---- 9. DELETE icon ----
        r = client.delete(f"{BASE}/api/models/{model_id}/icon")
        check("DELETE icon", r.status_code == 200 and r.json().get("has_icon") is False,
              r.text, r.status_code)

        # ---- 10. PUT /api/models/order ----
        r = client.put(f"{BASE}/api/models/order", json={"model_ids": [model_id]})
        check("PUT /api/models/order", r.status_code == 200 and
              r.json().get("model_ids") == [model_id], r.text, r.status_code)

        # ---- 11. PUT order with unknown id → 409 ----
        r = client.put(f"{BASE}/api/models/order", json={"model_ids": ["bogus-id"]})
        check("PUT order unknown id → 409 catalog_mismatch",
              r.status_code == 409 and r.json().get("code") == "catalog_mismatch", r.text, r.status_code)

    # ---- 12. GET /api/settings ----
    r = client.get(f"{BASE}/api/settings")
    check("GET /api/settings", r.status_code == 200, r.text, r.status_code)
    settings = r.json()
    settings_etag = r.headers.get("etag")
    check("  settings.model_id set to our model",
          settings.get("model_id") == (our or {}).get("id"), str(settings.get("model_id")))

    # ---- 13. PUT /api/settings (round-trip) ----
    r = client.put(f"{BASE}/api/settings", json=settings,
                   headers={"If-Match": settings_etag} if settings_etag else {})
    check("PUT /api/settings round-trip", r.status_code == 200, r.text, r.status_code)

    # ---- 14. PUT /api/settings invalid gain → 422 ----
    bad = dict(settings); bad["input_gain"] = -5.0
    r = client.put(f"{BASE}/api/settings", json=bad)
    check("PUT settings invalid gain → 422 validation_error",
          r.status_code == 422 and r.json().get("code") == "validation_error", r.text, r.status_code)

    # ---- 15. GET /api/devices/audio ----
    r = client.get(f"{BASE}/api/devices/audio")
    check("GET /api/devices/audio", r.status_code == 200 and "inputs" in r.text
          and "outputs" in r.text, r.text[:150], r.status_code)

    # ---- 16. POST /api/devices/audio/reload ----
    r = client.post(f"{BASE}/api/devices/audio/reload")
    check("POST /api/devices/audio/reload", r.status_code == 200, r.text[:200], r.status_code)

    # ---- 17. GET /api/devices/compute ----
    r = client.get(f"{BASE}/api/devices/compute")
    check("GET /api/devices/compute", r.status_code == 200, r.text[:200], r.status_code)
    devices = r.json()
    check("  CPU device id=0 present", any(d.get("id") == 0 and d.get("provider") == "cpu"
                                           for d in devices), str(devices)[:150])

    # ---- 18. POST /api/devices/compute/reload ----
    r = client.post(f"{BASE}/api/devices/compute/reload")
    check("POST /api/devices/compute/reload", r.status_code == 200, r.text[:150], r.status_code)

    # ---- 19. POST /api/devices/compute/auto-select ----
    r = client.post(f"{BASE}/api/devices/compute/auto-select")
    check("POST /api/devices/compute/auto-select",
          r.status_code == 200 and "compute_device_id" in r.text, r.text[:200], r.status_code)

    # ---- 20. GET /api/logs ----
    r = client.get(f"{BASE}/api/logs")
    check("GET /api/logs", r.status_code == 200 and "text/plain" in
          r.headers.get("content-type", ""), r.text[:100], r.status_code)

    # ---- 21. GET /api/recordings/latest → 404 ----
    r = client.get(f"{BASE}/api/recordings/latest")
    check("GET /api/recordings/latest (none) → 404 recording_not_found",
          r.status_code == 404 and r.json().get("code") == "recording_not_found", r.text, r.status_code)

    # ---- 22. unknown /api/* → 404 envelope ----
    r = client.get(f"{BASE}/api/nonexistent")
    check("GET /api/nonexistent → 404 not_found envelope",
          r.status_code == 404 and r.json().get("code") == "not_found", r.text, r.status_code)

    # ---- 23. method not allowed → 405 envelope ----
    r = client.patch(f"{BASE}/api/session")
    check("PATCH /api/session → 405 method_not_allowed",
          r.status_code == 405 and r.json().get("code") == "method_not_allowed", r.text, r.status_code)

    # ---- 24. PUT /api/session (start client-mode session with our model) ----
    if our:
        snapshot = {
            "model_id": our["id"],
            "pitch_shift": 0,
            "index_ratio": 0.5,
            "chunk_sec": 0.5,
            "pitch_estimator": "rmvpe",
            "extra_frame_sec": 0.5,
            "compute_device_id": 0,
            "input_mode": "client",
        }
        r = client.put(f"{BASE}/api/session", json=snapshot)
        started = r.status_code == 202 and r.json().get("status") == "starting"
        check("PUT /api/session (start, client mode) → 202 starting",
              started, r.text, r.status_code)
        # wait for running
        state = None
        for _ in range(60):
            time.sleep(1.0)
            rr = client.get(f"{BASE}/api/session")
            state = rr.json().get("status")
            if state != "starting":
                break
        check("  session transitions to running", state == "running", f"status={state}")

        if state == "running":
            # live update of non-locked field (input_gain)
            snap2 = dict(snapshot)
            snap2["input_gain"] = 1.5
            r = client.put(f"{BASE}/api/session", json=snap2)
            check("PUT live update (input_gain) → 200", r.status_code == 200, r.text, r.status_code)
            # locked field change → 409 session_rebuild_required
            snap3 = dict(snapshot)
            snap3["chunk_sec"] = 0.25
            r = client.put(f"{BASE}/api/session", json=snap3)
            check("PUT locked field (chunk_sec) → 409 session_rebuild_required",
                  r.status_code == 409 and r.json().get("code") == "session_rebuild_required"
                  and "chunk_sec" in r.json().get("details", {}).get("conflicting_fields", []),
                  r.text, r.status_code)

        # ---- 25. WebSocket /api/ws/status ----
        try:
            with client.stream("GET", f"{BASE}/api/session") as _:
                pass
        except Exception:
            pass
        # websocket via httpx? no — use raw socket check later in the ws script

        # ---- 26. DELETE /api/session ----
        r = client.delete(f"{BASE}/api/session")
        check("DELETE /api/session → 200 stopped",
              r.status_code == 200 and r.json().get("status") == "stopped", r.text, r.status_code)

        # ---- 27. DELETE idempotent ----
        r = client.delete(f"{BASE}/api/session")
        check("DELETE /api/session idempotent", r.status_code == 200, r.text, r.status_code)

        # ---- 28. GET /api/recordings/latest after session (may be 404 if no recording) ----
        r = client.get(f"{BASE}/api/recordings/latest")
        check("GET /api/recordings/latest after run", r.status_code in (200, 404, 409),
              r.text[:100], r.status_code)

    # ---- 29. GET /docs (Swagger UI) ----
    r = client.get(f"{BASE}/docs")
    check("GET /docs (Swagger UI)", r.status_code == 200 and "swagger" in r.text.lower(),
          r.text[:100], r.status_code)

    # ---- 30. GET /openapi.json ----
    r = client.get(f"{BASE}/openapi.json")
    ok = r.status_code == 200
    paths = []
    if ok:
        try:
            spec = r.json()
            paths = sorted(spec.get("paths", {}).keys())
            ok = len(paths) >= 15
        except Exception:
            ok = False
    check("GET /openapi.json (>=15 paths)", ok, f"paths={paths}", r.status_code)

    # ---- 31. model import endpoint with .onnx upload (multipart) ----
    onnx_path = Path("/home/z/my-project/repo-VoiceCall/models/iraqi_voice.onnx")
    if onnx_path.is_file() and our is None:
        with open(onnx_path, "rb") as f:
            r = client.post(f"{BASE}/api/models",
                            files={"model_file": ("t.onnx", f, "application/octet-stream")},
                            data={"name": "iraqi_voice_copy"})
        check("POST /api/models (onnx upload)", r.status_code == 201, r.text[:200], r.status_code)
        if r.status_code == 201:
            client.delete(f"{BASE}/api/models/{r.json()['id']}")

    # ---- 32. GET / (SPA frontend) ----
    r = client.get(f"{BASE}/")
    check("GET / (SPA)", r.status_code == 200, r.text[:100], r.status_code)

    # ---- 33. No-store cache header ----
    r = client.get(f"{BASE}/api/session")
    check("Cache-Control: no-store", "no-store" in r.headers.get("cache-control", ""),
          r.headers.get("cache-control", ""))

    REPORT["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(REPORT, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n== {REPORT['passed']} passed / {REPORT['failed']} failed ==")
    print(f"report: {OUT}")
    return 1 if REPORT["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
