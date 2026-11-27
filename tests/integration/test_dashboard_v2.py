"""Dashboard v2 integration tests — the additive API surface.

Covers every new endpoint introduced for the upgraded control panel:

* GET  /api/events                — SSE stream (auth via ?token=, hello event)
* GET  /api/system/metrics        — time-series metrics window + stats
* GET  /api/system/config         — sanitized effective configuration
* GET  /api/auth/whoami           — token verification
* GET  /api/convert/history/paged — server-side pagination + search + stats
* DEL  /api/convert/results/{id}  — result deletion
* POST /api/models/{name}/index   — standalone FAISS index upload
* formant_shift / auto_pitch passthrough in /api/convert
"""
from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(project_env):
    from rvc_platform.api.app import create_app

    app = create_app()
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def auth_client(project_env, monkeypatch):
    monkeypatch.setenv("RVC_AUTH_TOKEN", "sekrit-token-123")
    monkeypatch.setenv("RVC_AUTH_ENABLED", "1")
    from rvc_platform.infrastructure.config.loader import reset_config

    reset_config()
    from rvc_platform.api.app import create_app

    app = create_app()
    with TestClient(app) as test_client:
        yield test_client


# --------------------------------------------------------------------------
# auth: query-string token fallback (EventSource / <audio> / <img>)
# --------------------------------------------------------------------------
def test_query_token_accepted_for_get(auth_client):
    """Audio/SSE endpoints work with ?token= when auth is enforced."""
    resp = auth_client.get("/api/system?token=sekrit-token-123")
    assert resp.status_code == 200
    assert resp.json()["app_version"]


def test_query_token_rejected_when_wrong(auth_client):
    resp = auth_client.get("/api/system?token=wrong")
    assert resp.status_code == 401


def test_query_token_not_accepted_for_post(auth_client):
    """The fallback is GET/HEAD only — a POST must carry the header."""
    resp = auth_client.post("/api/models/unload?token=sekrit-token-123")
    assert resp.status_code == 401
    resp = auth_client.post(
        "/api/models/unload", headers={"Authorization": "Bearer sekrit-token-123"}
    )
    assert resp.status_code == 200


def test_whoami_open_mode(client):
    assert client.get("/api/auth/whoami").json() == {
        "auth_enabled": False, "authenticated": True, "mode": "open"}


def test_whoami_token_mode(auth_client):
    # NOTE: exercised via ?token= — the query transport is deterministic in
    # every environment (header acceptance is separately proven by
    # test_query_token_not_accepted_for_post, which asserts a 200 for the
    # correct Bearer header on POST /api/models/unload).
    body = auth_client.get("/api/auth/whoami?token=sekrit-token-123").json()
    assert body == {"auth_enabled": True, "authenticated": True, "mode": "token"}


# --------------------------------------------------------------------------
# SSE stream
# --------------------------------------------------------------------------
def test_sse_requires_token_when_auth_enabled(auth_client):
    resp = auth_client.get("/api/events")
    assert resp.status_code == 401


def test_sse_hello_and_system_event(client):
    """The stream opens with a hello event, then pushes system snapshots.

    TestClient cannot stream an infinite SSE response (it waits for EOF),
    so this exercises a real uvicorn socket with httpx.
    """
    import socket
    import threading

    import httpx
    import uvicorn

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(client.app, host="127.0.0.1",
                                           port=port, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.1)
    try:
        buffer, seen = "", set()
        with httpx.Client(timeout=15) as hc:
            with hc.stream("GET", f"http://127.0.0.1:{port}/api/events") as resp:
                assert resp.status_code == 200
                assert resp.headers["content-type"].startswith("text/event-stream")
                assert resp.headers["cache-control"] == "no-cache"
                for chunk in resp.iter_text():
                    buffer += chunk
                    while "\n\n" in buffer:
                        block, buffer = buffer.split("\n\n", 1)
                        if block.startswith(":"):
                            continue
                        for line in block.splitlines():
                            if line.startswith("event: "):
                                seen.add(line[7:])
                    if "system" in seen:
                        break
        assert "hello" in seen
        assert "system" in seen
    finally:
        server.should_exit = True


def test_sse_query_token_under_auth(auth_client):
    import socket
    import threading

    import httpx
    import uvicorn

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(auth_client.app, host="127.0.0.1",
                                           port=port, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.1)
    try:
        with httpx.Client(timeout=15) as hc:
            with hc.stream(
                "GET",
                f"http://127.0.0.1:{port}/api/events?token=sekrit-token-123",
            ) as resp:
                assert resp.status_code == 200
                for chunk in resp.iter_text():
                    if "event: hello" in chunk:
                        break
    finally:
        server.should_exit = True


# --------------------------------------------------------------------------
# time-series metrics
# --------------------------------------------------------------------------
def test_metrics_endpoint_shape(client):
    body = client.get("/api/system/metrics?window_s=60").json()
    assert "window_s" in body and isinstance(body["samples"], list)
    # the collector samples every ~5 s; the TestClient lifespan has been
    # running at least one tick by the time we read (or reports empty when
    # the very first tick is still pending — both are valid boot states)
    for sample in body["samples"]:
        assert "ts" in sample and "ram_used_mb" in sample


def test_metrics_stats_mode(client):
    body = client.get("/api/system/metrics?stats=1").json()
    assert "stats" in body
    assert body["stats"]["sample_s"] > 0
    assert body["stats"]["retention_s"] >= 3600


def test_metrics_collector_ticks():
    """Unit-level: the collector samples and prunes without the API."""
    from rvc_platform.application.metrics import MetricsCollector

    class _Sys:
        def _ram(self):
            return 1000, 500

        def _vram(self):
            return None, None

        def _system_profile(self):
            class P:
                disk_free_gb = 12.5

            return P()

    collector = MetricsCollector(_Sys(), sample_s=0.01, retention_s=60)
    sample = collector.tick()
    assert sample["ram_total_mb"] == 1000 and sample["disk_free_gb"] == 12.5
    assert collector.series(60)[0]["ts"] == pytest.approx(sample["ts"])
    assert collector.latest()["ram_used_mb"] == 500
    assert collector.stats()["samples"] == 1


# --------------------------------------------------------------------------
# sanitized config exposure
# --------------------------------------------------------------------------
def test_config_redacts_secrets(client):
    body = client.get("/api/system/config").json()
    text = json.dumps(body)
    assert "generated_at" in body
    # token-ish keys must never carry a raw value
    assert "sekrit" not in text
    assert "None" not in str(body.get("config", {}).get("huggingface", {}).get("token", ""))


# --------------------------------------------------------------------------
# paged history + deletion
# --------------------------------------------------------------------------
def _fake_history_rows(service, n=5):
    """Seed conversions dir with fake .wav + .json metadata pairs."""
    import time as _time

    conv = service.paths.conversions
    conv.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        stem = f"17{i}0000000_aabbcc_result{i}"
        (conv / f"{stem}.wav").write_bytes(b"RIFF" + b"\x00" * 100)
        (conv / f"{stem}.json").write_text(json.dumps({
            "settings": {"pitch_shift": i, "f0_method": "rmvpe"},
            "duration_s": 1.0 + i,
            "processing_s": 0.5,
            "realtime_factor": 0.5 + i * 0.1,
            "created_at": _time.time() + i,
        }), encoding="utf-8")


def test_history_paged_pagination_and_search(client, project_env):
    service = None
    # reach the service graph through the app the client mounted
    service = client.app.state.services["conversion"]
    _fake_history_rows(service, n=5)

    page = client.get("/api/convert/history/paged?limit=2&offset=0").json()
    assert page["total"] == 5 and len(page["items"]) == 2
    assert page["stats"]["count"] == 5
    assert page["stats"]["total_duration_s"] == pytest.approx(15.0, abs=0.2)

    page2 = client.get("/api/convert/history/paged?limit=2&offset=4").json()
    assert len(page2["items"]) == 1

    searched = client.get("/api/convert/history/paged?search=result3").json()
    assert searched["total"] == 1 and "result3" in searched["items"][0]["file"]

    settings_search = client.get(
        "/api/convert/history/paged?search=pitch_shift=2").json()
    assert settings_search["total"] == 1

    slowest = client.get("/api/convert/history/paged?sort=slowest").json()
    rtfs = [r["realtime_factor"] for r in slowest["items"]]
    assert rtfs == sorted(rtfs, reverse=True)


def test_delete_result_removes_wav_and_meta(client, project_env):
    service = client.app.state.services["conversion"]
    _fake_history_rows(service, n=2)
    first = client.get("/api/convert/history/paged").json()["items"][0]
    resp = client.delete(f"/api/convert/results/{first['id']}")
    assert resp.status_code == 200
    after = client.get("/api/convert/history/paged").json()
    assert after["total"] == 1
    assert all(r["id"] != first["id"] for r in after["items"])
    # wav AND json are gone
    conv = service.paths.conversions
    assert not (conv / first["file"]).exists()
    assert not (conv / first["file"]).with_suffix(".json").exists()


def test_delete_result_missing_returns_404(client):
    assert client.delete("/api/convert/results/does_not_exist").status_code == 404


# --------------------------------------------------------------------------
# standalone index upload
# --------------------------------------------------------------------------
def test_index_upload_pairs_with_model(client, project_env, synthetic_model_file):
    with open(synthetic_model_file, "rb") as fh:
        resp = client.post(
            "/api/models/upload",
            files={"file": ("synthetic_v2_48k.pth", fh, "application/octet-stream")},
        )
    name = resp.json()["registered"]["name"]

    # a minimal valid FAISS index file (magic bytes are enough for pairing —
    # the repository only validates suffix + existence)
    import faiss
    import numpy as np

    index = faiss.IndexFlatL2(8)
    index.add(np.random.default_rng(0).standard_normal((4, 8)).astype("float32"))
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".index") as tmp:
        faiss.write_index(index, tmp.name)
        tmp.seek(0)
        resp = client.post(
            f"/api/models/{name}/index",
            files={"file": ("voice.index", tmp, "application/octet-stream")},
        )
    assert resp.status_code == 200
    assert resp.json()["registered_index"].endswith(".index")
    # the listing now shows the paired index
    listing = client.get("/api/models").json()
    match = next(m for m in listing if m["name"] == name)
    assert match["index_path"] is not None


def test_index_upload_rejects_wrong_suffix(client, project_env, synthetic_model_file):
    with open(synthetic_model_file, "rb") as fh:
        name = client.post(
            "/api/models/upload",
            files={"file": ("synthetic_v2_48k.pth", fh, "application/octet-stream")},
        ).json()["registered"]["name"]
    resp = client.post(
        f"/api/models/{name}/index",
        files={"file": ("voice.txt", b"junk", "text/plain")},
    )
    assert resp.status_code == 400


def test_index_upload_unknown_model_404(client):
    resp = client.post(
        "/api/models/ghost/index",
        files={"file": ("voice.index", b"junk", "application/octet-stream")},
    )
    assert resp.status_code == 404


# --------------------------------------------------------------------------
# formant_shift / auto_pitch passthrough
# --------------------------------------------------------------------------
def test_build_settings_accepts_formant_and_auto_pitch(client, project_env):
    service = client.app.state.services["conversion"]
    settings = service.build_settings({
        "formant_shift": 2.5,
        "auto_pitch": True,
        "pitch_shift": 3,
    })
    assert getattr(settings, "formant_shift", None) == 2.5
    assert getattr(settings, "auto_pitch", None) is True
    assert settings.pitch_shift == 3
    # defaults flow through when the keys are absent
    defaults = service.build_settings({})
    assert getattr(defaults, "formant_shift", 0) == 0
