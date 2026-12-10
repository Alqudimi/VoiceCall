"""Unit tests for ModelHubService bundle pairing, zip safety, repo inspection & install pipeline."""
from __future__ import annotations

import time
import zipfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from rvc_platform.application.model_hub_service import (
    ModelHubJob,
    ModelHubService,
    _format_repo_entries_to_bundles,
    _safe_extract_zip,
    _select_extracted_artifacts,
    sanitize_local_name,
)
from rvc_platform.core.errors import SecurityError


def test_sanitize_local_name():
    assert sanitize_local_name("iraqi_v2.pth") == "iraqi_v2"
    assert sanitize_local_name("my-singer/sub.zip") == "my-singer_sub"
    assert sanitize_local_name("...", fallback="singer") == "singer"


def test_pair_bundles_matches_subdir_and_generic_stems():
    files = [
        {"path": "models/ali/model.pth", "kind": "model", "url": "https://x/ali.pth", "size_bytes": 100},
        {"path": "models/ali/index.index", "kind": "index", "url": "https://x/ali.index", "size_bytes": 50},
        {"path": "sara_v2.zip", "kind": "archive", "url": "https://x/sara.zip", "size_bytes": 200},
        {"path": "G_48000.pth", "kind": "model", "url": "https://x/G.pth", "size_bytes": 90},
    ]
    bundles = _format_repo_entries_to_bundles("Alqudimi/voices", files, "huggingface")
    assert [b["model_path"] for b in bundles] == [
        "models/ali/model.pth",
        "sara_v2.zip",
        "G_48000.pth",
    ]
    ali_b = bundles[0]
    assert ali_b["suggested_name"] == "ali"
    assert ali_b["index_path"] == "models/ali/index.index"
    assert bundles[1]["suggested_name"] == "sara_v2"
    assert bundles[2]["is_training_ckpt"] is True


def test_safe_extract_zip_rejects_traversal(tmp_path: Path):
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../../outside.pth", b"bad")
    with pytest.raises(SecurityError):
        _safe_extract_zip(evil_zip, tmp_path / "out")


def test_select_extracted_artifacts_prefers_inference_pth(tmp_path: Path):
    sub = tmp_path / "pack"
    sub.mkdir()
    (sub / "G_1000.pth").write_bytes(b"x" * 500)
    (sub / "layla.pth").write_bytes(b"y" * 200)
    (sub / "added_IVF_layla.index").write_bytes(b"idx" * 20)
    model_f, idx_f = _select_extracted_artifacts(tmp_path, "layla")
    assert model_f is not None and model_f.name == "layla.pth"
    assert idx_f is not None and idx_f.name == "added_IVF_layla.index"


def test_install_worker_downloads_registers_and_integrates_system_and_forge(project_env, tmp_path, monkeypatch):
    from rvc_platform.application import model_hub_service as mhs
    from rvc_platform.infrastructure.persistence.model_repository import ModelRepository

    repo = ModelRepository(project_env / "models")
    model_svc = MagicMock()
    model_svc.loaded.return_value = MagicMock(name="layla")
    vcforge = MagicMock()
    vcforge._server_running.return_value = True

    hub = ModelHubService(model_svc, repo, vcforge_service=vcforge)

    # Create dummy zip containing .pth + .index
    zip_src = tmp_path / "remote_layla.zip"
    with zipfile.ZipFile(zip_src, "w") as zf:
        zf.writestr("layla/layla.pth", b"FAKE_RVC_PTH")
        zf.writestr("layla/layla.index", b"FAKE_INDEX")

    from rvc_platform.core.entities import ModelInfo

    monkeypatch.setattr(mhs.engine_ckpt, "inspect_checkpoint", lambda p: {"sr": 40000, "f0": 1, "version": "v2", "info": "ok"})
    monkeypatch.setattr(repo, "_probe", lambda pth, idx: ModelInfo(
        name=pth.stem, path=pth, sample_rate=40000, f0=True, version="v2",
        info="ok", size_mb=0.1, created_at=time.time(), index_path=idx,
    ))
    monkeypatch.setattr(hub, "_ensure_inference_assets", lambda: None)

    def fake_stream(job, url, dest, headers, p_from, p_to, phase_label):
        dest.write_bytes(zip_src.read_bytes())
        hub._update(job, force=True, progress=p_to, received_bytes=dest.stat().st_size, total_bytes=dest.stat().st_size)

    monkeypatch.setattr(hub, "_stream_download", fake_stream)
    monkeypatch.setattr(
        hub,
        "_integrate_into_forge",
        lambda job, mp, ip, name, **kw: {"status": "imported", "imported": True, "model_id": "forge123", "default_set": True},
    )

    job = ModelHubJob(
        id="job123",
        kind="install",
        model_name="layla",
        provider="github",
        repo_id="Alqudimi/models",
        model_url="https://github.com/Alqudimi/models/releases/download/v1/remote_layla.zip",
    )
    hub._record(job)
    hub._install_worker(job, token="ghp_secret_value", ensure_assets=True)

    assert job.state == "done"
    assert job.progress == 1.0
    assert (project_env / "models" / "layla.pth").is_file()
    assert (project_env / "models" / "layla.index").is_file()
    model_svc.load.assert_called_once_with("layla")
    assert job.result["forge"]["model_id"] == "forge123"
    assert "ghp_secret_value" not in str(job.to_dict())


def test_list_and_inspect_repos_hf_and_github(project_env, monkeypatch):
    from rvc_platform.infrastructure.persistence.model_repository import ModelRepository

    repo = ModelRepository(project_env / "models")
    hub = ModelHubService(MagicMock(), repo, vcforge_service=None)

    class FakeModelInfo:
        def __init__(self, id_, private=False, downloads=100):
            self.id = id_
            self.private = private
            self.downloads = downloads
            self.likes = 5
            self.last_modified = "2026-12-01"
            self.tags = ["rvc"]

    class FakeRepoFile:
        def __init__(self, path, size):
            self.path = path
            self.size = size

    class FakeHfApi:
        def __init__(self, token=None):
            self.token = token

        def whoami(self):
            return {"name": "alqudimi_hf"}

        def list_models(self, **kw):
            if kw.get("author") == "alqudimi_hf":
                return [FakeModelInfo("alqudimi_hf/private_voice", private=True, downloads=12)]
            return [FakeModelInfo("public_user/rvc_voice", private=False, downloads=999)]

        def list_repo_tree(self, **kw):
            return [
                FakeRepoFile("models/guest/model.pth", 5000),
                FakeRepoFile("models/guest/index.index", 1200),
            ]

    monkeypatch.setattr(
        hub,
        "_import_hf",
        lambda: (FakeHfApi, lambda repo_id, filename, repo_type="model": f"https://huggingface.co/{repo_id}/resolve/main/{filename}"),
    )
    monkeypatch.setenv("RVC_HF_TOKEN", "hf_test_tok")

    acc_res = hub.list_repos("hf_account")
    assert acc_res["ok"] is True
    assert acc_res["repos"][0]["id"] == "alqudimi_hf/private_voice"
    assert acc_res["repos"][0]["private"] is True

    pub_res = hub.list_repos("hf_public", query="rvc")
    assert pub_res["ok"] is True
    assert pub_res["repos"][0]["id"] == "public_user/rvc_voice"

    insp = hub.inspect_repo("huggingface", "alqudimi_hf/private_voice")
    assert insp["ok"] is True
    assert len(insp["bundles"]) == 1
    assert insp["bundles"][0]["suggested_name"] == "guest"
    assert insp["bundles"][0]["index_name"] == "index.index"
    assert "resolve/main/models/guest/model.pth" in insp["bundles"][0]["model_url"]


def test_integrate_into_forge_uploads_and_sets_default(project_env, tmp_path, monkeypatch):
    from rvc_platform.application import vcforge_service as _vs
    from rvc_platform.infrastructure.persistence.model_repository import ModelRepository

    repo = ModelRepository(project_env / "models")
    vcforge = MagicMock()
    vcforge._server_running.return_value = True
    hub = ModelHubService(MagicMock(), repo, vcforge_service=vcforge)

    monkeypatch.setattr(_vs, "forge_base_url", lambda: "http://127.0.0.1:18888")

    pth = tmp_path / "iraqi_guest.pth"
    idx = tmp_path / "iraqi_guest.index"
    pth.write_bytes(b"pthdata")
    idx.write_bytes(b"idxdata")

    calls = []

    class FakeResp:
        def __init__(self, code, data, headers=None):
            self.status_code = code
            self._data = data
            self.headers = headers or {}
            self.text = str(data)

        def json(self):
            return self._data

    class FakeClient:
        def __init__(self, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get(self, url, **kw):
            calls.append(("GET", url))
            if url.endswith("/api/models"):
                return FakeResp(200, [])
            if url.endswith("/api/settings"):
                return FakeResp(200, {"model_id": "old", "compute_device_id": 0}, headers={"etag": '"e1"'})
            if url.endswith("/api/devices/compute"):
                return FakeResp(200, [{"id": 0, "device_type": "CPU"}, {"id": 1, "device_type": "GPU", "provider": "cuda"}])
            raise AssertionError(url)

        def post(self, url, **kw):
            calls.append(("POST", url, kw.get("data")))
            return FakeResp(201, {"id": "new_forge_id", "name": "iraqi_guest"})

        def put(self, url, **kw):
            calls.append(("PUT", url, kw.get("json"), kw.get("headers")))
            return FakeResp(200, kw.get("json"))

    from rvc_platform.application import model_hub_service as mhs
    monkeypatch.setattr(mhs.httpx, "Client", FakeClient)

    job = ModelHubJob(id="j2", kind="integrate", model_name="iraqi_guest", provider="local")
    res = hub._integrate_into_forge(job, pth, idx, "iraqi_guest", set_default=True, force_reimport=False, p_from=0.5, p_to=0.98)

    assert res["imported"] is True
    assert res["model_id"] == "new_forge_id"
    assert res["default_set"] is True
    put_call = next(c for c in calls if c[0] == "PUT")
    assert put_call[2]["model_id"] == "new_forge_id"
    assert put_call[2]["compute_device_id"] == 1
    assert put_call[3]["If-Match"] == '"e1"'

