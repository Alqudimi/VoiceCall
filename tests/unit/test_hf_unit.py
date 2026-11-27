"""وحدة HuggingFace — اختبارات الوحدة (بدون أي شبكة).

تغطي: بيانات البيئات الخمس، التحقق من المدخلات، الجرد، توليد البطاقات
الثلاثة، بناء خطة الرفع (dry-run) بتخطيطها الكامل وبصماتها، إدارة المهام
ونشر الأحداث على الناقل، ورفض الرفع الحقيقي بدون توكن.
"""
from __future__ import annotations

import json

import pytest

from rvc_platform.application import hf_envs
from rvc_platform.application.hf_unit import (
    HFJob,
    HFUnit,
    JOB_EVENT_TOPIC,
    normalize_targets,
    validate_repo_id,
)


# ------------------------------------------------------------------ envs data
def test_five_adapters_with_required_keys():
    assert hf_envs.ENV_IDS == ("colab", "kaggle", "ubuntu", "windows", "macos")
    required = {
        "id", "label", "label_ar", "os_family", "shell", "python_cmd",
        "project_root", "persistent_root", "persistence_hint", "install_cmd",
        "update_cmd", "token_setup", "token_snippet", "pull_snippet",
        "pull_snippet_hub", "verify_snippet", "notes", "gpu_note",
    }
    for env_id in hf_envs.ENV_IDS:
        adapter = hf_envs.adapter(env_id)
        missing = required - set(adapter)
        assert not missing, f"{env_id} missing: {missing}"
        assert len(adapter["token_setup"]) >= 3
        assert len(adapter["notes"]) >= 3


def test_adapter_rejects_unknown_env():
    with pytest.raises(ValueError):
        hf_envs.adapter("templeos")


def test_detect_environment_returns_known_id(monkeypatch):
    monkeypatch.setenv("COLAB_GPU", "1")
    assert hf_envs.detect_environment() == "colab"
    monkeypatch.delenv("COLAB_GPU")
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    assert hf_envs.detect_environment() == "kaggle"
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE")


def test_adapters_summary_marks_detection():
    summary = hf_envs.adapters_summary("kaggle")
    assert len(summary) == 5
    detected = [a for a in summary if a["detected"]]
    assert [a["id"] for a in detected] == ["kaggle"]


def test_render_guide_substitutes_repo():
    guide = hf_envs.render_guide("colab", "myuser/VoiceCall-assets")
    assert guide["repo_id"] == "myuser/VoiceCall-assets"
    assert "myuser/VoiceCall-assets" in guide["pull_snippet"]
    assert "myuser/VoiceCall-assets" in guide["pull_snippet_hub"]
    assert "{repo}" not in guide["pull_snippet"]
    # windows commands use powershell conventions
    win = hf_envs.render_guide("windows", "a/b")
    assert "\\" in win["pull_snippet"] or "python" in win["pull_snippet"]


# ------------------------------------------------------------------ validation
@pytest.mark.parametrize("good", ["user/repo", "user-name/repo.name", "simple"])
def test_validate_repo_id_accepts(good):
    assert validate_repo_id(good) == good


@pytest.mark.parametrize("bad", ["", "   ", "a//b", "user/repo!", "-leading/dash", "user//repo"])
def test_validate_repo_id_rejects(bad):
    with pytest.raises(ValueError):
        validate_repo_id(bad)


def test_normalize_targets():
    assert normalize_targets(None) == ["models", "datasets", "docs", "examples", "configs"]
    assert normalize_targets("models, docs") == ["models", "docs"]
    assert normalize_targets(["models", "models", "bogus"]) == ["models"]
    assert normalize_targets("all") == ["models", "datasets", "docs", "examples", "configs"]
    with pytest.raises(ValueError):
        normalize_targets("bogus")


# ------------------------------------------------------------------ fixtures
@pytest.fixture()
def unit(project_env):
    return HFUnit()


@pytest.fixture()
def synthetic_assets(project_env):
    """نموذج افتراضي + فهرس + سجل + بيانات + توثيق + مثال + إعداد."""
    from rvc_platform.infrastructure.paths import get_paths

    paths = get_paths().ensure()
    (paths.models / "iraqi_voice.pth").write_bytes(b"\x50" * 2048)
    (paths.models / "iraqi_voice.index").write_bytes(b"\x49" * 512)
    (paths.models / "registry.json").write_text(json.dumps({
        "models": {"iraqi_voice": {"sample_rate": 40000, "version": "v2", "f0": True}}
    }), encoding="utf-8")
    ds = paths.datasets_raw / "my_voice"
    ds.mkdir(parents=True, exist_ok=True)
    (ds / "a.wav").write_bytes(b"\x01" * 128)
    (ds / "b.wav").write_bytes(b"\x02" * 256)
    (paths.root / "README.md").write_text("# test", encoding="utf-8")
    (paths.root / "API.md").write_text("# api", encoding="utf-8")
    ex_dir = paths.root / "reports" / "iraqi_voice" / "audio_examples"
    ex_dir.mkdir(parents=True, exist_ok=True)
    (ex_dir / "sample.wav").write_bytes(b"\x03" * 64)
    cfg_dir = paths.root / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "default.yaml").write_text("engine: {}\n", encoding="utf-8")
    return paths


# ------------------------------------------------------------------ scanning
def test_scan_assets_categories(unit, synthetic_assets):
    scan = unit.scan_assets()
    models = scan["categories"]["models"]["items"]
    assert [m["name"] for m in models] == ["iraqi_voice"]
    assert models[0]["has_index"] is True
    assert models[0]["is_default"] is True
    assert models[0]["version"] == "v2"
    datasets = scan["categories"]["datasets"]["items"]
    assert datasets and datasets[0]["name"] == "my_voice"
    assert datasets[0]["files"] == 2
    assert {d["name"] for d in scan["categories"]["docs"]["items"]} >= {"README.md", "API.md"}
    assert any(i["name"] == "sample.wav" for i in scan["categories"]["examples"]["items"])
    assert any(i["name"] == "default.yaml" for i in scan["categories"]["configs"]["items"])
    assert scan["totals"]["models"]["count"] == 1


def test_scan_no_assets_at_all(unit, project_env):
    scan = unit.scan_assets()
    assert all(t["count"] == 0 for t in scan["totals"].values())
    assert scan["total_size_bytes"] == 0


# ------------------------------------------------------------------ cards
def test_model_card_frontmatter_and_sections(unit, synthetic_assets):
    card = unit.build_model_card("iraqi_voice")
    assert card.startswith("---\n")
    assert "language:" in card and "- ar" in card
    assert "license: mit" in card
    assert "pipeline_tag: audio-to-audio" in card
    assert "40 kHz" in card               # from registry metadata
    assert "models/iraqi_voice/model.pth" in card
    assert "الاستخدام الأخلاقي" in card
    assert "المعاملات الموصى بها" in card
    # YAML block terminates exactly once at the top
    assert card.count("\n---\n") == 1


def test_model_card_unknown_model_raises(unit, project_env):
    with pytest.raises(ValueError):
        unit.build_model_card("ghost")


def test_dataset_card_counts(unit, synthetic_assets):
    card = unit.build_dataset_card("my_voice")
    assert card.startswith("---")
    assert "task_categories:" in card
    assert "| 2 |" in card                 # file count row
    assert "datasets" in card


def test_repo_readme_covers_all_envs(unit, synthetic_assets):
    readme = unit.build_repo_readme()
    assert readme.startswith("---")
    for env in ("Google Colab", "Kaggle", "Ubuntu", "Windows", "macOS"):
        assert env in readme
    assert "metadata/manifest.json" in readme
    assert "hf_sync.py pull" in readme


# ------------------------------------------------------------------ plan (dry-run)
def test_dry_run_plan_layout(unit, synthetic_assets):
    res = unit.start_push("tester/full", "all", dry_run=True, checksums=True)
    assert res["started"] is True and res["dry_run"] is True
    job = res["job"]
    assert job["state"] == "done"
    assert job["total_files"] >= 6

    paths_in_repo = {f["path_in_repo"] for f in job["result"]["plan_preview"]}
    # per-model layout + card
    assert {"models/iraqi_voice/model.pth", "models/iraqi_voice/index.index",
            "models/iraqi_voice/README.md"} <= paths_in_repo
    # compat mirror for the default model (default-model puller layout)
    assert {"best/model.pth", "best/index.index"} <= paths_in_repo
    # repo card + manifest always present
    assert {"README.md", "metadata/manifest.json"} <= paths_in_repo
    # docs + examples + configs keep their categories
    assert "docs/README.md" in paths_in_repo
    assert "examples/reports/iraqi_voice/audio_examples/sample.wav" in paths_in_repo
    assert "configs/default.yaml" in paths_in_repo


def test_dry_run_separates_dataset_repo(unit, synthetic_assets):
    res = unit.start_push("tester/full", "all", dry_run=True)
    repos = {r["repo_id"]: r for r in res["job"]["result"]["repos"]}
    assert "tester/full" in repos and "tester/full-data" in repos
    assert repos["tester/full-data"]["repo_type"] == "dataset"
    # the zip lands only in the dataset repo when separated
    model_repo_files = res["job"]["result"]["plan_preview"]
    zip_entries = [f for f in model_repo_files if f["path_in_repo"].endswith(".zip")]
    assert all(f["path_in_repo"] == "datasets/my_voice.zip" for f in zip_entries)

    merged = unit.start_push("tester/full", "all", dry_run=True,
                             separate_dataset_repo=False)
    merged_repos = merged["job"]["result"]["repos"]
    assert len(merged_repos) == 1
    assert "datasets/my_voice.zip" in {
        f["path_in_repo"] for f in merged["job"]["result"]["plan_preview"]}


def test_dry_run_manifest_with_checksums(unit, synthetic_assets):
    res = unit.start_push("tester/x", "models,datasets", dry_run=True, checksums=True)
    manifest = res["job"]["result"]["manifest"]
    with_sha = [f for f in manifest["files"] if f.get("sha256")]
    assert len(with_sha) >= 3              # pth + index + dataset zip
    for f in with_sha:
        assert len(f["sha256"]) == 64
    assert manifest["targets"] == ["models", "datasets"]
    assert "layout" in manifest


def test_push_without_assets_raises(unit, project_env):
    with pytest.raises(ValueError):
        unit.start_push("a/b", "models", dry_run=True)


# ------------------------------------------------------------------ push guards
def test_real_push_requires_token(unit, synthetic_assets, monkeypatch):
    for var in ("RVC_HF_TOKEN", "HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(RuntimeError, match="توكن"):
        unit.start_push("a/b", "docs")


def test_token_resolution_order(unit, project_env, monkeypatch):
    monkeypatch.setenv("RVC_HF_TOKEN", "token-a")
    assert unit.resolve_token() == "token-a"
    monkeypatch.delenv("RVC_HF_TOKEN")
    monkeypatch.setenv("HF_TOKEN", "token-b")
    assert unit.resolve_token() == "token-b"


def test_status_shape(unit, project_env):
    status = unit.status()
    assert status["token_configured"] is False
    assert status["hub_library_available"] is True
    assert status["detected_env"] in hf_envs.ENV_IDS
    assert status["supported_envs"] == list(hf_envs.ENV_IDS)
    assert "token" not in status            # التوكن نفسه لا يظهر أبداً
    assert set(status["targets"]) == {"models", "datasets", "docs", "examples", "configs"}


# ------------------------------------------------------------------ jobs & events
def test_job_recorded_and_event_published(unit, synthetic_assets):
    from rvc_platform.core.events import global_bus

    received: list[dict] = []
    unsub = global_bus().subscribe(JOB_EVENT_TOPIC, lambda evt: received.append(evt.payload))
    try:
        res = unit.start_push("t/dry", "docs", dry_run=True)
        assert res["started"]
    finally:
        unsub()
    assert received, "no hf.unit.job event published"
    assert received[-1]["state"] == "done"
    assert received[-1]["repo_id"] == "t/dry"
    jobs = unit.jobs()
    assert jobs and jobs[0]["kind"] == "push"
    assert unit.active_job() is None        # dry-run never stays active


def test_pull_rejects_unknown_env(unit, project_env):
    with pytest.raises(ValueError):
        unit.start_pull("a/b", "models", env="templeos")


def test_pull_requires_token(unit, project_env, monkeypatch):
    for var in ("RVC_HF_TOKEN", "HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(RuntimeError, match="توكن"):
        unit.start_pull("a/b", "models")


def test_job_to_dict_shape():
    job = HFJob(id="abc123", kind="push", repo_id="u/r", targets=["models"])
    data = job.to_dict()
    assert data["id"] == "abc123"
    assert data["state"] == "queued"
    assert data["progress"] == 0.0
    assert "plan" not in data               # الخطة الكاملة لا تُرسل في كل حدث
    assert data["total_files"] == 0


def test_jobs_history_bounded(unit, synthetic_assets):
    for i in range(25):
        unit.start_push(f"u/r{i}", "docs", dry_run=True)
    assert len(unit.jobs()) == 20
