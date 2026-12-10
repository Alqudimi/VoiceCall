"""Typed application configuration (pydantic v2 models).

Layering: built-in defaults -> ``configs/default.yaml`` -> user YAML
(``RVC_PLATFORM_CONFIG`` or ``configs/user.yaml``) -> environment overrides
(``RVC_*``). Every section maps to a real consumer — there are no dead knobs.
"""
from __future__ import annotations

import os
import secrets
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ServerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = Field(default=8320, ge=1024, le=65535)
    auth_enabled: bool = False
    # when empty at runtime and auth_enabled=True a fresh token is generated,
    # printed to the terminal and written to logs/auth.token (never to git).
    auth_token: str = ""
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])
    max_upload_mb: int = Field(default=200, ge=1, le=2048)

    def effective_token(self, token_file: "os.PathLike | str") -> str:
        if self.auth_token:
            return self.auth_token
        token = secrets.token_urlsafe(24)
        with open(token_file, "a", encoding="utf-8") as fh:
            fh.write(token + "\n")
        return token


class EngineConfig(BaseModel):
    device: str = "auto"                      # "auto" | "cpu" | "cuda:0" ...
    f0_method: Literal["rmvpe", "fcpe", "pm"] = "rmvpe"
    precision: Literal["auto", "fp16", "fp32"] = "fp32"
    cuda_graph: bool = False                  # capture/replay fast path (CUDA only)

    @field_validator("device")
    @classmethod
    def _device_shape(cls, v: str) -> str:
        v = v.strip().lower()
        if v in ("auto", "cpu") or v.startswith("cuda"):
            return v
        raise ValueError("device must be 'auto', 'cpu' or 'cuda:<index>'")


class ConversionDefaults(BaseModel):
    pitch_shift: int = Field(default=0, ge=-24, le=24)
    # official RVC default (webui.py): 0.75 — retrieval blending toward the
    # training-set timbre; 0.0 disabled it entirely (the "far from the
    # speaker" complaint). See RVC FAQ Q11 on index rate / timbre leakage.
    index_rate: float = Field(default=0.75, ge=0.0, le=1.0)
    filter_radius: int = Field(default=0, ge=0, le=7)   # official default: median filter OFF (legacy knob: >2 = kernel-3)
    rms_mix_rate: float = Field(default=0.25, ge=0.0, le=1.0)
    protect: float = Field(default=0.33, ge=0.0, le=0.5)
    denoise: bool = False
    normalize: bool = True
    output_sample_rate: int | None = None
    auto_pitch: bool = False
    formant_shift: float = Field(default=0.0, ge=-12.0, le=12.0)


class RealtimeConfig(BaseModel):
    block_ms: int = Field(default=160, ge=60, le=500)       # audio block granularity
    lookback_ms: int = Field(default=2500, ge=100, le=2500)  # F0 history window
                                                           # (upstream extra_time=2.5s)
    crossfade_ms: int = Field(default=50, ge=0, le=80)      # block-to-block blend
                                                           # (upstream crossfade_time=0.05s)
    silence_threshold_db: float = Field(default=-60.0, le=-20.0, ge=-70.0)
                                                           # upstream threhold=-60 (gate off)
    keep_alive_s: float = Field(default=60.0, ge=5.0, le=600.0)
    f0_method: Literal["rmvpe", "fcpe", "pm"] = "rmvpe"
    max_sessions: int = Field(default=2, ge=1, le=16)       # VRAM guard per server


class TrainingDefaults(BaseModel):
    # 48k default: official RVC ships v2 templates for 32k/48k only — the old
    # 40k default combined with version="v2" was an invalid training combo.
    sample_rate: Literal["32k", "40k", "48k"] = "48k"
    version: Literal["v1", "v2"] = "v2"
    f0: bool = True
    f0_method: Literal["rmvpe", "fcpe", "pm"] = "rmvpe"
    # only the methods the extractor registry actually ships are accepted —
    # crepe/harvest/dio were evaluated and rejected (see docs/ARCHITECTURE.md);
    # refusing them at config time prevents a late failure mid-pipeline.
    epochs: int = Field(default=200, ge=1, le=10000)
    batch_size: int = Field(default=6, ge=1, le=64)
    learning_rate: float = 1e-4
    lr_decay: float = 0.999875
    segment: int | None = None                  # None -> derive from sample rate
    save_every_epoch: int = Field(default=10, ge=1, le=200)
    save_latest: bool = True
    save_every_weights: bool = True
    cache_in_gpu: bool = False
    preload_base_models: bool = True             # f0G/f0D v2 pretrained
    gpu: int | None = None


class TunnelConfig(BaseModel):
    enabled: bool = False
    binary: str = "cloudflared"
    retries: int = Field(default=3, ge=1, le=10)
    start_timeout_s: float = Field(default=30.0, ge=5.0, le=120.0)
    # provider: auto | cloudflare | ngrok — 'auto' picks ngrok when
    # NGROK_TOKEN/NGROK_AUTHTOKEN is set (stable domain, no NXDOMAIN class
    # of failures) and falls back to trycloudflare otherwise.
    provider: Literal["auto", "cloudflare", "ngrok"] = "auto"
    ngrok_token: str = ""          # prefer env NGROK_TOKEN at runtime
    verify_timeout_s: float = Field(default=40.0, ge=5.0, le=120.0)
    watchdog_interval_s: float = Field(default=10.0, ge=2.0, le=60.0)
    restart_limit: int = Field(default=12, ge=1, le=100)
    verify_limit: int = Field(default=20, ge=1, le=1000)


class OptimizerConfig(BaseModel):
    """ULTIMATE AI VOICE OPTIMIZER defaults (see optimizer/ package docs).

    Every knob maps to a real consumer in the optimizer service; the web UI
    exposes the same fields so users can override per run.
    """

    # speaker-embedding backend preference: auto | wavlm | ecapa | both
    embedder: Literal["auto", "wavlm", "ecapa", "both"] = "auto"
    # search strategy default: auto (optuna when installed, built-in adaptive
    # otherwise) | optuna | builtin
    strategy: Literal["auto", "optuna", "builtin"] = "auto"
    # default mode budget when the request omits it
    mode: Literal["quick", "advanced", "deep"] = "advanced"
    # hard safety caps for a single run
    max_trials_cap: int = Field(default=400, ge=4, le=400)
    time_budget_s: float = Field(default=0.0, ge=0.0, le=86_400.0)  # 0 = trials-only
    # metric weights (speaker identity leads by design) — normalised at use
    weight_speaker_similarity: float = Field(default=0.29, ge=0.0, le=1.0)
    weight_timbre_similarity: float = Field(default=0.11, ge=0.0, le=1.0)
    weight_pitch_consistency: float = Field(default=0.09, ge=0.0, le=1.0)
    weight_naturalness: float = Field(default=0.11, ge=0.0, le=1.0)
    weight_clarity: float = Field(default=0.10, ge=0.0, le=1.0)
    weight_artifact_score: float = Field(default=0.11, ge=0.0, le=1.0)
    weight_prosody_preservation: float = Field(default=0.07, ge=0.0, le=1.0)
    weight_content_preservation: float = Field(default=0.07, ge=0.0, le=1.0)
    weight_audio_quality: float = Field(default=0.05, ge=0.0, le=1.0)

    def default_weights(self) -> dict[str, float]:
        return {
            "speaker_similarity": self.weight_speaker_similarity,
            "timbre_similarity": self.weight_timbre_similarity,
            "pitch_consistency": self.weight_pitch_consistency,
            "naturalness": self.weight_naturalness,
            "clarity": self.weight_clarity,
            "artifact_score": self.weight_artifact_score,
            "prosody_preservation": self.weight_prosody_preservation,
            "content_preservation": self.weight_content_preservation,
            "audio_quality": self.weight_audio_quality,
        }



class DownloadsConfig(BaseModel):
    huggingface_base: str = (
        "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main"
    )
    files: dict[str, str] = Field(
        default_factory=lambda: {
            "hubert_base/config.json": "hubert_base/config.json",
            "hubert_base/preprocessor_config.json": "hubert_base/preprocessor_config.json",
            "hubert_base/pytorch_model.bin": "hubert_base/pytorch_model.bin",
            "rmvpe.pt": "rmvpe/rmvpe.pt",
            "rmvpe.onnx": "rmvpe/rmvpe.onnx",
            "pretrained_v2/f0G40k.pth": "pretrained_v2/f0G40k.pth",
            "pretrained_v2/f0D40k.pth": "pretrained_v2/f0D40k.pth",
            "pretrained_v2/f0G48k.pth": "pretrained_v2/f0G48k.pth",
            "pretrained_v2/f0D48k.pth": "pretrained_v2/f0D48k.pth",
            "pretrained_v2/f0G32k.pth": "pretrained_v2/f0G32k.pth",
            "pretrained_v2/f0D32k.pth": "pretrained_v2/f0D32k.pth",
        }
    )
    chunk_mb: int = 8
    connect_timeout_s: float = 30.0


class LoggingConfig(BaseModel):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    dir_name: str = "logs"
    max_bytes: int = 10 * 1024 * 1024
    backups: int = 5


class HuggingFaceConfig(BaseModel):
    """Default voice-model integration with a (possibly private) HF repo.

    Every value can be injected through environment variables, so nothing
    secret ever needs to live inside the repository:

    * ``RVC_HF_TOKEN`` (or ``HF_TOKEN``) — the access token for private repos
    * ``RVC_HF_REPO`` — repository id, e.g. ``eng7mi/Iraqi-v3``
    * ``RVC_HF_MODEL_URL`` — full resolve-base override
    """

    repo_id: str = "eng7mi/Iraqi-v3"
    token: str = ""
    # optional explicit override, e.g. pointing at a mirror; when empty the
    # canonical https://huggingface.co/<repo_id>/resolve/main is used.
    model_url: str = ""
    # remote layout of the voice model inside the repo
    model_file: str = "best/model.pth"
    index_file: str = "best/index.index"
    # name the model is registered under locally (models/<local_name>.pth)
    local_name: str = "iraqi_voice"
    # optimal settings published by the model card — surfaced to the realtime
    # UI so the sliders start from the recommended tone instead of neutral.
    recommended_index_rate: float = Field(default=0.88, ge=0.0, le=1.0)
    recommended_f0_method: Literal["rmvpe", "fcpe", "pm"] = "rmvpe"
    recommended_rms_mix_rate: float = Field(default=0.25, ge=0.0, le=1.0)
    # startup behaviour: pull the model in the background and make it the
    # engine's default loaded model (the dashboard then boots "ready").
    auto_download: bool = True
    auto_load: bool = True

    def resolve_url(self, remote_file: str) -> str:
        """Build the download URL for a file inside the repo."""
        if self.model_url:
            return f"{self.model_url.rstrip('/')}/{remote_file.lstrip('/')}"
        return (
            f"https://huggingface.co/{self.repo_id.strip().strip('/')}"
            f"/resolve/main/{remote_file.lstrip('/')}"
        )

    def token_from_env(self) -> str:
        """Explicit token, falling back to the conventional ``HF_TOKEN``."""
        if self.token:
            return self.token
        return os.environ.get("HF_TOKEN", "")


class PlatformConfig(BaseModel):
    server: ServerConfig = Field(default_factory=ServerConfig)
    engine: EngineConfig = Field(default_factory=EngineConfig)
    conversion: ConversionDefaults = Field(default_factory=ConversionDefaults)
    realtime: RealtimeConfig = Field(default_factory=RealtimeConfig)
    training: TrainingDefaults = Field(default_factory=TrainingDefaults)
    tunnel: TunnelConfig = Field(default_factory=TunnelConfig)
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
    downloads: DownloadsConfig = Field(default_factory=DownloadsConfig)
    huggingface: HuggingFaceConfig = Field(default_factory=HuggingFaceConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)


ENV_OVERRIDES = {
    "RVC_SERVER_HOST": ("server", "host"),
    "RVC_SERVER_PORT": ("server", "port"),
    "RVC_AUTH_ENABLED": ("server", "auth_enabled"),
    "RVC_AUTH_TOKEN": ("server", "auth_token"),
    "RVC_DEVICE": ("engine", "device"),
    "RVC_F0_METHOD": ("engine", "f0_method"),
    "RVC_BLOCK_MS": ("realtime", "block_ms"),
    "RVC_TRAIN_SR": ("training", "sample_rate"),
    "RVC_TUNNEL_ENABLED": ("tunnel", "enabled"),
    "RVC_TUNNEL_PROVIDER": ("tunnel", "provider"),
    "RVC_TUNNEL_VERIFY_TIMEOUT_S": ("tunnel", "verify_timeout_s"),
    "RVC_TUNNEL_WATCHDOG_INTERVAL_S": ("tunnel", "watchdog_interval_s"),
    "RVC_TUNNEL_RESTART_LIMIT": ("tunnel", "restart_limit"),
    "RVC_TUNNEL_VERIFY_LIMIT": ("tunnel", "verify_limit"),
    "RVC_LOG_LEVEL": ("logging", "level"),
    # ---- ULTIMATE AI VOICE OPTIMIZER ----
    "RVC_OPT_EMBEDDER": ("optimizer", "embedder"),
    "RVC_OPT_STRATEGY": ("optimizer", "strategy"),
    "RVC_OPT_MODE": ("optimizer", "mode"),
    "RVC_OPT_MAX_TRIALS_CAP": ("optimizer", "max_trials_cap"),
    "RVC_OPT_TIME_BUDGET_S": ("optimizer", "time_budget_s"),
    # ---- HuggingFace default voice model (env-injected, never in git) ----
    "RVC_HF_REPO": ("huggingface", "repo_id"),
    "RVC_HF_TOKEN": ("huggingface", "token"),
    "RVC_HF_MODEL_URL": ("huggingface", "model_url"),
    "RVC_HF_MODEL_FILE": ("huggingface", "model_file"),
    "RVC_HF_INDEX_FILE": ("huggingface", "index_file"),
    "RVC_HF_LOCAL_NAME": ("huggingface", "local_name"),
    "RVC_HF_AUTO_DOWNLOAD": ("huggingface", "auto_download"),
    "RVC_HF_AUTO_LOAD": ("huggingface", "auto_load"),
}
