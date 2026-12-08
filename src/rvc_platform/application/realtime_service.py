"""Real-time conversion service: WebSocket session management.

Transport contract (documented in docs/REALTIME.md):

  client -> server TEXT   {"type":"start","model":"<name>","settings":{...}}
                            {"type":"settings","pitch_shift":..,"index_rate":..}
                            {"type":"ping"}
  client -> server BINARY  Int16 mono PCM @ 16 kHz, exactly block_ms chunks
  server -> client TEXT    {"type":"started","sample_rate":<tgt>,
                            "block_ms":<n>, "channels":1, "format":"int16"}
                            {"type":"stats","latency":{...},"blocks":n}
                            {"type":"error","message":".."}
  server -> client BINARY  Int16 mono PCM @ model sample rate (block-aligned)

Each connection owns a dedicated RealTimeRVC engine; a server-side
asyncio->thread bridge runs the torch inference off the event loop.
"""
from __future__ import annotations

import gc
import logging
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rvc_platform.core.entities import LatencyStats
from rvc_platform.core.errors import RealtimeError
from rvc_platform.engine.rvc.realtime import RealTimeRVC
from rvc_platform.infrastructure.config.loader import get_config
from rvc_platform.infrastructure.persistence.model_repository import ModelRepository
from rvc_platform.utils.device import DeviceProfile

logger = logging.getLogger(__name__)


class RealtimeSession:
    def __init__(self, session_id: str, profile: DeviceProfile,
                 realtime_cfg, repo: ModelRepository,
                 service: "RealtimeService | None" = None) -> None:
        self.id = session_id
        self.cfg = realtime_cfg
        self.repo = repo
        self._service = service
        self.engine = RealTimeRVC(
            profile,
            block_ms=realtime_cfg.block_ms,
            crossfade_ms=realtime_cfg.crossfade_ms,
            extra_ms=realtime_cfg.lookback_ms,
            silence_threshold_db=realtime_cfg.silence_threshold_db,
            f0_method=realtime_cfg.f0_method,   # config-driven server default
        )
        self.created_at = time.time()
        self.last_seen = time.time()
        self.blocks = 0
        self.client_reported_rtt_ms: list[float] = []
        self._transport_overhead_ms = 0.0

    def idle_seconds(self) -> float:
        return max(0.0, time.time() - self.last_seen)

    def load(self, model_name: str, settings: dict[str, Any]) -> dict:
        info = self.repo.get(model_name)
        if not info.f0:
            raise RealtimeError(
                "real-time conversion requires a pitch-guided (f0) model"
            )
        self._last_model_name = model_name
        # apply f0 method before load so the warm-up pass uses it
        f0_method = (settings or {}).get("f0_method")
        if f0_method:
            self.engine.f0_method = str(f0_method)
        already_warm = False
        if self._service is not None:
            already_warm = self._service.attach_cached_assets(
                self.engine, info.path, info.index_path
            )
        try:
            self.engine.load_model(info.path, info.index_path, skip_warmup=already_warm)
        except Exception as exc:
            if self._service is not None and self._service.is_memory_error(exc):
                logger.warning("memory issue while loading %s — clearing cache and retrying", model_name)
                self._service.evict_cache()
                self.engine.net_g = None
                self.engine.hubert = None
                self.engine.index = None
                self.engine.load_model(info.path, info.index_path, skip_warmup=False)
                already_warm = False
            else:
                raise
        if self._service is not None:
            self._service.remember_assets(self.engine, info.path, info.index_path)
        self.engine.strict_isolation = True
        if settings:
            self.engine.update_settings(**self._filter_settings(settings))
        if not already_warm:
            self.engine.warmup()
            if self._service is not None:
                self._service.mark_warmed(info.path)
        else:
            self.engine.reset()
        return {
            "sample_rate": self.engine.tgt_sr,
            "block_ms": self.cfg.block_ms,
            "channels": 1,
            "format": "int16",
            "model": info.name,
            "latency_budget_ms": self.cfg.block_ms,
            "speaker_locked": self.engine.speaker_guard.profile is not None,
            "voiceprint_enabled": self.engine.voiceprint_enabled,
        }

    @staticmethod
    def _filter_settings(settings: dict[str, Any]) -> dict[str, Any]:
        allowed = {"pitch_shift", "index_rate", "f0_method", "rms_mix_rate",
                   "silence_threshold_db", "strict_isolation", "voiceprint_enabled"}
        filtered = {k: v for k, v in settings.items() if k in allowed and v is not None}
        if "speaker_profile" in settings:
            filtered["speaker_profile"] = settings["speaker_profile"]
        return filtered

    def update(self, settings: dict[str, Any]) -> None:
        self.engine.update_settings(**self._filter_settings(settings))

    def process(self, pcm_int16: bytes) -> bytes:
        block = np.frombuffer(pcm_int16, dtype=np.int16).astype(np.float32) / 32768.0
        t0 = time.perf_counter()
        try:
            if (self.engine.net_g is None or self.engine.hubert is None) and getattr(self, "_last_model_name", None):
                self.load(self._last_model_name, {})
            audio = self.engine.process_block(block)
        except Exception as exc:
            if self._service is not None and self._service.is_memory_error(exc) and getattr(self, "_last_model_name", None):
                logger.warning("memory error during realtime inference — reloading model cleanly: %s", exc)
                self._service.evict_cache()
                self.engine.net_g = None
                self.engine.hubert = None
                self.engine.index = None
                self.load(self._last_model_name, {})
                audio = self.engine.process_block(block)
            else:
                raise
        transport = (time.perf_counter() - t0) * 1000.0
        self._transport_overhead_ms = transport
        self.blocks += 1
        self.last_seen = time.time()
        out = np.clip(audio, -1.0, 1.0)
        return (out * 32767.0).astype(np.int16).tobytes()

    def empty_block_bytes(self) -> bytes:
        tgt_unit = max(1, self.engine.tgt_sr // 100)
        out_samples = self.engine.block_units * tgt_unit
        return bytes(out_samples * 2)

    def stats(self) -> dict:
        engine_stats = self.engine.latency()
        # true wire latency = engine inference + block transport bridge
        return {
            "session_id": self.id,
            "blocks": self.blocks,
            "server": {
                "count": engine_stats.count,
                "min_ms": engine_stats.min_ms,
                "avg_ms": engine_stats.avg_ms,
                "p95_ms": engine_stats.p95_ms,
                "max_ms": engine_stats.max_ms,
            },
            "bridge_overhead_ms": round(self._transport_overhead_ms, 2),
            "block_ms": self.cfg.block_ms,
            "client_rtt_p95_ms": (
                sorted(self.client_reported_rtt_ms)[
                    min(len(self.client_reported_rtt_ms) - 1,
                        int(0.95 * (len(self.client_reported_rtt_ms) - 1)))
                ] if self.client_reported_rtt_ms else None
            ),
            "engine_status": self.engine.status,
            "guard_status": self.engine.speaker_guard.last_reason,
            "speaker_locked": self.engine.speaker_guard.profile is not None,
            "voiceprint_enabled": self.engine.voiceprint_enabled,
        }


class RealtimeService:
    def __init__(self, profile: DeviceProfile, repo: ModelRepository) -> None:
        self.profile = profile
        self.repo = repo
        self.cfg = get_config().realtime
        self.sessions: dict[str, RealtimeSession] = {}
        self._lock = threading.Lock()
        self._asset_lock = threading.Lock()
        self._shared_hubert = None
        self._shared_indexes: dict[tuple[str, float], Any] = {}
        self._shared_models: dict[tuple[str, float], tuple[Any, dict, Any]] = {}
        self._warmed_models: set[tuple[str, float]] = set()
        self._reaper_started = False

    @staticmethod
    def is_memory_error(exc: Exception) -> bool:
        if isinstance(exc, MemoryError):
            return True
        if hasattr(torch.cuda, "OutOfMemoryError") and isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
        msg = str(exc).lower()
        return "out of memory" in msg or "cuda error" in msg or "alloc" in msg

    @staticmethod
    def _file_key(path: Path | None) -> tuple[str, float] | None:
        if path is None:
            return None
        try:
            p = Path(path)
            return (str(p), p.stat().st_mtime)
        except OSError:
            return None

    def evict_cache(self) -> None:
        with self._asset_lock:
            self._shared_models.clear()
            self._shared_indexes.clear()
            self._shared_hubert = None
            self._warmed_models.clear()
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    def attach_cached_assets(
        self,
        engine: RealTimeRVC,
        model_path: Path | None = None,
        index_path: Path | None = None,
    ) -> bool:
        mkey = self._file_key(model_path)
        ikey = self._file_key(index_path)
        with self._asset_lock:
            if engine.hubert is None and self._shared_hubert is not None:
                engine.hubert = self._shared_hubert
            if mkey is not None and mkey in self._shared_models:
                net_g, cpt, model_info = self._shared_models[mkey]
                engine.net_g = net_g
                engine.cpt = cpt
                engine.model_info = model_info
            if ikey is not None and ikey in self._shared_indexes:
                engine.index = self._shared_indexes[ikey]
            return bool(
                mkey is not None
                and mkey in self._warmed_models
                and engine.net_g is not None
                and engine.hubert is not None
            )

    def remember_assets(
        self,
        engine: RealTimeRVC,
        model_path: Path | None = None,
        index_path: Path | None = None,
    ) -> None:
        mkey = self._file_key(model_path)
        ikey = self._file_key(index_path)
        with self._asset_lock:
            if self._shared_hubert is None and engine.hubert is not None:
                self._shared_hubert = engine.hubert
            if mkey is not None and engine.net_g is not None and getattr(engine, "cpt", None) is not None:
                self._shared_models[mkey] = (engine.net_g, engine.cpt, engine.model_info)
            if ikey is not None and engine.index is not None:
                self._shared_indexes[ikey] = engine.index

    def mark_warmed(self, model_path: Path | None) -> None:
        mkey = self._file_key(model_path)
        if mkey is not None:
            with self._asset_lock:
                self._warmed_models.add(mkey)

    def prewarm_model(self, model_name: str, shared_hubert=None) -> bool:
        """Load a model + HuBERT + FAISS into persistent memory once at startup."""
        from rvc_platform.infrastructure.paths import get_paths

        if not (get_paths().hubert / "config.json").is_file():
            return False
        info = self.repo.get(model_name)
        if not info.f0:
            return False
        with self._asset_lock:
            if self._shared_hubert is None and shared_hubert is not None:
                self._shared_hubert = shared_hubert
            mkey = self._file_key(info.path)
            if mkey in self._shared_models and mkey in self._warmed_models and self._shared_hubert is not None:
                return True
        engine = RealTimeRVC(
            self.profile,
            block_ms=self.cfg.block_ms,
            crossfade_ms=self.cfg.crossfade_ms,
            extra_ms=self.cfg.lookback_ms,
            silence_threshold_db=self.cfg.silence_threshold_db,
            f0_method=self.cfg.f0_method,
        )
        already_warm = self.attach_cached_assets(engine, info.path, info.index_path)
        engine.load_model(info.path, info.index_path, skip_warmup=already_warm)
        self.remember_assets(engine, info.path, info.index_path)
        if not already_warm:
            engine.warmup()
            self.mark_warmed(info.path)
        logger.info("realtime model preloaded & kept in memory: %s", info.name)
        return True

    def prewarm_default(self, preferred_name: str | None = None, shared_hubert=None) -> bool:
        """Best-effort startup preload for the default/first f0 model."""
        candidates: list[str] = []
        if preferred_name:
            candidates.append(preferred_name)
        try:
            for info in self.repo.list_models():
                if info.f0 and info.name not in candidates:
                    candidates.append(info.name)
        except Exception:
            return False
        for name in candidates:
            try:
                if self.prewarm_model(name, shared_hubert=shared_hubert):
                    return True
            except Exception as exc:
                logger.warning("startup realtime preload skipped for %s: %s", name, exc)
        return False

    def new_session(self, block_ms: int | None = None) -> RealtimeSession:
        # VRAM guard: every session holds its own engine + model copy — cap them
        realtime_cfg = self.cfg
        if block_ms is not None:
            if not (60 <= int(block_ms) <= 500):
                raise RealtimeError("block_ms must be between 60 and 500")
            # per-session geometry override (client picks latency vs. headroom)
            realtime_cfg = self.cfg.model_copy(update={"block_ms": int(block_ms)})
        with self._lock:
            self._drop_idle_locked()
            live = sum(1 for s in self.sessions.values())
            if live >= self.cfg.max_sessions:
                raise RealtimeError(
                    f"too many realtime sessions ({live}/{self.cfg.max_sessions}); "
                    "close one before opening another"
                )
        session = RealtimeSession(
            f"rt_{uuid.uuid4().hex[:8]}", self.profile, realtime_cfg, self.repo, service=self
        )
        with self._lock:
            self.sessions[session.id] = session
        return session

    def _drop_idle_locked(self) -> None:
        """Close sessions silent past keep_alive_s (abandoned mics, dead tabs)."""
        for sid in list(self.sessions):
            session = self.sessions.get(sid)
            if session is not None and session.idle_seconds() > self.cfg.keep_alive_s:
                logger.info("dropping idle realtime session %s (%.0fs silent)",
                            sid, session.idle_seconds())
                self.sessions.pop(sid, None)

    def close(self, session: RealtimeSession) -> None:
        with self._lock:
            self.sessions.pop(session.id, None)

    def active(self) -> int:
        with self._lock:
            return sum(1 for s in self.sessions.values() if s.blocks >= 0)

    def aggregate_latency(self) -> dict:
        with self._lock:
            sessions = list(self.sessions.values())
        if not sessions:
            return LatencyStats().to_dict() if hasattr(LatencyStats, "to_dict") else {}
        merged = [r for s in sessions for r in list(s.engine._records)]
        # LatencyStats is a frozen summary; rebuild via from_records
        stats = LatencyStats.from_records(merged)
        return {
            "count": stats.count, "min_ms": stats.min_ms, "avg_ms": stats.avg_ms,
            "p95_ms": stats.p95_ms, "max_ms": stats.max_ms,
            "sessions": len(sessions),
        }
