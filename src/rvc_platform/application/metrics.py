"""Time-series system metrics collector for the live monitor & analytics views.

A single daemon thread samples the host (CPU / RAM / VRAM / disk / engine /
workloads) every ``sample_s`` seconds into a bounded deque. Samples are also
published on the global event bus (topic ``system.metrics``) so the SSE
stream (``/api/events``) can push them to connected dashboards with zero
polling.

Design notes
------------
* psutil is a dev-group dependency; when absent the collector degrades to
  RAM/None samples and keeps working (same guarded-import philosophy as the
  rest of the platform — every optional dependency degrades gracefully).
* The ring buffer is intentionally small dicts (a few MB for 24h @ 5s).
* Sampling never raises into the caller: a failing probe yields ``None``
  and the next tick retries.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from typing import Any, Callable

logger = logging.getLogger(__name__)

try:  # psutil is optional at runtime (dev group) — degrade, never crash
    import psutil
except Exception:  # pragma: no cover - exercised only without psutil
    psutil = None  # type: ignore[assignment]


class MetricsCollector:
    """Background sampler + bounded time-series store."""

    def __init__(
        self,
        system_service: Any,
        engine: Any = None,
        realtime: Any = None,
        training: Any = None,
        sample_s: float = 5.0,
        retention_s: float = 24 * 3600,
        on_sample: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.system = system_service
        self.engine = engine
        self.realtime = realtime
        self.training = training
        self.sample_s = max(1.0, float(sample_s))
        self.retention_s = float(retention_s)
        self._on_sample = on_sample
        self._samples: deque[dict[str, Any]] = deque()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._last: dict[str, Any] | None = None

    # ------------------------------------------------------------- lifecycle
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="metrics-collector", daemon=True
        )
        self._thread.start()
        logger.info("metrics collector started (sample=%ss)", self.sample_s)

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        # first sample immediately so /api/system/metrics answers at boot
        while not self._stop.wait(self.sample_s):
            try:
                self.tick()
            except Exception:  # a bad tick must never kill the collector
                logger.exception("metrics tick failed")

    # -------------------------------------------------------------- sampling
    @staticmethod
    def _cpu_percent() -> float | None:
        if psutil is None:
            return None
        try:
            return round(psutil.cpu_percent(interval=None), 1)
        except Exception:
            return None

    def _sample(self) -> dict[str, Any]:
        ram_total = ram_used = 0
        cpu = self._cpu_percent()
        gpu: dict[str, Any] = {}
        vram_total = vram_used = None
        try:
            ram_total, ram_used = self.system._ram()
        except Exception:
            pass
        try:
            vram_total, vram_used = self.system._vram()
        except Exception:
            pass
        if vram_total:
            gpu = {"vram_total_mb": vram_total, "vram_used_mb": vram_used or 0}
        try:
            disk_free = self.system._system_profile().disk_free_gb
        except Exception:
            disk_free = None
        engine_status = getattr(self.engine, "status", "unavailable") if self.engine else "unavailable"
        loaded = getattr(self.engine, "loaded_model", None) if self.engine else None
        sessions = 0
        if self.realtime is not None:
            try:
                sessions = self.realtime.active()
            except Exception:
                sessions = 0
        train_state = "idle"
        if self.training is not None:
            try:
                st = self.training.status()
                train_state = getattr(st, "state", "idle")
            except Exception:
                train_state = "idle"
        return {
            "ts": time.time(),
            "cpu": cpu,
            "ram_used_mb": ram_used or 0,
            "ram_total_mb": ram_total or 0,
            "vram_used_mb": vram_used,
            "vram_total_mb": vram_total,
            "disk_free_gb": disk_free,
            "engine": engine_status,
            "model": loaded.name if loaded else None,
            "realtime_sessions": sessions,
            "training": train_state,
        }

    def tick(self) -> dict[str, Any]:
        sample = self._sample()
        with self._lock:
            self._samples.append(sample)
            self._prune_locked()
            self._last = sample
        if self._on_sample:
            try:
                self._on_sample(sample)
            except Exception:
                pass
        return sample

    def _prune_locked(self) -> None:
        cutoff = time.time() - self.retention_s
        while self._samples and self._samples[0]["ts"] < cutoff:
            self._samples.popleft()

    # ---------------------------------------------------------------- reads
    def latest(self) -> dict[str, Any] | None:
        with self._lock:
            return dict(self._last) if self._last else None

    def series(self, window_s: float = 3600) -> list[dict[str, Any]]:
        """Samples inside the requested window, oldest first."""
        cutoff = time.time() - max(60.0, float(window_s))
        with self._lock:
            return [dict(s) for s in self._samples if s["ts"] >= cutoff]

    def stats(self) -> dict[str, Any]:
        with self._lock:
            n = len(self._samples)
            retention = self.retention_s
        return {
            "samples": n,
            "sample_s": self.sample_s,
            "retention_s": retention,
            "psutil": psutil is not None,
        }
