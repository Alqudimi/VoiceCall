"""Audio-to-Audio conversion service (file mode)."""
from __future__ import annotations

import json
import logging
import re
import time
import uuid
from pathlib import Path
from typing import Any

from rvc_platform.core.entities import ConversionResult, ConversionSettings
from rvc_platform.core.errors import ConversionError, ModelNotFoundError
from rvc_platform.infrastructure.audio.io import ALLOWED_AUDIO_SUFFIXES, validate_audio_file
from rvc_platform.infrastructure.paths import get_paths

logger = logging.getLogger(__name__)

_SAFE_ID = re.compile(r"[^A-Za-z0-9_.-]")


class ConversionService:
    def __init__(self, engine, audio_engine, defaults, engine_cfg=None,
                 max_upload_mb: int = 40) -> None:
        self.engine = engine
        self.audio = audio_engine
        self.defaults = defaults
        self.engine_cfg = engine_cfg        # EngineConfig (f0_method default knob)
        self.max_upload_mb = int(max_upload_mb)
        self.paths = get_paths()
        self._results: dict[str, str] = {}  # result_id -> exact output filename

    # ------------------------------------------------------------------ settings
    @property
    def default_f0_method(self) -> str:
        """Config-driven default F0 method (engine.f0_method / RVC_F0_METHOD)."""
        return getattr(self.engine_cfg, "f0_method", "rmvpe") if self.engine_cfg else "rmvpe"

    def build_settings(self, overrides: dict[str, Any] | None = None) -> ConversionSettings:
        merged: dict[str, Any] = {
            "pitch_shift": self.defaults.pitch_shift,
            "index_rate": self.defaults.index_rate,
            "filter_radius": self.defaults.filter_radius,
            "rms_mix_rate": self.defaults.rms_mix_rate,
            "protect": self.defaults.protect,
            "denoise": self.defaults.denoise,
            "normalize": self.defaults.normalize,
            "output_sample_rate": self.defaults.output_sample_rate,
            "auto_pitch": getattr(self.defaults, "auto_pitch", False),
            "formant_shift": getattr(self.defaults, "formant_shift", 0.0),
        }
        merged["f0_method"] = (overrides or {}).get("f0_method") or self.default_f0_method
        for key, value in (overrides or {}).items():
            if key in merged and value is not None:
                merged[key] = value
        settings = ConversionSettings(**{
            k: v for k, v in merged.items() if k in ConversionSettings.__dataclass_fields__
        })
        settings.validate()
        return settings

    # ------------------------------------------------------------------ upload
    def store_upload(self, filename: str, payload: bytes) -> Path:
        if not payload:
            raise ConversionError("empty upload")
        if len(payload) > self.max_upload_mb * 1024 * 1024:
            raise ConversionError(f"upload too large (>{self.max_upload_mb} MB)")
        safe = _SAFE_ID.sub("_", filename) or "upload.wav"
        suffix = Path(safe).suffix.lower()
        if suffix not in ALLOWED_AUDIO_SUFFIXES:
            raise ConversionError(f"unsupported audio format: {suffix}")
        dest = self.paths.uploads / f"{uuid.uuid4().hex[:8]}_{safe}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(payload)
        validate_audio_file(dest, max_mb=self.max_upload_mb * 5)  # magic + size; raises on junk
        return dest

    # ------------------------------------------------------------------ convert
    def convert(
        self,
        input_path: Path,
        settings: ConversionSettings,
        name_hint: str | None = None,
        progress=None,
    ) -> ConversionResult:
        if self.engine.net_g is None:
            raise ModelNotFoundError("no model loaded into the engine")
        # name_hint arrives as the raw upload filename (may carry its own
        # extension) — strip it so the output is <...>_<stem>.wav, never .wav.wav
        raw_name = name_hint or Path(input_path).name
        stem = _SAFE_ID.sub("_", Path(raw_name).stem or "audio")[:60]
        out = self.paths.conversions / f"{int(time.time())}_{uuid.uuid4().hex[:6]}_{stem}.wav"
        result = self.engine.convert_file(Path(input_path), out, settings, progress=progress)
        logger.info("converted %s -> %s (%s)", input_path, out, result.speed_report)
        # exact registry: result_id -> filename (no glob guessing on download)
        self._results[out.stem] = out.name
        self._write_history_meta(result)
        if len(self._results) > 500:
            self._results = dict(list(self._results.items())[-250:])
        return result

    def result_path(self, result_id: str) -> Path:
        """Exact lookup by stored result id (filename stem), traversal-safe."""
        safe = _SAFE_ID.sub("_", result_id.strip())
        if safe in self._results:
            candidate = self.paths.conversions / self._results[safe]
            if candidate.is_file():
                return candidate
        # exact-name match: the API returns result.output_path.name as the id
        direct = self.paths.conversions / safe
        if direct.is_file():
            return direct
        without_ext = direct.with_suffix("")
        if without_ext.is_file() and without_ext.with_suffix(".wav").is_file():
            return without_ext.with_suffix(".wav")
        # stem-only ids (history rows carry wav.stem as id): resolve to the
        # sibling .wav so playback/downloads survive server restarts (the
        # in-memory _results map only lives for the current process)
        if direct.suffix != ".wav":
            as_wav = direct.with_suffix(".wav")
            if as_wav.is_file():
                return as_wav
        raise ConversionError(f"result not found: {result_id}")

    # ------------------------------------------------------------------ history
    def history(self, limit: int = 50) -> list[dict[str, Any]]:
        """Recent conversion outputs (newest first), persisted across restarts.

        Each conversion writes ``<stem>.json`` next to the .wav, so history
        survives server restarts and process restarts; the in-memory map only
        accelerates lookups for the current process.
        """
        return [row for _, row in self._history_rows(limit=limit)]

    _SORTS = {
        "recent": lambda row: row["created_at"],
        "oldest": lambda row: -row["created_at"],
        "slowest": lambda row: -(row.get("realtime_factor") or 0),
        "fastest": lambda row: (row.get("realtime_factor") or 99),
        "longest": lambda row: -(row.get("duration_s") or 0),
        "shortest": lambda row: (row.get("duration_s") or 0),
    }

    def _history_rows(self, limit: int | None = None, search: str = "",
                      sort: str = "recent") -> list[tuple[float, dict[str, Any]]]:
        """(mtime, row) pairs newest-first, optionally filtered by search."""
        conv_dir = self.paths.conversions
        pairs: list[tuple[float, dict[str, Any]]] = []
        if not conv_dir.is_dir():
            return pairs
        needle = (search or "").lower().strip()
        for wav in sorted(conv_dir.glob("*.wav"),
                          key=lambda p: p.stat().st_mtime, reverse=True):
            meta_file = wav.with_suffix(".json")
            meta: dict[str, Any] = {}
            try:
                if meta_file.is_file():
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                meta = {}
            st = wav.stat()
            row = {
                "id": wav.stem,
                "file": wav.name,
                "size_mb": round(st.st_size / (1024 * 1024), 2),
                "created_at": st.st_mtime,
                "settings": meta.get("settings", {}),
                "duration_s": meta.get("duration_s"),
                "processing_s": meta.get("processing_s"),
                "realtime_factor": meta.get("realtime_factor"),
            }
            if needle and not self._row_matches(row, needle):
                continue
            pairs.append((st.st_mtime, row))
            if limit is not None and len(pairs) >= limit:
                break
        key = self._SORTS.get(sort, self._SORTS["recent"])
        if sort != "recent":
            pairs.sort(key=lambda item: key(item[1]))
        return pairs

    @staticmethod
    def _row_matches(row: dict[str, Any], needle: str) -> bool:
        """Search across filename + stringified settings (case-insensitive)."""
        if needle in row["file"].lower():
            return True
        settings = row.get("settings") or {}
        for key, value in settings.items():
            if needle in f"{key}={value}".lower():
                return True
        return False

    def history_paged(self, limit: int = 25, offset: int = 0, search: str = "",
                      sort: str = "recent") -> dict[str, Any]:
        """Server-side pagination for the history / analytics views."""
        # NOTE: search is applied across ALL rows before pagination, so the
        # total reflects the filtered set (the glob cap is only a hard safety
        # ceiling well above any realistic history size).
        pairs = self._history_rows(limit=None, search=search, sort=sort)
        total = len(pairs)
        items = [row for _, row in pairs[offset:offset + limit]]
        # aggregate stats over the filtered set (cheap: metadata only)
        durations = [r.get("duration_s") or 0 for _, r in pairs]
        rtfs = [r.get("realtime_factor") or 0 for _, r in pairs]
        sizes = [r.get("size_mb") or 0 for _, r in pairs]
        return {
            "items": items,
            "total": total,
            "limit": limit,
            "offset": offset,
            "search": search,
            "sort": sort,
            "stats": {
                "count": total,
                "total_duration_s": round(sum(durations), 1),
                "avg_rtf": round(sum(rtfs) / len(rtfs), 3) if rtfs else None,
                "total_size_mb": round(sum(sizes), 1),
            },
        }

    def delete_result(self, result_id: str) -> bool:
        """Delete a conversion result + its metadata; False when missing."""
        try:
            path = self.result_path(result_id)
        except ConversionError:
            return False
        try:
            path.unlink(missing_ok=True)
            path.with_suffix(".json").unlink(missing_ok=True)
        except OSError:
            return False
        self._results.pop(_SAFE_ID.sub("_", result_id.strip()), None)
        return True

    def _write_history_meta(self, result: ConversionResult) -> None:
        """Persist per-result metadata used by the history endpoint."""
        try:
            meta_path = result.output_path.with_suffix(".json")
            meta_path.write_text(json.dumps({
                "settings": {
                    "pitch_shift": result.settings.pitch_shift,
                    "f0_method": result.settings.f0_method,
                    "index_rate": result.settings.index_rate,
                    "rms_mix_rate": result.settings.rms_mix_rate,
                    "protect": result.settings.protect,
                    "denoise": result.settings.denoise,
                    "normalize": result.settings.normalize,
                    "formant_shift": getattr(result.settings, "formant_shift", 0.0),
                    "auto_pitch": getattr(result.settings, "auto_pitch", False),
                },
                "duration_s": round(result.duration_seconds, 3),
                "processing_s": round(result.processing_seconds, 3),
                "realtime_factor": round(result.realtime_factor, 3),
                "created_at": time.time(),
            }, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass  # history metadata is best-effort only
