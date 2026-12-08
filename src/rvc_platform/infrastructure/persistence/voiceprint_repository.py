"""SQLite persistence for enrolled speaker voiceprints."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from rvc_platform.engine.rvc.speaker_guard import SpeakerProfile
from rvc_platform.infrastructure.paths import get_paths


class VoiceprintRepository:
    """Thread-safe SQLite store for reusable speaker voiceprints."""

    def __init__(self, data_dir: Path | None = None) -> None:
        base = data_dir or get_paths().data
        base.mkdir(parents=True, exist_ok=True)
        self.db_path = base / "voiceprints.db"
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS voiceprints (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    profile_json TEXT NOT NULL,
                    f0_hz REAL NOT NULL DEFAULT 0.0,
                    ref_db REAL NOT NULL DEFAULT -24.0,
                    version INTEGER NOT NULL DEFAULT 2,
                    is_active INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        profile = json.loads(row["profile_json"])
        return {
            "id": int(row["id"]),
            "name": str(row["name"]),
            "f0_hz": round(float(row["f0_hz"]), 1),
            "ref_db": round(float(row["ref_db"]), 1),
            "version": int(row["version"]),
            "is_active": bool(row["is_active"]),
            "created_at": float(row["created_at"]),
            "profile": profile,
        }

    def list_all(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM voiceprints ORDER BY is_active DESC, id DESC"
            ).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def get(self, voiceprint_id: int) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM voiceprints WHERE id = ?",
                (int(voiceprint_id),),
            ).fetchone()
            return self._row_to_dict(row) if row is not None else None

    def get_active(self) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM voiceprints WHERE is_active = 1 ORDER BY id DESC LIMIT 1"
            ).fetchone()
            return self._row_to_dict(row) if row is not None else None

    def save(
        self,
        name: str,
        profile: SpeakerProfile | dict[str, Any],
        activate: bool = True,
    ) -> dict[str, Any]:
        sp = profile if isinstance(profile, SpeakerProfile) else SpeakerProfile.from_dict(profile)
        clean_name = (name or "").strip()[:80]
        prof_dict = sp.to_dict()
        now = time.time()
        with self._lock, self._connect() as conn:
            if not clean_name:
                count = conn.execute("SELECT COUNT(*) FROM voiceprints").fetchone()[0]
                clean_name = f"بصمة #{int(count) + 1}"
            if activate:
                conn.execute("UPDATE voiceprints SET is_active = 0")
            cur = conn.execute(
                """
                INSERT INTO voiceprints (name, profile_json, f0_hz, ref_db, version, is_active, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clean_name,
                    json.dumps(prof_dict),
                    float(sp.f0_hz),
                    float(sp.ref_db),
                    int(sp.version),
                    1 if activate else 0,
                    now,
                ),
            )
            conn.commit()
            new_id = int(cur.lastrowid)
            row = conn.execute(
                "SELECT * FROM voiceprints WHERE id = ?",
                (new_id,),
            ).fetchone()
            return self._row_to_dict(row)

    def activate(self, voiceprint_id: int) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM voiceprints WHERE id = ?",
                (int(voiceprint_id),),
            ).fetchone()
            if row is None:
                return None
            conn.execute("UPDATE voiceprints SET is_active = 0")
            conn.execute(
                "UPDATE voiceprints SET is_active = 1 WHERE id = ?",
                (int(voiceprint_id),),
            )
            conn.commit()
            updated = conn.execute(
                "SELECT * FROM voiceprints WHERE id = ?",
                (int(voiceprint_id),),
            ).fetchone()
            return self._row_to_dict(updated) if updated is not None else None

    def clear_active(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("UPDATE voiceprints SET is_active = 0")
            conn.commit()

    def delete(self, voiceprint_id: int) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM voiceprints WHERE id = ?",
                (int(voiceprint_id),),
            )
            conn.commit()
            return cur.rowcount > 0
