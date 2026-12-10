"""Real-time streaming: REST info + the WebSocket endpoint."""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import secrets

from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from rvc_platform.core.errors import RealtimeError
from rvc_platform.engine.rvc.speaker_guard import (
    build_speaker_profile,
    verify_speaker_match,
)


logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/realtime", tags=["realtime"])


def _svc(request: Request):
    return request.app.state.services


@router.get("/info")
def info(request: Request):
    svc = _svc(request)
    loaded = svc["models"].loaded()
    cfg = svc["config"].realtime
    # the model the UI should preselect: the env-driven HuggingFace default
    # (e.g. eng7mi/Iraqi-v3) when present, otherwise the engine-loaded model.
    default_model = None
    recommended = None
    hf = svc.get("huggingface")
    if hf is not None:
        hf_status = hf.status()
        default_model = hf_status["default_model"]
        recommended = hf_status["recommended"]
    if loaded is not None and loaded.f0:
        default_model = loaded.name
    return {
        "available": loaded is not None and loaded.f0,
        "block_ms": cfg.block_ms,
        "crossfade_ms": cfg.crossfade_ms,
        "lookback_ms": cfg.lookback_ms,
        "silence_threshold_db": cfg.silence_threshold_db,
        "f0_method": cfg.f0_method,
        "loaded_model": loaded.to_dict() if loaded else None,
        "default_model": default_model,
        "recommended": recommended,
        "note": "protocol: TEXT control frames + BINARY int16 mono 16kHz in / tgt-sr out",
    }


class EnrollRequest(BaseModel):
    pcm_b64: str


class VerifyEnrollRequest(BaseModel):
    pcm_b64: str
    profile: dict[str, Any]


class SaveVoiceprintRequest(BaseModel):
    name: str = ""
    profile: dict[str, Any]
    activate: bool = True


def _decode_pcm16(pcm_b64: str) -> np.ndarray:
    raw = base64.b64decode(pcm_b64)
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def _vp_repo(request: Request):
    svc = _svc(request)
    repo = svc.get("voiceprints")
    if repo is None:
        from rvc_platform.infrastructure.persistence.voiceprint_repository import VoiceprintRepository

        repo = VoiceprintRepository()
        svc["voiceprints"] = repo
    return repo


@router.post("/enroll")
def enroll_speaker(req: EnrollRequest):
    try:
        wav = _decode_pcm16(req.pcm_b64)
        profile = build_speaker_profile(wav)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"تعذّر تحليل بصمة الصوت: {exc}") from exc
    return {
        "ok": True,
        "profile": profile.to_dict(),
        "f0_hz": round(profile.f0_hz, 1),
        "ref_db": round(profile.ref_db, 1),
    }


@router.post("/enroll/verify")
def verify_enroll_speaker(req: VerifyEnrollRequest):
    try:
        wav = _decode_pcm16(req.pcm_b64)
        result = verify_speaker_match(wav, req.profile)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"تعذّر التحقق من بصمة الصوت: {exc}") from exc
    return {"ok": True, **result}


@router.get("/voiceprints")
def list_voiceprints(request: Request):
    repo = _vp_repo(request)
    items = repo.list_all()
    active = next((item for item in items if item["is_active"]), None)
    return {"items": items, "active": active}


@router.post("/voiceprints")
def save_voiceprint(request: Request, req: SaveVoiceprintRequest):
    repo = _vp_repo(request)
    try:
        item = repo.save(req.name, req.profile, activate=req.activate)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"تعذّر حفظ البصمة الصوتية: {exc}") from exc
    return {"ok": True, "item": item}


@router.post("/voiceprints/deactivate")
def deactivate_voiceprint(request: Request):
    repo = _vp_repo(request)
    repo.clear_active()
    return {"ok": True}


@router.post("/voiceprints/{voiceprint_id}/activate")
def activate_voiceprint(request: Request, voiceprint_id: int):
    repo = _vp_repo(request)
    item = repo.activate(voiceprint_id)
    if item is None:
        raise HTTPException(status_code=404, detail="البصمة الصوتية غير موجودة")
    return {"ok": True, "item": item}


@router.delete("/voiceprints/{voiceprint_id}")
def delete_voiceprint(request: Request, voiceprint_id: int):
    repo = _vp_repo(request)
    deleted = repo.delete(voiceprint_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="البصمة الصوتية غير موجودة")
    return {"ok": True}


@router.get("/stats")
def stats(request: Request):
    svc = _svc(request)
    agg = svc["realtime"].aggregate_latency()
    sessions = [
        s.stats() for s in list(svc["realtime"].sessions.values())
    ]
    return {"aggregate": agg, "sessions": sessions}


@router.websocket("/ws")
async def realtime_ws(ws: WebSocket) -> None:
    svc = ws.app.state.services
    auth = svc["auth"]
    token_param = ws.query_params.get("token")
    # browsers cannot set Authorization headers on WebSocket: the token rides
    # the query string; comparison is constant-time either way.
    if auth.enabled and (not token_param
                         or not secrets.compare_digest(token_param, auth._token)):
        await ws.close(code=4401, reason="unauthorized")
        return
    await ws.accept()
    session = None
    send_lock = asyncio.Lock()
    audio_queue: asyncio.Queue[tuple[Any, bytes] | None] = asyncio.Queue()

    async def send_json(payload: dict[str, Any]) -> None:
        async with send_lock:
            await ws.send_json(payload)

    async def send_bytes(payload: bytes) -> None:
        async with send_lock:
            await ws.send_bytes(payload)

    async def audio_worker() -> None:
        while True:
            item = await audio_queue.get()
            if item is None:
                audio_queue.task_done()
                break
            sess, data = item
            try:
                # If blocks backed up (>3 blocks ahead), fast-skip stale frames to prevent multi-second RTT snowball
                if audio_queue.qsize() >= 3:
                    out = sess.empty_block_bytes()
                else:
                    out = await asyncio.to_thread(sess.process, data)
                await send_bytes(out)
            except Exception as exc:  # noqa: BLE001
                logger.exception("realtime audio worker failed")
                try:
                    await send_json({"type": "error", "message": str(exc)})
                except Exception:
                    pass
                break
            finally:
                audio_queue.task_done()

    worker_task = asyncio.create_task(audio_worker())
    try:
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                break
            if "text" in message and message["text"] is not None:
                try:
                    control = json.loads(message["text"])
                except json.JSONDecodeError:
                    await send_json({"type": "error", "message": "bad json"})
                    continue
                kind = control.get("type")
                if kind == "start":
                    if session is not None:
                        while not audio_queue.empty():
                            try:
                                audio_queue.get_nowait()
                                audio_queue.task_done()
                            except asyncio.QueueEmpty:
                                break
                        svc["realtime"].close(session)
                    # optional per-session block size (60..500 ms) — lets the
                    # client trade latency against GPU headroom without a
                    # server restart; validated inside new_session().
                    requested_block_ms = control.get("block_ms")
                    try:
                        session = svc["realtime"].new_session(requested_block_ms)
                    except RealtimeError as exc:
                        session = None
                        await send_json({"type": "error", "message": str(exc)})
                        continue
                    try:
                        hello = await asyncio.to_thread(
                            session.load,
                            control.get("model"),
                            control.get("settings") or {},
                        )
                        await send_json({"type": "started", **hello})
                    except Exception as exc:
                        svc["realtime"].close(session)
                        session = None
                        await send_json({"type": "error", "message": str(exc)})
                elif kind == "settings" and session is not None:
                    session.update(control.get("settings") or {})
                    await send_json({"type": "settings_applied"})
                elif kind == "rtt" and session is not None:
                    # client-measured round-trip of a played block (ms) — feeds
                    # client_rtt_p95_ms in /stats (was never populated before).
                    try:
                        rtt_ms = float(control.get("rtt_ms"))
                    except (TypeError, ValueError):
                        rtt_ms = None
                    if rtt_ms is not None and rtt_ms > 0:
                        session.client_reported_rtt_ms.append(rtt_ms)
                        del session.client_reported_rtt_ms[:-20]
                elif kind == "ping":
                    pong_payload: dict[str, Any] = {
                        "type": "pong",
                        "blocks": session.blocks if session else 0,
                        "guard_status": session.engine.speaker_guard.last_reason if session else "silence",
                        "speaker_locked": (session.engine.speaker_guard.profile is not None) if session else False,
                        "voiceprint_enabled": session.engine.voiceprint_enabled if session else False,
                    }
                    if "ts" in control:
                        pong_payload["ts"] = control["ts"]
                    await send_json(pong_payload)
                elif kind == "stats":
                    await send_json({"type": "stats", **(session.stats() if session else {})})
                else:
                    await send_json({"type": "error", "message": f"unknown control {kind}"})
            elif "bytes" in message and message["bytes"] is not None:
                if session is None:
                    await send_json({"type": "error", "message": "send {type:start} first"})
                    continue
                await audio_queue.put((session, message["bytes"]))
    except WebSocketDisconnect:
        pass
    except Exception as exc:  # noqa: BLE001 - report then clean up
        logger.exception("realtime ws failed")
        try:
            await send_json({"type": "error", "message": str(exc)})
        except Exception:
            pass
    finally:
        try:
            await audio_queue.put(None)
            await asyncio.wait_for(worker_task, timeout=2.0)
        except Exception:
            worker_task.cancel()
        if session is not None:
            svc["realtime"].close(session)
