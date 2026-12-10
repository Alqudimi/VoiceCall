"""VCClient Forge WebSocket proxy — بث لحظي عبر خادم Forge مباشرةً.

يُجلس بروكسي WS شفاف بين متصفح لوحة التحكم وخادم Forge، فيتصل من نفس
الأصل (single-origin) دون كشف منفذ Forge للخارج، ويحمل رمز المصادقة
عبر معامل الاستعلام تمامًا كنمط /api/realtime/ws.

المسارات (كلها تابعة للبادئة /api/vcforge):
    WS /ws        → Forge /api/ws/audio  (صوت المحوّل، f32le)
    WS /ws/status → Forge /api/ws/status (تليمتري نصي JSON)

ملاحظات بروتوكول (من التحقق الفعلي على Forge):
- الإطارات النصية من Forge تُمرَّر كما هي، والثنائية صوت f32le.
- الإطارات من العميل: نص JSON (settings/أوامر) أو ثنائية PCM.
- Forge يقفل عند قطع الاتصال — يُغلق بروكسينا الجانبين بنفس الكود.
"""
from __future__ import annotations

import asyncio
import logging

import websockets
from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect
from websockets.asyncio.client import connect as ws_connect

from rvc_platform.application.vcforge_service import (
    VCForgeService,
    forge_base_url,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["vcforge-ws"])


def _unit(request: Request) -> VCForgeService:
    unit = request.app.state.services.get("vcforge")
    if unit is None:
        raise HTTPException(status_code=503, detail="وحدة VCClient Forge غير مهيأة على هذا الخادم")
    return unit


def _forge_ws_url(path: str) -> str:
    """http://host:port → ws://host:port + مسار WS الخاص بـ Forge."""
    base = forge_base_url().replace("http://", "ws://", 1).replace("https://", "wss://", 1)
    return base + path


async def _pipe(client_ws: WebSocket, forge_ws) -> None:
    """نقل ثنائي الاتجاه حتى أول قطع من أي طرف، مع إغلاق متزامن للطرف الآخر."""
    client_closed = asyncio.Event()

    async def client_to_forge() -> None:
        try:
            while True:
                msg = await client_ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("text") is not None:
                    await forge_ws.send(msg["text"])
                elif msg.get("bytes") is not None:
                    await forge_ws.send(msg["bytes"])
        except (WebSocketDisconnect, RuntimeError):
            pass
        except Exception:  # noqa: BLE001 — log ثم أغلق نظيفًا
            logger.debug("vcforge ws client→forge closed", exc_info=True)
        finally:
            client_closed.set()
            try:
                await forge_ws.close()
            except Exception:  # noqa: BLE001
                pass

    async def forge_to_client() -> None:
        try:
            async for msg in forge_ws:
                if isinstance(msg, str):
                    await client_ws.send_text(msg)
                else:
                    await client_ws.send_bytes(msg)
        except Exception:  # noqa: BLE001
            pass
        finally:
            try:
                await client_ws.close()
            except Exception:  # noqa: BLE001
                pass

    # Python ≥3.12: asyncio.wait requires tasks, not coroutines
    tasks = [asyncio.ensure_future(client_to_forge()),
             asyncio.ensure_future(forge_to_client())]
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
    finally:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def _proxy_ws(ws: WebSocket, forge_path: str) -> None:
    """قبول WS من العميل ثم جسره إلى Forge (صوت أو تليمتري)."""
    unit = _unit(ws)
    if not await asyncio.to_thread(unit._server_running):
        await ws.close(code=4503, reason="forge server not running")
        return
    await ws.accept()
    url = _forge_ws_url(forge_path)
    try:
        async with ws_connect(url, max_size=2 ** 22, open_timeout=10.0) as forge_ws:
            await _pipe(ws, forge_ws)
    except websockets.exceptions.InvalidStatus as exc:
        # Forge رفض مصافحة WS (مثلًا الجلسة ليست قيد التشغيل)
        code = getattr(getattr(exc, "response", None), "status_code", None)
        reason = f"forge ws handshake failed: {code or exc}"
        try:
            await ws.close(code=4502, reason=reason[:100])
        except Exception:  # noqa: BLE001
            pass
    except Exception as exc:  # noqa: BLE001 — اتصال انقطع في أي نقطة
        try:
            await ws.close(code=4511, reason=str(exc)[:100])
        except Exception:  # noqa: BLE001
            pass


@router.websocket("/api/vcforge/ws")
async def forge_ws_audio(ws: WebSocket) -> None:
    """صوت البث اللحظي — جسر كامل إلى Forge /api/ws/audio."""
    await _proxy_ws(ws, "/api/ws/audio")


@router.websocket("/api/vcforge/ws/status")
async def forge_ws_status(ws: WebSocket) -> None:
    """تليمتري Forge — جسر إلى /api/ws/status (إطارات نصية دورية)."""
    await _proxy_ws(ws, "/api/ws/status")
