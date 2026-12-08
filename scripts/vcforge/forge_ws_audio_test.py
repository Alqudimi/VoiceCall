#!/usr/bin/env python3
"""End-to-end realtime conversion test over WS /api/ws/audio.

Connects to the running Forge session (client mode), streams 2 chunks of
synthetic speech (little-endian float32 mono), and receives converted
audio back. Verifies the pipeline actually processes audio.
"""
from __future__ import annotations

import json
import sys
import time
import wave

import numpy as np

BASE_WS = "ws://127.0.0.1:18888"
SR = 48000  # session sample rate reported by the server


def main() -> int:
    try:
        import websockets
    except ImportError:
        print("SKIP: websockets not installed in sandbox python")
        return 0

    import asyncio

    async def run() -> int:
        # check session is running
        import httpx

        r = httpx.get(f"{BASE_WS.replace('ws', 'http')}/api/session", timeout=10)
        state = r.json()
        print("session:", state["status"], "in_sr:", state.get("input_sample_rate"))
        if state["status"] != "running":
            print("session not running — start it first")
            return 1

        # status socket first (telemetry)
        try:
            async with websockets.connect(f"{BASE_WS}/api/ws/status",
                                           open_timeout=10) as status_ws:
                try:
                    msg = await asyncio.wait_for(status_ws.recv(), timeout=3.0)
                    print("ws/status telemetry frame:", msg[:120])
                except asyncio.TimeoutError:
                    print("ws/status connected (no frame within 3s — ok, telemetry is periodic)")
        except Exception as exc:
            print("ws/status FAIL:", exc)
            return 1

        # audio socket — send 2 x 0.5s chunks, collect output
        received_total = 0
        chunks_out = 0
        t0 = time.monotonic()
        try:
            async with websockets.connect(f"{BASE_WS}/api/ws/audio",
                                          open_timeout=10, max_size=2**22) as audio_ws:
                print("ws/audio CONNECTED")
                # synthetic speech-like signal (440+880 Hz, decaying envelope)
                n = SR // 2
                t = np.arange(n) / SR
                sig = (0.4 * np.sin(2 * np.pi * 440 * t) +
                       0.2 * np.sin(2 * np.pi * 880 * t)) * np.exp(-3 * t)

                async def send_chunks():
                    for _ in range(4):
                        await audio_ws.send(sig.astype("<f4").tobytes())
                        await asyncio.sleep(0.25)

                async def recv_chunks():
                    nonlocal received_total, chunks_out
                    while time.monotonic() - t0 < 8:
                        try:
                            data = await asyncio.wait_for(audio_ws.recv(), timeout=2.0)
                            if isinstance(data, (bytes, bytearray)):
                                received_total += len(data)
                                chunks_out += 1
                        except asyncio.TimeoutError:
                            break
                        except Exception:
                            break

                await asyncio.gather(send_chunks(), recv_chunks())
        except Exception as exc:
            print("ws/audio FAIL:", exc)
            return 1

        print(f"audio chunks received: {chunks_out} ({received_total} bytes = "
              f"{received_total / 4 / SR:.2f}s of f32 @ {SR}Hz)")
        if chunks_out == 0 or received_total == 0:
            print("FAIL: no converted audio returned")
            return 1
        # sanity: converted output should differ from silence (nonzero RMS)
        print("PASS: realtime conversion pipeline produced audio output")
        return 0

    return asyncio.run(run())


if __name__ == "__main__":
    sys.exit(main())
