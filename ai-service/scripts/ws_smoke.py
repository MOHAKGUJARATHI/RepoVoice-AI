from __future__ import annotations

import asyncio
import json
import math
import struct
import sys
from pathlib import Path

import httpx
from websockets.asyncio.client import connect as ws_connect
from websockets.typing import Origin

_AI_SERVICE_ROOT = Path(__file__).resolve().parent.parent
if str(_AI_SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(_AI_SERVICE_ROOT))

from app.config import get_settings  # noqa: E402
from app.voice.ws_auth import mint_ws_token  # noqa: E402

SAMPLE_RATE_HZ = 16000
FRAME_DURATION_MS = 20
SAMPLES_PER_FRAME = (SAMPLE_RATE_HZ * FRAME_DURATION_MS) // 1000
TOTAL_DURATION_S = 2.0
NUM_FRAMES = int((TOTAL_DURATION_S * 1000) // FRAME_DURATION_MS)
TONE_FREQ_HZ = 440.0
AMPLITUDE = 8000


def generate_sine_pcm_frames() -> list[bytes]:
    """Generate 2 seconds of 440 Hz sine PCM (16 kHz, mono, s16le) in 20 ms frames."""
    frames: list[bytes] = []
    sample_index = 0
    for _ in range(NUM_FRAMES):
        samples: list[int] = []
        for _ in range(SAMPLES_PER_FRAME):
            t = sample_index / SAMPLE_RATE_HZ
            value = int(AMPLITUDE * math.sin(2.0 * math.pi * TONE_FREQ_HZ * t))
            samples.append(value)
            sample_index += 1
        frames.append(struct.pack(f"<{SAMPLES_PER_FRAME}h", *samples))
    return frames


async def run_smoke() -> None:
    """Connect to /ws/interview/{session_id}, stream 2s sine PCM, and print loopback stats."""
    settings = get_settings()
    secret = (
        settings.service_token.get_secret_value().strip()
        if settings.service_token is not None
        else ""
    )
    if not secret:
        raise RuntimeError("SERVICE_TOKEN is required in environment/.env to run ws_smoke.py")

    health_url = f"http://127.0.0.1:{settings.ai_service_port}/health"
    async with httpx.AsyncClient(timeout=5.0) as client:
        resp = await client.get(health_url)
        resp.raise_for_status()
        health_data = resp.json()
    if health_data.get("voice_mode") == "stt":
        print("server is in STT mode, loopback is disabled; use scripts/stt_smoke.py")
        raise SystemExit(1)

    session_id = "smoke-session"
    token = mint_ws_token(
        session_id=session_id,
        secret=secret,
        ttl_seconds=settings.ws_token_ttl_seconds,
    )
    ws_url = f"ws://127.0.0.1:{settings.ai_service_port}/ws/interview/{session_id}?token={token}"

    frames = generate_sine_pcm_frames()
    sent_bytes = sum(len(frame) for frame in frames)
    received_bytes = 0
    received_frames = 0
    latency_msg: str | None = None

    async with ws_connect(ws_url, origin=Origin(settings.client_origin)) as ws:
        await ws.send(json.dumps({"type": "start"}))
        start_ack = await ws.recv()
        print(f"status_msg: {start_ack}")

        for frame in frames:
            await ws.send(frame)
            await asyncio.sleep(FRAME_DURATION_MS / 1000.0)

        await ws.send(json.dumps({"type": "end_of_speech"}))

        while True:
            msg = await ws.recv()
            if isinstance(msg, bytes):
                received_bytes += len(msg)
                received_frames += 1
                continue
            parsed = json.loads(msg)
            msg_type = parsed.get("type")
            if msg_type == "latency":
                latency_msg = msg
            elif msg_type == "status" and parsed.get("state") == "listening":
                break

        await ws.send(json.dumps({"type": "end"}))

    print(f"latency_msg: {latency_msg}")
    print(f"sent_frames: {len(frames)}, sent_bytes: {sent_bytes}")
    print(f"received_frames: {received_frames}, received_bytes: {received_bytes}")


def main() -> None:
    """Entrypoint for WebSocket loopback smoke check."""
    asyncio.run(run_smoke())


if __name__ == "__main__":
    main()
