from __future__ import annotations

import argparse
import asyncio
import json
import struct
import sys
from contextlib import suppress
from pathlib import Path

import httpx
from websockets.asyncio.client import ClientConnection
from websockets.asyncio.client import connect as ws_connect
from websockets.typing import Origin

_AI_SERVICE_ROOT = Path(__file__).resolve().parent.parent
if str(_AI_SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(_AI_SERVICE_ROOT))

from app.config import get_settings  # noqa: E402
from app.voice.ws_auth import mint_ws_token  # noqa: E402

TEST_SENTENCE = (
    "I parse the body with express dot json first, "
    "then I verify the signature using the secret from the environment."
)
SAMPLE_RATE_HZ = 16000
CHANNELS = 1
FRAME_DURATION_MS = 20
FRAME_BYTES = (SAMPLE_RATE_HZ * 2 * CHANNELS * FRAME_DURATION_MS) // 1000
TRAILING_SILENCE_SECONDS = 1.5
TRAILING_SILENCE_BYTES = int(SAMPLE_RATE_HZ * 2 * CHANNELS * TRAILING_SILENCE_SECONDS)
SILENCE_THRESHOLD = 300
KEEP_TRAILING_MS = 50
RECEIVE_TIMEOUT_S = 15.0


def trim_trailing_silence(
    pcm: bytes,
    threshold: int = SILENCE_THRESHOLD,
    keep_ms: int = KEEP_TRAILING_MS,
) -> bytes:
    """Drop trailing s16le samples below threshold, keeping ~keep_ms of tail."""
    sample_count = len(pcm) // 2
    if sample_count == 0:
        return b""
    samples = struct.unpack(f"<{sample_count}h", pcm[: sample_count * 2])
    last_active = -1
    for idx in range(sample_count - 1, -1, -1):
        if abs(samples[idx]) >= threshold:
            last_active = idx
            break
    if last_active == -1:
        return b""
    keep_samples = (SAMPLE_RATE_HZ * keep_ms) // 1000
    end_idx = min(sample_count, last_active + 1 + keep_samples)
    return struct.pack(f"<{end_idx}h", *samples[:end_idx])


async def fetch_tts_pcm(api_key: str, text: str) -> bytes:
    """Fetch 16 kHz mono linear16 raw PCM from Deepgram TTS REST API.

    Official docs: https://developers.deepgram.com/reference/text-to-speech/speak-request
    """
    url = "https://api.deepgram.com/v1/speak"
    params = {
        "encoding": "linear16",
        "sample_rate": str(SAMPLE_RATE_HZ),
        "container": "none",
    }
    headers = {
        "Authorization": f"Token {api_key}",
        "Content-Type": "application/json",
    }
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(url, params=params, headers=headers, json={"text": text})
        resp.raise_for_status()
        return resp.content


async def _receive_events(
    ws: ClientConnection,
    done_event: asyncio.Event,
) -> tuple[int, str | None, list[str], str | None, str | None, str | None]:
    interim_count = 0
    final_utterance: str | None = None
    reply_chunks: list[str] = []
    reply_done_msg: str | None = None
    latency_msg: str | None = None
    error_msg: str | None = None

    while not done_event.is_set():
        raw_msg = await asyncio.wait_for(ws.recv(), timeout=RECEIVE_TIMEOUT_S)
        if isinstance(raw_msg, bytes):
            continue
        parsed = json.loads(raw_msg)
        msg_type = parsed.get("type")
        if msg_type == "transcript" and parsed.get("final") is False:
            interim_count += 1
        elif msg_type == "utterance":
            text = parsed.get("text")
            if isinstance(text, str):
                final_utterance = text
        elif msg_type == "reply_chunk":
            reply_chunks.append(raw_msg)
        elif msg_type == "reply_done":
            reply_done_msg = raw_msg
        elif msg_type == "latency":
            latency_msg = raw_msg
            if final_utterance is not None:
                done_event.set()
                break
        elif msg_type == "error":
            error_msg = raw_msg
            done_event.set()
            break

    return interim_count, final_utterance, reply_chunks, reply_done_msg, latency_msg, error_msg


async def run_smoke(*, send_end_of_speech: bool = True, sentence: str = TEST_SENTENCE) -> None:
    """Stream trimmed Deepgram TTS PCM + silence through local /ws/interview/{session_id}."""
    settings = get_settings()
    secret = (
        settings.service_token.get_secret_value().strip()
        if settings.service_token is not None
        else ""
    )
    dg_key = (
        settings.deepgram_api_key.get_secret_value().strip()
        if settings.deepgram_api_key is not None
        else ""
    )
    if not secret:
        raise RuntimeError("SERVICE_TOKEN is required to run stt_smoke.py")
    if not dg_key:
        raise RuntimeError("DEEPGRAM_API_KEY is required to run stt_smoke.py")

    raw_pcm = await fetch_tts_pcm(dg_key, sentence)
    speech_pcm = trim_trailing_silence(raw_pcm)
    silence_pcm = b"\x00" * TRAILING_SILENCE_BYTES
    speech_frames = [
        speech_pcm[i : i + FRAME_BYTES] for i in range(0, len(speech_pcm), FRAME_BYTES)
    ]
    silence_frames = [
        silence_pcm[i : i + FRAME_BYTES] for i in range(0, len(silence_pcm), FRAME_BYTES)
    ]

    session_id = "stt-smoke-session"
    token = mint_ws_token(
        session_id=session_id,
        secret=secret,
        ttl_seconds=settings.ws_token_ttl_seconds,
    )
    ws_url = f"ws://127.0.0.1:{settings.ai_service_port}/ws/interview/{session_id}?token={token}"

    mode_label = "end_of_speech+finalize" if send_end_of_speech else "no-end-of-speech"
    raw_ms = round((len(raw_pcm) / (SAMPLE_RATE_HZ * 2)) * 1000.0, 1)
    trimmed_ms = round((len(speech_pcm) / (SAMPLE_RATE_HZ * 2)) * 1000.0, 1)

    async with ws_connect(ws_url, origin=Origin(settings.client_origin)) as ws:
        await ws.send(json.dumps({"type": "start"}))
        start_ack = await asyncio.wait_for(ws.recv(), timeout=10.0)
        print(f"mode: {mode_label} (raw_tts_ms={raw_ms}, trimmed_speech_ms={trimmed_ms})")
        print(f"status_msg: {start_ack}")

        done_event = asyncio.Event()
        recv_task = asyncio.create_task(_receive_events(ws, done_event))
        try:
            for frame in speech_frames:
                if done_event.is_set():
                    break
                await ws.send(frame)
                await asyncio.sleep(FRAME_DURATION_MS / 1000.0)

            if send_end_of_speech and not done_event.is_set():
                await ws.send(json.dumps({"type": "end_of_speech"}))

            for frame in silence_frames:
                if done_event.is_set():
                    break
                await ws.send(frame)
                await asyncio.sleep(FRAME_DURATION_MS / 1000.0)

            (
                interim_count,
                final_utterance,
                reply_chunks,
                reply_done_msg,
                latency_msg,
                error_msg,
            ) = await asyncio.wait_for(recv_task, timeout=RECEIVE_TIMEOUT_S)
        finally:
            if not recv_task.done():
                recv_task.cancel()
                with suppress(asyncio.CancelledError):
                    await recv_task
            with suppress(Exception):
                await ws.send(json.dumps({"type": "end"}))

    if error_msg is not None:
        print(f"error_msg: {error_msg}")
    print(f"interim_count: {interim_count}")
    print(f"final_utterance: {final_utterance}")
    chunk_texts: list[str] = []
    for idx, chunk in enumerate(reply_chunks, start=1):
        print(f"reply_chunk[{idx}]: {chunk}")
        chunk_text = json.loads(chunk).get("text")
        if isinstance(chunk_text, str):
            chunk_texts.append(chunk_text)
    if chunk_texts:
        print(f"full_reply: {' '.join(chunk_texts)}")
    if reply_done_msg is not None:
        print(f"reply_done: {reply_done_msg}")
    print(f"latency_msg: {latency_msg}")
    if latency_msg is not None:
        latency_data = json.loads(latency_msg)
        print(f"first_token_ms: {latency_data.get('llm_ms')}")
        print(f"first_chunk_ms: {latency_data.get('llm_first_chunk_ms')}")


def main() -> None:
    """Entrypoint for streaming STT smoke check."""
    parser = argparse.ArgumentParser(description="Streaming STT smoke test")
    parser.add_argument(
        "--no-end-of-speech",
        action="store_true",
        help="Skip sending end_of_speech to measure raw Deepgram endpointing.",
    )
    parser.add_argument(
        "--sentence",
        type=str,
        default=TEST_SENTENCE,
        help="Override the test sentence synthesized via Deepgram TTS.",
    )
    args = parser.parse_args()
    asyncio.run(
        run_smoke(
            send_end_of_speech=not bool(args.no_end_of_speech),
            sentence=str(args.sentence),
        )
    )


if __name__ == "__main__":
    main()
