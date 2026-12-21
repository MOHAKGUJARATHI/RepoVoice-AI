from __future__ import annotations

import argparse
import asyncio
import json
import struct
import sys
import time
import wave
from contextlib import suppress
from pathlib import Path
from typing import cast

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
RECEIVE_TIMEOUT_S = 20.0
REPLY_WAV_PATH = _AI_SERVICE_ROOT / "tmp_audio" / "stt_smoke_reply.wav"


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


def _write_wav(path: Path, pcm: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE_HZ)
        wf.writeframes(pcm)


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


async def _send_barge_in_later(ws: ClientConnection, delay_ms: int, sent_flag: list[bool]) -> None:
    await asyncio.sleep(delay_ms / 1000.0)
    await ws.send(json.dumps({"type": "barge_in"}))
    sent_flag.append(True)
    print(f"barge_in_sent_after_ms: {delay_ms}")


async def _receive_events(
    ws: ClientConnection,
    done_event: asyncio.Event,
    eos_sent_ts: list[float],
    barge_in_after_ms: int | None,
) -> dict[str, object]:
    interim_count = 0
    final_utterance: str | None = None
    reply_chunks: list[str] = []
    reply_done_msg: str | None = None
    latency_msg: str | None = None
    latency_question_msg: str | None = None
    audio_start_msg: str | None = None
    audio_end_msg: str | None = None
    error_msgs: list[str] = []
    statuses: list[str] = []
    reply_pcm = bytearray()
    first_audio_ts: float | None = None
    barge_in_task: asyncio.Task[None] | None = None
    barge_in_sent: list[bool] = []
    frames_after_barge_in = 0

    try:
        while not done_event.is_set():
            raw_msg = await asyncio.wait_for(ws.recv(), timeout=RECEIVE_TIMEOUT_S)
            if isinstance(raw_msg, bytes):
                if first_audio_ts is None:
                    first_audio_ts = time.monotonic()
                    if barge_in_after_ms is not None and barge_in_task is None:
                        barge_in_task = asyncio.create_task(
                            _send_barge_in_later(ws, barge_in_after_ms, barge_in_sent)
                        )
                if barge_in_sent:
                    frames_after_barge_in += 1
                reply_pcm.extend(raw_msg)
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
            elif msg_type == "audio_start":
                audio_start_msg = raw_msg
            elif msg_type == "audio_end":
                audio_end_msg = raw_msg
            elif msg_type == "latency":
                latency_msg = raw_msg
            elif msg_type == "latency_question":
                latency_question_msg = raw_msg
            elif msg_type == "error":
                error_msgs.append(raw_msg)
                if parsed.get("code") == "stt_unavailable":
                    done_event.set()
                    break
            elif msg_type == "status":
                state = str(parsed.get("state"))
                statuses.append(state)
                if state == "listening" and (
                    audio_end_msg is not None
                    or (latency_msg is not None and audio_start_msg is None)
                    or barge_in_sent
                ):
                    done_event.set()
                    break
    finally:
        if barge_in_task is not None and not barge_in_task.done():
            barge_in_task.cancel()
            with suppress(asyncio.CancelledError):
                await barge_in_task

    client_ttfb_ms: float | None = None
    if eos_sent_ts and first_audio_ts is not None:
        client_ttfb_ms = round((first_audio_ts - eos_sent_ts[0]) * 1000.0, 1)

    return {
        "interim_count": interim_count,
        "final_utterance": final_utterance,
        "reply_chunks": reply_chunks,
        "reply_done_msg": reply_done_msg,
        "audio_start_msg": audio_start_msg,
        "audio_end_msg": audio_end_msg,
        "latency_msg": latency_msg,
        "latency_question_msg": latency_question_msg,
        "error_msgs": error_msgs,
        "statuses": statuses,
        "reply_pcm": bytes(reply_pcm),
        "client_ttfb_ms": client_ttfb_ms,
        "barge_in_sent": bool(barge_in_sent),
        "frames_after_barge_in": frames_after_barge_in,
    }


async def run_smoke(
    *,
    send_end_of_speech: bool = True,
    sentence: str = TEST_SENTENCE,
    barge_in_after_ms: int | None = None,
) -> None:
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
        eos_sent_ts: list[float] = []
        recv_task = asyncio.create_task(
            _receive_events(ws, done_event, eos_sent_ts, barge_in_after_ms)
        )
        try:
            for frame in speech_frames:
                if done_event.is_set():
                    break
                await ws.send(frame)
                await asyncio.sleep(FRAME_DURATION_MS / 1000.0)

            if send_end_of_speech and not done_event.is_set():
                eos_sent_ts.append(time.monotonic())
                await ws.send(json.dumps({"type": "end_of_speech"}))

            for frame in silence_frames:
                if done_event.is_set():
                    break
                await ws.send(frame)
                await asyncio.sleep(FRAME_DURATION_MS / 1000.0)

            result = await asyncio.wait_for(recv_task, timeout=RECEIVE_TIMEOUT_S)
        finally:
            if not recv_task.done():
                recv_task.cancel()
                with suppress(asyncio.CancelledError):
                    await recv_task
            with suppress(Exception):
                await ws.send(json.dumps({"type": "end"}))

    error_msgs = cast(list[str], result["error_msgs"])
    for err in error_msgs:
        print(f"error_msg: {err}")

    print(f"interim_count: {result['interim_count']}")
    print(f"final_utterance: {result['final_utterance']}")
    chunk_texts: list[str] = []
    reply_chunks = cast(list[str], result["reply_chunks"])
    for idx, chunk in enumerate(reply_chunks, start=1):
        print(f"reply_chunk[{idx}]: {chunk}")
        chunk_text = json.loads(chunk).get("text")
        if isinstance(chunk_text, str):
            chunk_texts.append(chunk_text)
    if chunk_texts:
        print(f"full_reply: {' '.join(chunk_texts)}")
    if result["reply_done_msg"] is not None:
        print(f"reply_done: {result['reply_done_msg']}")
    if result["audio_start_msg"] is not None:
        print(f"audio_start: {result['audio_start_msg']}")
    reply_pcm = result["reply_pcm"]
    if isinstance(reply_pcm, bytes) and reply_pcm:
        _write_wav(REPLY_WAV_PATH, reply_pcm)
        duration_s = round(len(reply_pcm) / (SAMPLE_RATE_HZ * 2), 2)
        print(f"audio_bytes: {len(reply_pcm)} duration_s: {duration_s} saved_wav: {REPLY_WAV_PATH}")
    if result["audio_end_msg"] is not None:
        print(f"audio_end: {result['audio_end_msg']}")
    print(f"statuses: {result['statuses']}")
    latency_msg = result["latency_msg"]
    print(f"latency_msg: {latency_msg}")
    latency_question_msg = result["latency_question_msg"]
    print(f"latency_question_msg: {latency_question_msg}")
    if isinstance(latency_msg, str):
        latency_data = json.loads(latency_msg)
        print(f"first_token_ms: {latency_data.get('llm_ms')}")
        print(f"first_chunk_ms: {latency_data.get('llm_first_chunk_ms')}")
        print(f"tts_ms: {latency_data.get('tts_ms')}")
        print(f"opener_ms: {latency_data.get('opener_ms')}")
        print(f"total_ms: {latency_data.get('total_ms')}")
    if isinstance(latency_question_msg, str):
        lq_data = json.loads(latency_question_msg)
        print(f"first_question_audio_ms: {lq_data.get('first_question_audio_ms')}")
    print(f"client_eos_to_first_audio_ms: {result['client_ttfb_ms']}")
    if barge_in_after_ms is not None:
        print(
            f"barge_in_sent: {result['barge_in_sent']} "
            f"frames_after_barge_in: {result['frames_after_barge_in']}"
        )


def main() -> None:
    """Entrypoint for streaming STT+LLM+TTS smoke check."""
    parser = argparse.ArgumentParser(description="Streaming STT+LLM+TTS smoke test")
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
    parser.add_argument(
        "--barge-in-after-ms",
        type=int,
        default=None,
        help="Send barge_in N ms after receiving the first binary audio frame.",
    )
    args = parser.parse_args()
    asyncio.run(
        run_smoke(
            send_end_of_speech=not bool(args.no_end_of_speech),
            sentence=str(args.sentence),
            barge_in_after_ms=args.barge_in_after_ms,
        )
    )


if __name__ == "__main__":
    main()
