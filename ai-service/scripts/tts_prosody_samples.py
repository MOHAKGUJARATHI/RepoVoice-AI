from __future__ import annotations

import asyncio
import json
import sys
import time
import wave
from pathlib import Path
from urllib.parse import urlencode

from websockets.asyncio.client import connect as ws_connect

_AI_SERVICE_ROOT = Path(__file__).resolve().parent.parent
if str(_AI_SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(_AI_SERVICE_ROOT))

from app.config import get_settings  # noqa: E402
from app.voice.speakable import to_speakable  # noqa: E402
from app.voice.tts_stream import (  # noqa: E402
    TTS_CHANNELS,
    TTS_CONTAINER,
    TTS_ENCODING,
    DeepgramTtsConfig,
    DeepgramTtsSession,
)

OUT_DIR = _AI_SERVICE_ROOT / "tmp_audio"

INTERVIEWER_LINES = (
    "How do you make sure the raw body is untouched before you verify the signature?",
    "What happens to the HMAC if express.json parses the body first?",
    "If Stripe delivers that same event twice, how does your webhooks file handle it?",
)

# Line 3 split at the comma for A/B comparison of one flush vs two flushes.
COMMA_SPLIT_CHUNKS = (
    (
        "How do you make sure the raw body is untouched, "
        "before you verify the signature?",
        ("How do you make sure the raw body is untouched,", "before you verify the signature?"),
    ),
    (
        "What happens to the HMAC, if express.json parses the body first?",
        ("What happens to the HMAC,", "if express.json parses the body first?"),
    ),
    (
        "If Stripe delivers that same event twice, how does your webhooks file handle it?",
        ("If Stripe delivers that same event twice,", "how does your webhooks file handle it?"),
    ),
)

OPENER_VARIANTS = (
    ("none", ""),
    ("hm", "Hm."),
    ("hm_ellipsis", "Hm..."),
    ("um", "Um,"),
    ("okay_so", "Okay, so"),
    ("lets_see", "Let's see."),
)

# Aura-2 speed range is 0.7-1.5 in 0.05 increments:
# https://developers.deepgram.com/docs/tts-voice-controls
SPEED_VARIANTS = (0.9, 0.95, 1.0, 1.05)

# Streaming linear16 supports 16000 and 24000 Hz:
# https://developers.deepgram.com/docs/tts-media-output-settings
SAMPLE_RATE_VARIANTS = (16000, 24000)

# Flux TTS (/v2/speak) A/B listening samples only (NOT wired into live loop).
# Official docs:
# - Voices: https://developers.deepgram.com/docs/tts-models
# - Expressivity (-2..2): https://developers.deepgram.com/docs/tts-expressivity
FLUX_VOICES = ("flux-haley-en", "flux-naveen-en")
FLUX_EXPRESSIVITY_VALUES = (0, 1)


def _write_wav(path: Path, pcm: bytes, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(TTS_CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)


def _silence_gap(sample_rate: int, seconds: float = 0.45) -> bytes:
    return b"\x00" * int(sample_rate * 2 * TTS_CHANNELS * seconds)


async def _speak_lines(
    config: DeepgramTtsConfig,
    line_chunk_groups: list[tuple[str, ...]],
    out_path: Path,
    label: str,
) -> None:
    pcm_parts: list[bytes] = []
    ttfb_ms: list[float | None] = []
    async with DeepgramTtsSession(config) as tts:
        for group_idx, chunks in enumerate(line_chunk_groups):
            first_byte_ms: float | None = None
            t0 = time.monotonic()
            for chunk in chunks:
                if not chunk:
                    continue
                async for frame in tts.speak(to_speakable(chunk)):
                    if first_byte_ms is None:
                        first_byte_ms = round((time.monotonic() - t0) * 1000.0, 1)
                    pcm_parts.append(frame)
            ttfb_ms.append(first_byte_ms)
            if group_idx < len(line_chunk_groups) - 1:
                pcm_parts.append(_silence_gap(config.sample_rate))
    full_pcm = b"".join(pcm_parts)
    _write_wav(out_path, full_pcm, config.sample_rate)
    dur_s = round(len(full_pcm) / (config.sample_rate * 2), 2)
    print(f"[{label}] path={out_path} ttfb_ms={ttfb_ms} duration_s={dur_s}")


async def _render_flux_sample(
    api_key: str,
    voice: str,
    expressivity: int,
    sample_rate: int,
    out_path: Path,
) -> None:
    """Render one Flux TTS /v2/speak listening sample (not used in the live loop).

    Official docs: https://developers.deepgram.com/docs/tts-expressivity
    """
    params = {
        "model": voice,
        "encoding": TTS_ENCODING,
        "sample_rate": str(sample_rate),
        "container": TTS_CONTAINER,
        "expressivity": str(expressivity),
    }
    url = f"wss://api.deepgram.com/v2/speak?{urlencode(params)}"
    headers = {"Authorization": f"Token {api_key}"}
    pcm_parts: list[bytes] = []
    ttfb_ms: list[float | None] = []

    async with ws_connect(url, additional_headers=headers) as ws:
        for idx, line in enumerate(INTERVIEWER_LINES):
            t0 = time.monotonic()
            first_byte_ms: float | None = None
            await ws.send(json.dumps({"type": "Speak", "text": to_speakable(line)}))
            await ws.send(json.dumps({"type": "Flush"}))
            while True:
                raw_msg = await ws.recv()
                if isinstance(raw_msg, bytes):
                    if first_byte_ms is None:
                        first_byte_ms = round((time.monotonic() - t0) * 1000.0, 1)
                    pcm_parts.append(raw_msg)
                    continue
                parsed = json.loads(raw_msg)
                if parsed.get("type") in ("Flushed", "Cleared"):
                    break
            ttfb_ms.append(first_byte_ms)
            if idx < len(INTERVIEWER_LINES) - 1:
                pcm_parts.append(_silence_gap(sample_rate))
        await ws.send(json.dumps({"type": "Close"}))

    full_pcm = b"".join(pcm_parts)
    _write_wav(out_path, full_pcm, sample_rate)
    dur_s = round(len(full_pcm) / (sample_rate * 2), 2)
    print(
        f"[flux:{voice}:expr={expressivity}] path={out_path} "
        f"ttfb_ms={ttfb_ms} duration_s={dur_s}"
    )


async def run_all() -> None:
    """Render all Aura-2 prosody A/B samples and optional Flux TTS listening samples."""
    settings = get_settings()
    api_key = (
        settings.deepgram_api_key.get_secret_value().strip()
        if settings.deepgram_api_key is not None
        else ""
    )
    voice = settings.tts_voice.strip() if settings.tts_voice is not None else ""
    if not api_key or not voice:
        print("skipped: DEEPGRAM_API_KEY and TTS_VOICE are required")
        return

    base_cfg = DeepgramTtsConfig(
        api_key=api_key,
        voice=voice,
        sample_rate=settings.tts_sample_rate,
        speed=settings.tts_speed,
    )

    # (a) Current behavior: sentence-level flush with configured voice/rate/speed.
    await _speak_lines(
        base_cfg,
        [(line,) for line in INTERVIEWER_LINES],
        OUT_DIR / "prosody_a_current.wav",
        "a_current",
    )

    # (b) One flush per sentence vs split-at-comma two flushes.
    await _speak_lines(
        base_cfg,
        [(whole,) for whole, _ in COMMA_SPLIT_CHUNKS],
        OUT_DIR / "prosody_b_one_flush_sentence.wav",
        "b_one_flush",
    )
    await _speak_lines(
        base_cfg,
        [parts for _, parts in COMMA_SPLIT_CHUNKS],
        OUT_DIR / "prosody_b_two_flush_comma.wav",
        "b_two_flush_comma",
    )

    # (c) Opener variants spoken as their own chunk before each line.
    for slug, opener in OPENER_VARIANTS:
        groups = [(opener, line) if opener else (line,) for line in INTERVIEWER_LINES]
        await _speak_lines(
            base_cfg,
            groups,
            OUT_DIR / f"prosody_c_opener_{slug}.wav",
            f"c_opener_{slug}",
        )

    # (d) Speed variants (Aura-2 valid range 0.7-1.5, step 0.05).
    for speed in SPEED_VARIANTS:
        cfg = DeepgramTtsConfig(
            api_key=api_key,
            voice=voice,
            sample_rate=settings.tts_sample_rate,
            speed=speed,
        )
        slug = str(speed).replace(".", "_")
        await _speak_lines(
            cfg,
            [(line,) for line in INTERVIEWER_LINES],
            OUT_DIR / f"prosody_d_speed_{slug}.wav",
            f"d_speed_{speed}",
        )

    # (e) Sample rate 16000 vs 24000 Hz for streaming linear16.
    for sr in SAMPLE_RATE_VARIANTS:
        cfg = DeepgramTtsConfig(
            api_key=api_key,
            voice=voice,
            sample_rate=sr,
            speed=settings.tts_speed,
        )
        await _speak_lines(
            cfg,
            [(line,) for line in INTERVIEWER_LINES],
            OUT_DIR / f"prosody_e_sr_{sr}.wav",
            f"e_sr_{sr}",
        )

    # (f) Flux TTS A/B samples (listening only; not wired into live loop).
    for flux_voice in FLUX_VOICES:
        for expr in FLUX_EXPRESSIVITY_VALUES:
            out_path = OUT_DIR / f"prosody_f_{flux_voice}_expr_{expr}.wav"
            try:
                await _render_flux_sample(api_key, flux_voice, expr, 16000, out_path)
            except Exception as exc:
                print(f"[flux:{flux_voice}:expr={expr}] ERROR: {type(exc).__name__}")


def main() -> None:
    """CLI entrypoint for Deepgram Aura-2 / Flux prosody A/B sample rendering."""
    asyncio.run(run_all())


if __name__ == "__main__":
    main()
