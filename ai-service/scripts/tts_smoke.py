from __future__ import annotations

import asyncio
import statistics
import sys
import time
import wave
from pathlib import Path

_AI_SERVICE_ROOT = Path(__file__).resolve().parent.parent
if str(_AI_SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(_AI_SERVICE_ROOT))

from app.config import get_settings  # noqa: E402
from app.voice.tts_stream import (  # noqa: E402
    TTS_CHANNELS,
    TTS_SAMPLE_RATE,
    DeepgramTtsConfig,
    DeepgramTtsSession,
)

TEST_SENTENCE = (
    "Okay. How do you make sure the raw body is untouched before you verify the signature?"
)
RUN_COUNT = 10
OUT_PATH = _AI_SERVICE_ROOT / "tmp_audio" / "tts_smoke.wav"


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


def _write_wav(path: Path, pcm: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(TTS_CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(TTS_SAMPLE_RATE)
        wf.writeframes(pcm)


async def run_smoke() -> None:
    """Measure warm-session Deepgram Aura streaming TTS TTFB across N=10 runs."""
    settings = get_settings()
    api_key = (
        settings.deepgram_api_key.get_secret_value().strip()
        if settings.deepgram_api_key is not None
        else ""
    )
    voice = settings.tts_voice.strip() if settings.tts_voice is not None else ""
    if not api_key:
        print("skipped: DEEPGRAM_API_KEY is unset")
        return
    if not voice:
        print("skipped: TTS_VOICE is unset")
        return

    config = DeepgramTtsConfig(api_key=api_key, voice=voice)
    ttfb_ms: list[float] = []
    last_pcm = b""

    async with DeepgramTtsSession(config) as tts:
        print(f"voice: {voice}")
        print(f"connect_ms: {tts.connect_ms}")
        for idx in range(1, RUN_COUNT + 1):
            t0 = time.monotonic()
            first_byte_ms: float | None = None
            buf = bytearray()
            async for frame in tts.speak(TEST_SENTENCE):
                if first_byte_ms is None:
                    first_byte_ms = round((time.monotonic() - t0) * 1000.0, 1)
                buf.extend(frame)
            if first_byte_ms is not None:
                ttfb_ms.append(first_byte_ms)
            last_pcm = bytes(buf)
            dur_s = round(len(last_pcm) / (TTS_SAMPLE_RATE * 2), 2)
            print(f"run[{idx}]: ttfb_ms={first_byte_ms} bytes={len(last_pcm)} duration_s={dur_s}")

    if last_pcm:
        _write_wav(OUT_PATH, last_pcm)
        print(f"saved_wav: {OUT_PATH}")

    if ttfb_ms:
        cold = ttfb_ms[0]
        warm = ttfb_ms[1:] if len(ttfb_ms) > 1 else ttfb_ms
        median = round(statistics.median(warm), 1)
        p90 = round(_percentile(warm, 90.0), 1)
        print(f"cold_ms: {cold}")
        print(f"warm_median_ms: {median} (n={len(warm)})")
        print(f"warm_p90_ms: {p90} (n={len(warm)})")


def main() -> None:
    """CLI entrypoint for Deepgram streaming TTS smoke test."""
    asyncio.run(run_smoke())


if __name__ == "__main__":
    main()
