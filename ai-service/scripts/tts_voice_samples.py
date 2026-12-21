from __future__ import annotations

import argparse
import asyncio
import sys
import time
import wave
from pathlib import Path

_AI_SERVICE_ROOT = Path(__file__).resolve().parent.parent
if str(_AI_SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(_AI_SERVICE_ROOT))

from app.config import get_settings  # noqa: E402
from app.voice.speakable import to_speakable  # noqa: E402
from app.voice.tts_stream import (  # noqa: E402
    TTS_CHANNELS,
    TTS_SAMPLE_RATE,
    DeepgramTtsConfig,
    DeepgramTtsSession,
)

DEFAULT_VOICES = (
    "aura-2-thalia-en",
    "aura-2-orion-en",
    "aura-2-helena-en",
    "aura-2-mars-en",
    "aura-2-neptune-en",
    "aura-2-draco-en",
)
SAMPLE_SENTENCES = (
    "Okay. How do you make sure the raw body is untouched before you verify the signature?",
    "Hold on. What happens to the HMAC if the middleware parses the JSON first?",
)
SILENCE_GAP_BYTES = int(TTS_SAMPLE_RATE * 2 * TTS_CHANNELS * 0.4)
OUT_DIR = _AI_SERVICE_ROOT / "tmp_audio"


def _write_wav(path: Path, pcm: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(TTS_CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(TTS_SAMPLE_RATE)
        wf.writeframes(pcm)


async def render_samples(voices: list[str]) -> None:
    """Render two fixed interview sentences for each Deepgram Aura-2 voice ID."""
    settings = get_settings()
    api_key = (
        settings.deepgram_api_key.get_secret_value().strip()
        if settings.deepgram_api_key is not None
        else ""
    )
    if not api_key:
        print("skipped: DEEPGRAM_API_KEY is unset")
        return

    for voice in voices:
        config = DeepgramTtsConfig(api_key=api_key, voice=voice)
        pcm_parts: list[bytes] = []
        ttfb_list: list[float | None] = []
        try:
            async with DeepgramTtsSession(config) as tts:
                for idx, sentence in enumerate(SAMPLE_SENTENCES):
                    t0 = time.monotonic()
                    first_byte_ms: float | None = None
                    buf = bytearray()
                    async for frame in tts.speak(to_speakable(sentence)):
                        if first_byte_ms is None:
                            first_byte_ms = round((time.monotonic() - t0) * 1000.0, 1)
                        buf.extend(frame)
                    ttfb_list.append(first_byte_ms)
                    pcm_parts.append(bytes(buf))
                    if idx == 0:
                        pcm_parts.append(b"\x00" * SILENCE_GAP_BYTES)
        except Exception as exc:
            print(f"voice={voice} ERROR: {type(exc).__name__}")
            continue

        full_pcm = b"".join(pcm_parts)
        out_path = OUT_DIR / f"{voice}.wav"
        _write_wav(out_path, full_pcm)
        dur_s = round(len(full_pcm) / (TTS_SAMPLE_RATE * 2), 2)
        print(
            f"voice={voice} path={out_path} ttfb_ms={ttfb_list} "
            f"bytes={len(full_pcm)} duration_s={dur_s}"
        )


def main() -> None:
    """CLI entrypoint for generating Deepgram Aura-2 voice samples."""
    parser = argparse.ArgumentParser(description="Generate Deepgram Aura-2 voice samples.")
    parser.add_argument(
        "--voices",
        type=str,
        default=",".join(DEFAULT_VOICES),
        help="Comma-separated Deepgram Aura-2 voice IDs.",
    )
    args = parser.parse_args()
    voices = [v.strip() for v in str(args.voices).split(",") if v.strip()]
    asyncio.run(render_samples(voices))


if __name__ == "__main__":
    main()
