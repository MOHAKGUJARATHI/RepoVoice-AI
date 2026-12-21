from __future__ import annotations

import argparse
import asyncio
import statistics
import sys
import time
import wave
from pathlib import Path
from typing import Literal

_AI_SERVICE_ROOT = Path(__file__).resolve().parent.parent
if str(_AI_SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(_AI_SERVICE_ROOT))

from app.config import get_settings  # noqa: E402
from app.voice.tts_base import TTS_CHANNELS, TtsSession  # noqa: E402
from app.voice.tts_flux import DeepgramFluxTtsConfig, DeepgramFluxTtsSession  # noqa: E402
from app.voice.tts_stream import DeepgramTtsConfig, DeepgramTtsSession  # noqa: E402

TEST_SENTENCE = (
    "Okay. How do you make sure the raw body is untouched before you verify the signature?"
)
RUN_COUNT = 20
OUT_DIR = _AI_SERVICE_ROOT / "tmp_audio"


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


def _write_wav(path: Path, pcm: bytes, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(TTS_CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)


def _build_session(
    engine: Literal["aura", "flux"],
    api_key: str,
    voice: str,
    sample_rate: int,
    speed: float | None,
) -> TtsSession:
    if engine == "flux":
        return DeepgramFluxTtsSession(
            DeepgramFluxTtsConfig(
                api_key=api_key,
                voice=voice,
                sample_rate=sample_rate,
                speed=speed,
            )
        )
    return DeepgramTtsSession(
        DeepgramTtsConfig(
            api_key=api_key,
            voice=voice,
            sample_rate=sample_rate,
            speed=speed,
        )
    )


async def run_smoke(
    *,
    engine: Literal["aura", "flux"] | None = None,
    voice_override: str | None = None,
    runs: int = RUN_COUNT,
) -> None:
    """Measure persistent-session Deepgram Aura or Flux TTS TTFB across N warm runs."""
    settings = get_settings()
    api_key = (
        settings.deepgram_api_key.get_secret_value().strip()
        if settings.deepgram_api_key is not None
        else ""
    )
    if not api_key:
        print("skipped: DEEPGRAM_API_KEY is unset")
        return

    chosen_engine: Literal["aura", "flux"] = engine or settings.tts_engine
    chosen_voice = (voice_override or settings.tts_voice or "").strip()
    if not chosen_voice:
        print("skipped: TTS_VOICE is unset (or pass --voice)")
        return

    expected_prefix = "flux-" if chosen_engine == "flux" else "aura-"
    if not chosen_voice.startswith(expected_prefix):
        raise ValueError(
            f"Voice '{chosen_voice}' does not match engine '{chosen_engine}' "
            f"(expected prefix '{expected_prefix}')"
        )

    tts = _build_session(
        chosen_engine,
        api_key=api_key,
        voice=chosen_voice,
        sample_rate=settings.tts_sample_rate,
        speed=settings.tts_speed,
    )
    ttfb_ms: list[float] = []
    no_audio_runs = 0
    last_pcm = b""

    try:
        await tts.connect()
        print(f"engine: {chosen_engine}")
        print(f"voice: {chosen_voice}")
        print(f"sample_rate: {tts.sample_rate}")
        print(f"connect_ms: {tts.connect_ms}")
        for idx in range(1, runs + 1):
            t0 = time.monotonic()
            first_byte_ms: float | None = None
            buf = bytearray()
            async for frame in tts.speak(TEST_SENTENCE):
                if first_byte_ms is None:
                    first_byte_ms = round((time.monotonic() - t0) * 1000.0, 1)
                buf.extend(frame)
            if not buf:
                no_audio_runs += 1
            elif first_byte_ms is not None:
                ttfb_ms.append(first_byte_ms)
            last_pcm = bytes(buf) if buf else last_pcm
            dur_s = round(len(buf) / (tts.sample_rate * 2), 2)
            print(f"run[{idx}]: ttfb_ms={first_byte_ms} bytes={len(buf)} duration_s={dur_s}")
    finally:
        await tts.close()

    out_path = OUT_DIR / f"tts_smoke_{chosen_engine}.wav"
    if last_pcm:
        _write_wav(out_path, last_pcm, tts.sample_rate)
        print(f"saved_wav: {out_path}")

    print(f"no_audio_runs: {no_audio_runs}/{runs}")
    if ttfb_ms:
        cold = ttfb_ms[0]
        warm = ttfb_ms[1:] if len(ttfb_ms) > 1 else ttfb_ms
        median = round(statistics.median(warm), 1)
        p90 = round(_percentile(warm, 90.0), 1)
        print(f"cold_ms: {cold}")
        print(f"warm_median_ms: {median} (n={len(warm)})")
        print(f"warm_p90_ms: {p90} (n={len(warm)})")


def main() -> None:
    """CLI entrypoint for Deepgram Aura/Flux streaming TTS smoke test."""
    parser = argparse.ArgumentParser(description="Streaming TTS smoke test (Aura or Flux)")
    parser.add_argument(
        "--engine",
        choices=("aura", "flux"),
        default=None,
        help="TTS engine to test (defaults to TTS_ENGINE from env).",
    )
    parser.add_argument(
        "--voice",
        type=str,
        default=None,
        help="Voice model ID (defaults to TTS_VOICE from env).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=RUN_COUNT,
        help="Number of sequential runs on the persistent session (default: 20).",
    )
    args = parser.parse_args()
    asyncio.run(
        run_smoke(
            engine=args.engine,
            voice_override=args.voice,
            runs=int(args.runs),
        )
    )


if __name__ == "__main__":
    main()
