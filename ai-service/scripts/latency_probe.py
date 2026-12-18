from __future__ import annotations

import asyncio
import json
import statistics
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, SecretStr
from websockets.asyncio.client import ClientConnection
from websockets.asyncio.client import connect as ws_connect

_AI_SERVICE_ROOT = Path(__file__).resolve().parent.parent
if str(_AI_SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(_AI_SERVICE_ROOT))

from app.config import Settings, get_settings  # noqa: E402

NUM_RUNS = 10
TINY_PROMPT = "Reply in five words: what is HTTP?"
MAX_OUTPUT_TOKENS = 30
TTS_SENTENCE = "Hello, let us walk through your project architecture today."
STT_SAMPLE_RATE = 16000
STT_CHANNELS = 1
STT_CHUNK_MS = 20
# 16 kHz * 2 bytes/sample (linear16) * 1 channel * 0.020 s = 640 bytes per 20 ms chunk
STT_CHUNK_BYTES = (STT_SAMPLE_RATE * 2 * STT_CHANNELS * STT_CHUNK_MS) // 1000
REQUEST_TIMEOUT_S = 30.0


@dataclass(frozen=True)
class ProbeResult:
    """Latency measurement summary for one provider stage."""

    provider: str
    stage: str
    status: str
    cold_ms: float | None
    median_ms: float | None
    p90_ms: float | None
    connect_ms: float | None
    setting: str
    detail: str | None = None


def get_secret_value(secret: SecretStr | None) -> str | None:
    """Return non-empty secret string or None when missing."""
    if secret is None:
        return None
    raw = secret.get_secret_value().strip()
    return raw if raw else None


def get_non_empty(value: str | None) -> str | None:
    """Return stripped non-empty string or None."""
    if value is None:
        return None
    stripped = value.strip()
    return stripped if stripped else None


def compute_percentile(values: Sequence[float], q: float) -> float:
    """Compute linear-interpolated percentile in [0.0, 1.0] for non-empty values."""
    if not values:
        raise ValueError("values must not be empty")
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be between 0.0 and 1.0")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = q * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def summarize_runs(
    provider: str,
    stage: str,
    timings_ms: Sequence[float],
    connect_ms: float,
    setting: str,
) -> ProbeResult:
    """Split N runs into cold first run and warm median/P90."""
    if len(timings_ms) < 2:
        raise ValueError("At least 2 runs are required to separate cold and warm runs")
    cold_ms = timings_ms[0]
    warm_runs = timings_ms[1:]
    return ProbeResult(
        provider=provider,
        stage=stage,
        status="ok",
        cold_ms=round(cold_ms, 1),
        median_ms=round(statistics.median(warm_runs), 1),
        p90_ms=round(compute_percentile(warm_runs, 0.90), 1),
        connect_ms=round(connect_ms, 1),
        setting=setting,
    )


def skipped_result(provider: str, stage: str, reason: str, setting: str = "-") -> ProbeResult:
    """Create a skipped ProbeResult without failing the run."""
    return ProbeResult(
        provider=provider,
        stage=stage,
        status="skipped",
        cold_ms=None,
        median_ms=None,
        p90_ms=None,
        connect_ms=None,
        setting=setting,
        detail=reason,
    )


def collect_secrets(settings: Settings) -> list[str]:
    """Collect all configured secret strings for output redaction."""
    candidates = [
        settings.groq_api_key,
        settings.gemini_api_key,
        settings.deepgram_api_key,
        settings.cartesia_api_key,
        settings.mongodb_uri,
        settings.jwt_secret,
        settings.service_token,
    ]
    secrets: list[str] = []
    for item in candidates:
        val = get_secret_value(item)
        if val is not None:
            secrets.append(val)
    return secrets


def redact_secrets(text: str, secrets: Sequence[str]) -> str:
    """Replace any configured secret value in text with [REDACTED]."""
    sanitized = text
    for secret in secrets:
        if secret:
            sanitized = sanitized.replace(secret, "[REDACTED]")
    return sanitized


def _fmt_ms(value: float | None) -> str:
    if value is None:
        return "skipped"
    return f"{value:.1f}"


def format_markdown_table(
    results: Sequence[ProbeResult],
    secrets: Sequence[str] = (),
) -> str:
    """Render probe results as a markdown table with secrets redacted."""
    lines = [
        "| provider | stage | cold ms | median ms | P90 ms | connect ms | setting |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in results:
        if r.status == "ok":
            cold_s = _fmt_ms(r.cold_ms)
            med_s = _fmt_ms(r.median_ms)
            p90_s = _fmt_ms(r.p90_ms)
            conn_s = _fmt_ms(r.connect_ms)
            setting_s = r.setting
        else:
            cold_s = r.status
            med_s = r.status
            p90_s = r.status
            conn_s = r.status
            setting_s = f"{r.setting} ({r.detail})" if r.detail else r.status
        row = (
            f"| {r.provider} | {r.stage} | {cold_s} | {med_s} | "
            f"{p90_s} | {conn_s} | {setting_s} |"
        )
        lines.append(redact_secrets(row, secrets))
    return "\n".join(lines)


def gemini_thinking_config(model: str) -> tuple[dict[str, object] | None, str]:
    """Select Gemini thinkingConfig per official docs for minimizing/disabling thinking."""
    normalized = model.removeprefix("models/")
    if "2.5" in normalized:
        return {"thinkingBudget": 0}, "thinkingBudget=0"
    if normalized.startswith(("gemini-3", "gemini-4")):
        return {"thinkingLevel": "MINIMAL"}, "thinkingLevel=MINIMAL"
    return None, "default (no thinkingConfig)"


class _GroqDelta(BaseModel):
    model_config = ConfigDict(extra="ignore")
    content: str | None = None
    reasoning: str | None = None


class _GroqChoice(BaseModel):
    model_config = ConfigDict(extra="ignore")
    delta: _GroqDelta = _GroqDelta()


class _GroqChunk(BaseModel):
    model_config = ConfigDict(extra="ignore")
    choices: list[_GroqChoice] = []


class _GeminiPart(BaseModel):
    model_config = ConfigDict(extra="ignore")
    text: str | None = None


class _GeminiContent(BaseModel):
    model_config = ConfigDict(extra="ignore")
    parts: list[_GeminiPart] = []


class _GeminiCandidate(BaseModel):
    model_config = ConfigDict(extra="ignore")
    content: _GeminiContent = _GeminiContent()


class _GeminiChunk(BaseModel):
    model_config = ConfigDict(extra="ignore")
    candidates: list[_GeminiCandidate] = []


class _DeepgramAlternative(BaseModel):
    model_config = ConfigDict(extra="ignore")
    transcript: str = ""


class _DeepgramChannel(BaseModel):
    model_config = ConfigDict(extra="ignore")
    alternatives: list[_DeepgramAlternative] = []


class _DeepgramSttMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")
    type: str = ""
    is_final: bool = False
    from_finalize: bool = False
    channel: _DeepgramChannel = _DeepgramChannel()


class _ConnectTimer:
    """Capture TCP+TLS handshake duration from httpcore trace callbacks."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._tcp_start: float | None = None
        self._connect_end: float | None = None

    async def trace(self, event_name: str, _info: dict[str, Any]) -> None:
        now = time.perf_counter()
        if event_name == "connection.connect_tcp.started" and self._tcp_start is None:
            self._tcp_start = now
        elif event_name in ("connection.connect_tcp.complete", "connection.start_tls.complete"):
            self._connect_end = now

    @property
    def connect_ms(self) -> float:
        if self._tcp_start is None or self._connect_end is None:
            return 0.0
        return max(0.0, (self._connect_end - self._tcp_start) * 1000.0)

    @property
    def connect_end(self) -> float | None:
        return self._connect_end


async def probe_groq_live_llm(settings: Settings) -> ProbeResult:
    """Measure Groq live LLM TTFT across N runs.

    Official docs:
    - Chat completions: https://console.groq.com/docs/api-reference#chat-create
    - Reasoning effort: https://console.groq.com/docs/reasoning
    """
    api_key = get_secret_value(settings.groq_api_key)
    model = get_non_empty(settings.live_llm_model)
    if api_key is None or model is None:
        return skipped_result("groq", "live_llm_ttft", "missing GROQ_API_KEY or LIVE_LLM_MODEL")

    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload: dict[str, object] = {
        "model": model,
        "messages": [{"role": "user", "content": TINY_PROMPT}],
        "max_completion_tokens": MAX_OUTPUT_TOKENS,
        "reasoning_effort": "low",
        "stream": True,
    }
    setting_label = f"model={model}, reasoning_effort=low"

    timer = _ConnectTimer()
    timings_ms: list[float] = []
    cold_connect_ms = 0.0

    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_S) as client:
        for idx in range(NUM_RUNS):
            timer.reset()
            t_req_start = time.perf_counter()
            t_first_token: float | None = None
            async with client.stream(
                "POST",
                url,
                headers=headers,
                json=payload,
                extensions={"trace": timer.trace},
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data_str = line[6:].strip()
                    if data_str == "[DONE]":
                        break
                    chunk = _GroqChunk.model_validate_json(data_str)
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta
                    if t_first_token is None and (delta.content or delta.reasoning):
                        t_first_token = time.perf_counter()
            if t_first_token is None:
                raise RuntimeError("Groq stream completed without emitting any token")
            if idx == 0:
                cold_connect_ms = timer.connect_ms
            effective_start = timer.connect_end if timer.connect_end is not None else t_req_start
            timings_ms.append((t_first_token - effective_start) * 1000.0)

    return summarize_runs("groq", "live_llm_ttft", timings_ms, cold_connect_ms, setting_label)


async def probe_gemini_fallback_llm(settings: Settings) -> ProbeResult:
    """Measure Gemini fallback LLM TTFT across N runs.

    Official docs:
    - Stream generate content: https://ai.google.dev/api/generate-content#method:-models.streamgeneratecontent
    - Thinking config: https://ai.google.dev/gemini-api/docs/thinking
    """
    api_key = get_secret_value(settings.gemini_api_key)
    raw_model = get_non_empty(settings.fallback_llm_model)
    if api_key is None or raw_model is None:
        return skipped_result(
            "gemini",
            "fallback_llm_ttft",
            "missing GEMINI_API_KEY or FALLBACK_LLM_MODEL",
        )

    model = raw_model.removeprefix("models/")
    thinking_cfg, thinking_label = gemini_thinking_config(model)
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent"
    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
    }
    generation_config: dict[str, object] = {"maxOutputTokens": MAX_OUTPUT_TOKENS}
    if thinking_cfg is not None:
        generation_config["thinkingConfig"] = thinking_cfg

    payload: dict[str, object] = {
        "contents": [{"parts": [{"text": TINY_PROMPT}]}],
        "generationConfig": generation_config,
    }
    setting_label = f"model={model}, {thinking_label}"

    timer = _ConnectTimer()
    timings_ms: list[float] = []
    cold_connect_ms = 0.0

    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_S) as client:
        for idx in range(NUM_RUNS):
            timer.reset()
            t_req_start = time.perf_counter()
            t_first_token: float | None = None
            async with client.stream(
                "POST",
                url,
                params={"alt": "sse"},
                headers=headers,
                json=payload,
                extensions={"trace": timer.trace},
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data_str = line[6:].strip()
                    if not data_str:
                        continue
                    chunk = _GeminiChunk.model_validate_json(data_str)
                    if not chunk.candidates:
                        continue
                    for part in chunk.candidates[0].content.parts:
                        if part.text and t_first_token is None:
                            t_first_token = time.perf_counter()
                            break
            if t_first_token is None:
                raise RuntimeError("Gemini SSE stream completed without emitting any text token")
            if idx == 0:
                cold_connect_ms = timer.connect_ms
            effective_start = timer.connect_end if timer.connect_end is not None else t_req_start
            timings_ms.append((t_first_token - effective_start) * 1000.0)

    return summarize_runs("gemini", "fallback_llm_ttft", timings_ms, cold_connect_ms, setting_label)


async def probe_deepgram_tts(settings: Settings) -> tuple[ProbeResult, bytes | None]:
    """Measure Deepgram TTS time to first PCM byte across N runs and return synthesized PCM.

    Official docs:
    - Speak REST API: https://developers.deepgram.com/reference/text-to-speech/speak-request
    """
    api_key = get_secret_value(settings.deepgram_api_key)
    if api_key is None:
        return skipped_result("deepgram", "tts_ttfb", "missing DEEPGRAM_API_KEY"), None

    url = "https://api.deepgram.com/v1/speak"
    params = {
        "encoding": "linear16",
        "sample_rate": str(STT_SAMPLE_RATE),
        "container": "none",
    }
    headers = {
        "Authorization": f"Token {api_key}",
        "Content-Type": "application/json",
    }
    payload = {"text": TTS_SENTENCE}
    setting_label = f"encoding=linear16, sample_rate={STT_SAMPLE_RATE}, container=none"

    timer = _ConnectTimer()
    timings_ms: list[float] = []
    cold_connect_ms = 0.0
    captured_pcm = bytearray()

    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_S) as client:
        for idx in range(NUM_RUNS):
            timer.reset()
            t_req_start = time.perf_counter()
            t_first_byte: float | None = None
            run_bytes = bytearray()
            async with client.stream(
                "POST",
                url,
                params=params,
                headers=headers,
                json=payload,
                extensions={"trace": timer.trace},
            ) as resp:
                resp.raise_for_status()
                async for chunk in resp.aiter_bytes():
                    if not chunk:
                        continue
                    if t_first_byte is None:
                        t_first_byte = time.perf_counter()
                    if idx == 0:
                        run_bytes.extend(chunk)
            if t_first_byte is None:
                raise RuntimeError("Deepgram TTS returned empty audio stream")
            if idx == 0:
                cold_connect_ms = timer.connect_ms
                captured_pcm = run_bytes
            effective_start = timer.connect_end if timer.connect_end is not None else t_req_start
            timings_ms.append((t_first_byte - effective_start) * 1000.0)

    result = summarize_runs("deepgram", "tts_ttfb", timings_ms, cold_connect_ms, setting_label)
    return result, bytes(captured_pcm)


async def _drain_until_stop(ws: ClientConnection, stop_event: asyncio.Event) -> None:
    while not stop_event.is_set():
        try:
            await asyncio.wait_for(ws.recv(), timeout=0.01)
        except TimeoutError:
            continue


async def probe_deepgram_stt(settings: Settings, pcm_audio: bytes | None) -> ProbeResult:
    """Measure Deepgram streaming STT final-transcript latency over WebSocket across N runs.

    Official docs:
    - Live streaming WebSocket: https://developers.deepgram.com/reference/speech-to-text/listen-streaming
    """
    api_key = get_secret_value(settings.deepgram_api_key)
    if api_key is None:
        return skipped_result("deepgram", "stt_final", "missing DEEPGRAM_API_KEY")
    if not pcm_audio:
        return skipped_result("deepgram", "stt_final", "no PCM audio available from TTS")

    ws_url = (
        "wss://api.deepgram.com/v1/listen"
        f"?encoding=linear16&sample_rate={STT_SAMPLE_RATE}"
        f"&channels={STT_CHANNELS}&interim_results=true"
    )
    headers = {"Authorization": f"Token {api_key}"}
    setting_label = (
        f"encoding=linear16, sample_rate={STT_SAMPLE_RATE}, "
        f"channels={STT_CHANNELS}, chunk={STT_CHUNK_MS}ms"
    )

    chunks = [
        pcm_audio[i : i + STT_CHUNK_BYTES] for i in range(0, len(pcm_audio), STT_CHUNK_BYTES)
    ]
    timings_ms: list[float] = []

    t_ws_start = time.perf_counter()
    async with ws_connect(ws_url, additional_headers=headers) as ws:
        ws_connect_ms = (time.perf_counter() - t_ws_start) * 1000.0

        for _ in range(NUM_RUNS):
            stop_drain = asyncio.Event()
            drain_task = asyncio.create_task(_drain_until_stop(ws, stop_drain))
            try:
                for chunk in chunks:
                    await ws.send(chunk)
                    await asyncio.sleep(STT_CHUNK_MS / 1000.0)
            finally:
                stop_drain.set()
                await drain_task

            t_last_chunk = time.perf_counter()
            await ws.send(json.dumps({"type": "Finalize"}))

            while True:
                raw_msg = await asyncio.wait_for(ws.recv(), timeout=REQUEST_TIMEOUT_S)
                if isinstance(raw_msg, bytes):
                    continue
                msg = _DeepgramSttMessage.model_validate_json(raw_msg)
                if msg.type != "Results":
                    continue
                if msg.from_finalize:
                    t_final = time.perf_counter()
                    break

            timings_ms.append((t_final - t_last_chunk) * 1000.0)

        await ws.send(json.dumps({"type": "CloseStream"}))

    return summarize_runs("deepgram", "stt_final", timings_ms, ws_connect_ms, setting_label)


async def run_all_probes(settings: Settings) -> list[ProbeResult]:
    """Run all provider probes sequentially and isolate failures cleanly."""
    secrets = collect_secrets(settings)
    results: list[ProbeResult] = []

    for provider, stage, coro in (
        ("groq", "live_llm_ttft", probe_groq_live_llm(settings)),
        ("gemini", "fallback_llm_ttft", probe_gemini_fallback_llm(settings)),
    ):
        try:
            results.append(await coro)
        except Exception as exc:
            err_text = redact_secrets(f"{type(exc).__name__}: {exc}", secrets)
            results.append(skipped_result(provider, stage, f"error: {err_text}"))

    pcm_audio: bytes | None = None
    try:
        tts_res, pcm_audio = await probe_deepgram_tts(settings)
        results.append(tts_res)
    except Exception as exc:
        err_text = redact_secrets(f"{type(exc).__name__}: {exc}", secrets)
        results.append(skipped_result("deepgram", "tts_ttfb", f"error: {err_text}"))

    try:
        results.append(await probe_deepgram_stt(settings, pcm_audio))
    except Exception as exc:
        err_text = redact_secrets(f"{type(exc).__name__}: {exc}", secrets)
        results.append(skipped_result("deepgram", "stt_final", f"error: {err_text}"))

    return results


def write_probe_results(
    results: Sequence[ProbeResult],
    output_dir: Path,
    secrets: Sequence[str] = (),
    now: datetime | None = None,
) -> Path:
    """Write probe results JSON (with secrets redacted) into output_dir/<timestamp>.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    out_path = output_dir / f"{ts}.json"
    payload = {
        "timestamp_utc": ts,
        "num_runs": NUM_RUNS,
        "results": [asdict(r) for r in results],
    }
    serialized = redact_secrets(json.dumps(payload, indent=2), secrets)
    out_path.write_text(serialized + "\n", encoding="utf-8")
    return out_path


def main() -> None:
    """Run provider latency probe and print markdown summary table."""
    settings = get_settings()
    secrets = collect_secrets(settings)
    results = asyncio.run(run_all_probes(settings))
    table = format_markdown_table(results, secrets)
    print(table)
    out_path = write_probe_results(
        results,
        _AI_SERVICE_ROOT / "probe_results",
        secrets=secrets,
    )
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
