"""Local STT evaluation harness comparing Deepgram Nova-3 variants on WAV clips.

Official docs:
- Live streaming: https://developers.deepgram.com/reference/speech-to-text/listen-streaming
- Pre-recorded REST: https://developers.deepgram.com/reference/speech-to-text/listen-pre-recorded
- Keyterm Prompting: https://developers.deepgram.com/docs/keyterm
- Smart Format: https://developers.deepgram.com/docs/smart-format
- Models & languages: https://developers.deepgram.com/docs/models-languages-overview
- Finalize: https://developers.deepgram.com/docs/finalize
"""

from __future__ import annotations

import argparse
import asyncio
import difflib
import json
import re
import statistics
import sys
import time
import wave
from collections import defaultdict
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx
from pydantic import BaseModel, ConfigDict

_AI_SERVICE_ROOT = Path(__file__).resolve().parent.parent
if str(_AI_SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(_AI_SERVICE_ROOT))

from app.config import get_settings  # noqa: E402
from app.voice.sample_node import SAMPLE_WEBHOOK_NODE  # noqa: E402
from app.voice.stt_stream import (  # noqa: E402
    STT_CHANNELS,
    STT_SAMPLE_RATE,
    DeepgramSttConfig,
    DeepgramSttSession,
    InterimTranscript,
    SttSessionProtocol,
    UtteranceComplete,
    build_deepgram_listen_url,
)
from app.voice.stt_vocab import (  # noqa: E402
    BASE_TECH_TERMS,
    build_keyterms,
    extract_node_keyterms,
)
from app.voice.transcript_normalize import normalize_tech_transcript  # noqa: E402
from app.voice.tts_stream import DeepgramTtsConfig, DeepgramTtsSession  # noqa: E402

FRAME_DURATION_S = 0.020
FRAME_BYTES = int(STT_SAMPLE_RATE * FRAME_DURATION_S) * 2  # 640 bytes (320 s16le samples)
TRAILING_SILENCE_MS = 300
TRAILING_SILENCE_FRAMES = TRAILING_SILENCE_MS // 20  # 15 frames
FINALIZE_WAIT_SECONDS = 2.0
DEEPGRAM_REST_URL = "https://api.deepgram.com/v1/listen"
OUT_DIR = _AI_SERVICE_ROOT / "tmp_audio"
SYNTHETIC_DIR = OUT_DIR / "synthetic_clips"

_CLIP_NAME_RE = re.compile(r"^clip_(\d{1,3})(?:__([A-Za-z0-9_-]+))?\.wav$", re.IGNORECASE)
_PUNCT_RE = re.compile(r"[^\w\s]")

# Must match client/src/voice/wav.ts REFERENCE_SENTENCES order.
DEFAULT_REFERENCE_SENTENCES: tuple[str, ...] = (
    "I parsed the body with express dot JSON before verifying the raw payload.",
    "We compute an HMAC SHA-256 signature over the exact request bytes.",
    "Our auth service issues a short-lived JWT alongside a rotating refresh token.",
    "The dashboard runs a MongoDB aggregation pipeline to group orders by status.",
    "We cache session metadata in Redis with a five-minute TTL to reduce load.",
    "The React useEffect dependency array caused an infinite refetch loop on mount.",
    "We start the API, database, and worker together using Docker Compose locally.",
    "FastAPI dependency injection validates the service token before executing the route handler.",
    "Using async await keeps the Node.js event loop responsive during I/O calls.",
    "We restrict CORS origins in Express middleware to block unauthorized browser requests.",
    "Redis-backed rate limiting protects our login endpoint from brute force traffic spikes.",
    "Idempotent webhooks store each event ID so duplicate deliveries never charge twice.",
)


@dataclass(frozen=True)
class EvalVariant:
    """Single STT configuration variant evaluated across all clips."""

    code: str
    label: str
    language: str
    use_keyterms: bool
    smart_format: bool
    keyterms: tuple[str, ...] = ()


@dataclass(frozen=True)
class ClipInfo:
    """Metadata for one local evaluation WAV clip."""

    path: Path
    clip_index: int
    audio_suffix: str
    reference: str


@dataclass(frozen=True)
class ClipResult:
    """Single clip evaluation outcome for one variant."""

    variant: str
    clip: str
    clip_index: int
    audio_suffix: str
    reference: str
    hypothesis: str
    wer: float
    edit_distance: int
    ref_words: int
    term_hits: int
    term_total: int
    stt_ms: float | None
    interim_count: int = 0
    no_transcript: bool = False
    diagnostic: str | None = None
    error: str | None = None
    rest_hypothesis: str | None = None
    rest_wer: float | None = None
    rest_edit_distance: int | None = None
    rest_error: str | None = None


def build_eval_variants(
    keyterms: Sequence[str],
    selected: Sequence[str] | None = None,
) -> list[EvalVariant]:
    """Build the A-E evaluation variant matrix per T2.5b spec."""
    kt = tuple(keyterms)
    all_variants = [
        EvalVariant("A", "en-US plain", "en-US", False, False, ()),
        EvalVariant("B", "en-IN plain", "en-IN", False, False, ()),
        EvalVariant("C", "en-US + keyterms", "en-US", True, False, kt),
        EvalVariant("D", "en-IN + keyterms", "en-IN", True, False, kt),
        EvalVariant("E", "en-IN + keyterms + smart_format", "en-IN", True, True, kt),
    ]
    if not selected:
        return all_variants
    wanted = {code.strip().upper() for code in selected if code.strip()}
    if "ALL" in wanted:
        return all_variants
    return [variant for variant in all_variants if variant.code in wanted]


def describe_variant_query(
    variant: EvalVariant,
    model: str,
    endpointing_ms: int = 300,
    utterance_end_ms: int = 1000,
) -> str:
    """Format the exact WS query params for a variant (never includes API key)."""
    cfg = DeepgramSttConfig(
        api_key="redacted",
        model=model,
        language=variant.language,
        endpointing_ms=endpointing_ms,
        utterance_end_ms=utterance_end_ms,
        keyterms=variant.keyterms,
        smart_format=variant.smart_format,
    )
    qs = parse_qs(urlsplit(build_deepgram_listen_url(cfg)).query)
    lang_val = qs.get("language", ["unset"])[0]
    model_val = qs.get("model", ["unset"])[0]
    smart_val = qs.get("smart_format", ["unset"])[0]
    keyterm_count = len(qs.get("keyterm", []))
    return (
        f"model={model_val} language={lang_val} smart_format={smart_val} "
        f"keyterm_count={keyterm_count}"
    )


def build_rest_listen_params(
    model: str,
    variant: EvalVariant,
) -> list[tuple[str, str]]:
    """Build Deepgram pre-recorded REST query params matching the streaming variant.

    Official docs: https://developers.deepgram.com/reference/speech-to-text/listen-pre-recorded
    """
    params: list[tuple[str, str]] = [
        ("model", model),
        ("language", variant.language),
        ("punctuate", "true"),
        ("filler_words", "true"),
    ]
    if variant.smart_format:
        params.append(("smart_format", "true"))
    for term in variant.keyterms:
        cleaned = term.strip()
        if cleaned:
            params.append(("keyterm", cleaned))
    return params


def parse_clip_filename(name: str) -> tuple[int, str] | None:
    """Parse clip_NN__<suffix>.wav into (1-based index, audio settings suffix)."""
    match = _CLIP_NAME_RE.match(name)
    if match is None:
        return None
    index = int(match.group(1))
    suffix = match.group(2) or "default"
    return index, suffix


def read_wav_pcm16(path: Path) -> bytes:
    """Read raw 16 kHz mono 16-bit PCM frames from a WAV file using stdlib wave."""
    with wave.open(str(path), "rb") as wf:
        if wf.getnchannels() != STT_CHANNELS:
            raise ValueError(
                f"{path.name}: expected mono ({STT_CHANNELS} ch), got {wf.getnchannels()}"
            )
        if wf.getsampwidth() != 2:
            raise ValueError(f"{path.name}: expected 16-bit PCM, got {wf.getsampwidth() * 8}-bit")
        if wf.getframerate() != STT_SAMPLE_RATE:
            raise ValueError(
                f"{path.name}: expected {STT_SAMPLE_RATE} Hz, got {wf.getframerate()} Hz"
            )
        return wf.readframes(wf.getnframes())


def write_wav_pcm16(path: Path, pcm: bytes, sample_rate: int = STT_SAMPLE_RATE) -> None:
    """Write raw 16 kHz mono 16-bit PCM frames to a WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(STT_CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)


def tokenize_for_eval(text: str) -> list[str]:
    """Normalize tech terms, lowercase, strip punctuation, and split into words."""
    normalized = normalize_tech_transcript(text)
    lowered = normalized.lower()
    stripped = _PUNCT_RE.sub("", lowered)
    return [tok for tok in stripped.split() if tok]


def levenshtein_distance(ref_words: Sequence[str], hyp_words: Sequence[str]) -> int:
    """Compute word-level Levenshtein edit distance."""
    m = len(ref_words)
    n = len(hyp_words)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    curr = [0] * (n + 1)
    for i in range(1, m + 1):
        curr[0] = i
        r_word = ref_words[i - 1]
        for j in range(1, n + 1):
            cost = 0 if r_word == hyp_words[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,  # deletion
                curr[j - 1] + 1,  # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev, curr = curr, prev
    return prev[n]


def compute_wer(reference: str, hypothesis: str) -> tuple[float, int, int]:
    """Return (WER, edit_distance, ref_word_count) after normalization and tokenization."""
    ref_words = tokenize_for_eval(reference)
    hyp_words = tokenize_for_eval(hypothesis)
    dist = levenshtein_distance(ref_words, hyp_words)
    if not ref_words:
        return (0.0 if not hyp_words else 1.0), dist, 0
    return dist / len(ref_words), dist, len(ref_words)


def _term_in_text(term_norm: str, text_norm: str) -> bool:
    pattern = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(term_norm)}(?![A-Za-z0-9_])", re.IGNORECASE)
    return pattern.search(text_norm) is not None


def compute_term_hit_rate(
    reference: str,
    hypothesis: str,
    terms: Sequence[str] = BASE_TECH_TERMS,
) -> tuple[int, int]:
    """Return (hits, total_terms_in_ref) across BASE_TECH_TERMS after normalization."""
    ref_norm = normalize_tech_transcript(reference).lower()
    hyp_norm = normalize_tech_transcript(hypothesis).lower()
    total = 0
    hits = 0
    seen: set[str] = set()
    for raw_term in terms:
        term_norm = normalize_tech_transcript(raw_term).lower()
        if not term_norm or term_norm in seen:
            continue
        seen.add(term_norm)
        if _term_in_text(term_norm, ref_norm):
            total += 1
            if _term_in_text(term_norm, hyp_norm):
                hits += 1
    return hits, total


def format_word_diff(reference: str, hypothesis: str) -> str:
    """Format a compact REF vs HYP word-level diff string."""
    ref_words = tokenize_for_eval(reference)
    hyp_words = tokenize_for_eval(hypothesis)
    matcher = difflib.SequenceMatcher(a=ref_words, b=hyp_words)
    parts: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            parts.extend(ref_words[i1:i2])
        elif tag == "replace":
            parts.append(f"[-{' '.join(ref_words[i1:i2])}-][+{' '.join(hyp_words[j1:j2])}+]")
        elif tag == "delete":
            parts.append(f"[-{' '.join(ref_words[i1:i2])}-]")
        elif tag == "insert":
            parts.append(f"[+{' '.join(hyp_words[j1:j2])}+]")
    return " ".join(parts)


def load_clips(clip_dir: Path) -> list[ClipInfo]:
    """Load WAV clips and reference.txt from clip_dir."""
    ref_file = clip_dir / "reference.txt"
    if not ref_file.exists():
        raise FileNotFoundError(f"Missing reference.txt in {clip_dir}")
    references = [
        line.strip()
        for line in ref_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    clips: list[ClipInfo] = []
    for wav_path in sorted(clip_dir.glob("*.wav")):
        parsed = parse_clip_filename(wav_path.name)
        if parsed is None:
            continue
        clip_index, audio_suffix = parsed
        if clip_index < 1 or clip_index > len(references):
            raise ValueError(
                f"{wav_path.name}: index {clip_index} out of range for reference.txt "
                f"({len(references)} lines)"
            )
        clips.append(
            ClipInfo(
                path=wav_path,
                clip_index=clip_index,
                audio_suffix=audio_suffix,
                reference=references[clip_index - 1],
            )
        )
    if not clips:
        raise ValueError(f"No matching clip_NN__*.wav files found in {clip_dir}")
    return clips


async def _generate_synthetic_clips(count: int, api_key: str, voice: str) -> Path:
    """Synthesize N pipeline-check clips using Deepgram Aura TTS into tmp_audio/synthetic_clips."""
    SYNTHETIC_DIR.mkdir(parents=True, exist_ok=True)
    for old_wav in SYNTHETIC_DIR.glob("*.wav"):
        old_wav.unlink()

    selected = DEFAULT_REFERENCE_SENTENCES[: max(1, min(count, len(DEFAULT_REFERENCE_SENTENCES)))]
    ref_path = SYNTHETIC_DIR / "reference.txt"
    ref_path.write_text("\n".join(selected) + "\n", encoding="utf-8")

    tts = DeepgramTtsSession(
        DeepgramTtsConfig(
            api_key=api_key,
            voice=voice,
            sample_rate=STT_SAMPLE_RATE,
        )
    )
    await tts.connect()
    try:
        for idx, sentence in enumerate(selected, start=1):
            buf = bytearray()
            async for frame in tts.speak(sentence):
                buf.extend(frame)
            out_wav = SYNTHETIC_DIR / f"clip_{idx:02d}__synthetic.wav"
            write_wav_pcm16(out_wav, bytes(buf), STT_SAMPLE_RATE)
    finally:
        await tts.close()
    return SYNTHETIC_DIR


class _RestAlternative(BaseModel):
    model_config = ConfigDict(extra="ignore")
    transcript: str = ""


class _RestChannel(BaseModel):
    model_config = ConfigDict(extra="ignore")
    alternatives: list[_RestAlternative] = []


class _RestResults(BaseModel):
    model_config = ConfigDict(extra="ignore")
    channels: list[_RestChannel] = []


class _RestResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")
    results: _RestResults = _RestResults()


async def _eval_clip_rest(
    client: httpx.AsyncClient,
    clip: ClipInfo,
    variant: EvalVariant,
    api_key: str,
    model: str,
) -> tuple[str, float, int, str | None]:
    """Call Deepgram pre-recorded REST endpoint with matching variant params.

    Official docs: https://developers.deepgram.com/reference/speech-to-text/listen-pre-recorded
    """
    params = build_rest_listen_params(model, variant)
    rest_url = f"{DEEPGRAM_REST_URL}?{urlencode(params)}"
    try:
        resp = await client.post(
            rest_url,
            headers={
                "Authorization": f"Token {api_key}",
                "Content-Type": "audio/wav",
            },
            content=clip.path.read_bytes(),
        )
        if resp.status_code != 200:
            return "", 1.0, len(tokenize_for_eval(clip.reference)), f"http_{resp.status_code}"
        parsed = _RestResponse.model_validate_json(resp.text)
        transcript = ""
        if parsed.results.channels and parsed.results.channels[0].alternatives:
            transcript = parsed.results.channels[0].alternatives[0].transcript.strip()
        wer, dist, _ = compute_wer(clip.reference, transcript)
        return transcript, round(wer, 4), dist, None
    except Exception as exc:
        return "", 1.0, len(tokenize_for_eval(clip.reference)), type(exc).__name__


async def eval_single_clip(
    clip: ClipInfo,
    pcm: bytes,
    variant: EvalVariant,
    api_key: str,
    model: str,
    endpointing_ms: int,
    utterance_end_ms: int,
    speed: float,
    *,
    session_factory: Callable[[DeepgramSttConfig], SttSessionProtocol] | None = None,
    finalize_wait_s: float = FINALIZE_WAIT_SECONDS,
    rest_client: httpx.AsyncClient | None = None,
) -> ClipResult:
    cfg = DeepgramSttConfig(
        api_key=api_key,
        model=model,
        language=variant.language,
        endpointing_ms=endpointing_ms,
        utterance_end_ms=utterance_end_ms,
        keyterms=variant.keyterms,
        smart_format=variant.smart_format,
    )
    factory = session_factory or DeepgramSttSession
    utterances: list[str] = []
    interim_count = 0
    finalize_ts: float | None = None
    final_ts: float | None = None
    finalize_done = asyncio.Event()
    err_code: str | None = None
    pace_s = FRAME_DURATION_S / speed if speed > 0 else 0.0
    silence_frame = b"\x00" * FRAME_BYTES

    try:
        async with factory(cfg) as session:

            async def _reader() -> None:
                nonlocal final_ts, err_code, interim_count
                async for event in session.events():
                    if isinstance(event, InterimTranscript):
                        interim_count += 1
                    elif isinstance(event, UtteranceComplete):
                        utterances.append(event.text)
                        final_ts = time.monotonic()
                        if event.source == "finalize":
                            finalize_done.set()
                    else:
                        if event.code != "connection_closed":
                            err_code = event.code
                        finalize_done.set()
                        break

            reader_task = asyncio.create_task(_reader())
            try:
                for offset in range(0, len(pcm), FRAME_BYTES):
                    chunk = pcm[offset : offset + FRAME_BYTES]
                    if len(chunk) < FRAME_BYTES:
                        chunk = chunk + b"\x00" * (FRAME_BYTES - len(chunk))
                    await session.send_audio(chunk)
                    if pace_s > 0:
                        await asyncio.sleep(pace_s)

                finalize_ts = time.monotonic()
                await session.finalize()

                for _ in range(TRAILING_SILENCE_FRAMES):
                    await session.send_audio(silence_frame)
                    if pace_s > 0:
                        await asyncio.sleep(pace_s)

                # Always wait for the Finalize utterance (not just any earlier speech_final).
                with suppress(TimeoutError):
                    await asyncio.wait_for(finalize_done.wait(), timeout=finalize_wait_s)
            finally:
                reader_task.cancel()
                with suppress(asyncio.CancelledError):
                    await reader_task
    except Exception as exc:
        err_code = type(exc).__name__

    hyp = " ".join(part.strip() for part in utterances if part.strip())
    no_transcript = hyp == ""
    diagnostic: str | None = None
    if no_transcript:
        if err_code is not None:
            diagnostic = f"error:{err_code}"
        elif interim_count > 0:
            diagnostic = "interims_only_empty_final"
        else:
            diagnostic = "no_events"

    wer, dist, ref_words = compute_wer(clip.reference, hyp)
    term_hits, term_total = compute_term_hit_rate(clip.reference, hyp)
    stt_ms: float | None = None
    if finalize_ts is not None and final_ts is not None:
        stt_ms = float(round((final_ts - finalize_ts) * 1000.0, 1))

    rest_hyp: str | None = None
    rest_wer: float | None = None
    rest_dist: int | None = None
    rest_err: str | None = None
    if rest_client is not None:
        rest_hyp, rest_wer, rest_dist, rest_err = await _eval_clip_rest(
            rest_client, clip, variant, api_key, model
        )

    return ClipResult(
        variant=variant.code,
        clip=clip.path.name,
        clip_index=clip.clip_index,
        audio_suffix=clip.audio_suffix,
        reference=clip.reference,
        hypothesis=hyp,
        wer=round(wer, 4),
        edit_distance=dist,
        ref_words=ref_words,
        term_hits=term_hits,
        term_total=term_total,
        stt_ms=stt_ms,
        interim_count=interim_count,
        no_transcript=no_transcript,
        diagnostic=diagnostic,
        error=err_code,
        rest_hypothesis=rest_hyp,
        rest_wer=rest_wer,
        rest_edit_distance=rest_dist,
        rest_error=rest_err,
    )


def _summarize_group(
    rows: list[ClipResult],
) -> tuple[float, float | None, float, float | None, int, int, int]:
    total_edits = sum(r.edit_distance for r in rows)
    total_ref_words = sum(r.ref_words for r in rows)
    wer = (total_edits / total_ref_words) if total_ref_words > 0 else 0.0

    rest_rows = [r for r in rows if r.rest_edit_distance is not None]
    if rest_rows:
        rest_ref_words = sum(r.ref_words for r in rest_rows)
        rest_edits = sum(
            r.rest_edit_distance for r in rest_rows if r.rest_edit_distance is not None
        )
        rest_wer: float | None = (rest_edits / rest_ref_words) if rest_ref_words > 0 else 0.0
    else:
        rest_wer = None

    total_hits = sum(r.term_hits for r in rows)
    total_terms = sum(r.term_total for r in rows)
    term_rate = (total_hits / total_terms) if total_terms > 0 else 1.0
    latencies = [r.stt_ms for r in rows if r.stt_ms is not None]
    mean_stt = round(statistics.mean(latencies), 1) if latencies else None
    no_tx_count = sum(1 for r in rows if r.no_transcript)
    err_count = sum(1 for r in rows if r.error is not None)
    return wer, rest_wer, term_rate, mean_stt, len(rows), no_tx_count, err_count


def _print_variant_table(
    title: str | None,
    variants: list[EvalVariant],
    rows_for_table: list[ClipResult],
    show_rest: bool,
) -> EvalVariant | None:
    by_variant: dict[str, list[ClipResult]] = defaultdict(list)
    for row in rows_for_table:
        by_variant[row.variant].append(row)

    if title:
        print(f"\n### Audio settings: {title}")
    if show_rest:
        print(
            "\n| Variant | Config | Clips | Stream WER | REST WER | Tech-Term Hit | "
            "Mean stt_ms | No transcript | Errors |"
        )
        print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    else:
        print(
            "\n| Variant | Config | Clips | WER | Tech-Term Hit | "
            "Mean stt_ms | No transcript | Errors |"
        )
        print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")

    best_variant: EvalVariant | None = None
    best_wer = float("inf")
    for variant in variants:
        rows = by_variant.get(variant.code, [])
        if not rows:
            continue
        wer, rest_wer, term_rate, mean_stt, count, no_tx, err_count = _summarize_group(rows)
        stt_str = f"{mean_stt:.1f}" if mean_stt is not None else "n/a"
        if show_rest:
            rest_str = f"{rest_wer * 100:.1f}%" if rest_wer is not None else "n/a"
            print(
                f"| {variant.code} | {variant.label} | {count} | {wer * 100:.1f}% "
                f"| {rest_str} | {term_rate * 100:.1f}% | {stt_str} | {no_tx} | {err_count} |"
            )
        else:
            print(
                f"| {variant.code} | {variant.label} | {count} | {wer * 100:.1f}% "
                f"| {term_rate * 100:.1f}% | {stt_str} | {no_tx} | {err_count} |"
            )
        if wer < best_wer:
            best_wer = wer
            best_variant = variant
    return best_variant


def print_report(
    variants: list[EvalVariant],
    results: list[ClipResult],
    output_json: Path,
    model: str,
    endpointing_ms: int,
    utterance_end_ms: int,
    show_rest: bool,
) -> None:
    print("\n### Query parameters per variant (API key redacted)")
    for variant in variants:
        qstr = describe_variant_query(
            variant,
            model=model,
            endpointing_ms=endpointing_ms,
            utterance_end_ms=utterance_end_ms,
        )
        print(f"- {variant.code} ({variant.label}): {qstr}")

    suffixes = sorted({row.audio_suffix for row in results})
    by_variant: dict[str, list[ClipResult]] = defaultdict(list)
    for row in results:
        by_variant[row.variant].append(row)

    best_variant: EvalVariant | None = None
    if len(suffixes) > 1:
        for suffix in suffixes:
            subset = [r for r in results if r.audio_suffix == suffix]
            candidate = _print_variant_table(suffix, variants, subset, show_rest)
            if best_variant is None:
                best_variant = candidate
    else:
        best_variant = _print_variant_table(
            suffixes[0] if suffixes else None, variants, results, show_rest
        )

    if best_variant is not None:
        best_rows = sorted(
            by_variant.get(best_variant.code, []),
            key=lambda r: (r.wer, r.edit_distance),
            reverse=True,
        )[:5]
        print(
            f"\n### Worst {len(best_rows)} clips for best variant ({best_variant.code}: "
            f"{best_variant.label})"
        )
        for row in best_rows:
            diff = format_word_diff(row.reference, row.hypothesis)
            diag_note = f", diag={row.diagnostic}" if row.diagnostic else ""
            rest_note = f", REST={row.rest_wer * 100:.1f}%" if row.rest_wer is not None else ""
            print(
                f"- {row.clip} (WER={row.wer * 100:.1f}%{rest_note}, "
                f"stt_ms={row.stt_ms}{diag_note}): {diff}"
            )

    print(f"\nSaved full JSON results to: {output_json}")


async def run_eval(
    *,
    clip_dir: Path | None,
    synthetic_count: int | None,
    speed: float,
    selected_variants: Sequence[str] | None,
    enable_rest: bool = False,
) -> None:
    """Run Deepgram STT variant evaluation across local or synthetic WAV clips."""
    settings = get_settings()
    api_key = (
        settings.deepgram_api_key.get_secret_value().strip()
        if settings.deepgram_api_key is not None
        else ""
    )
    model = settings.stt_model.strip() if settings.stt_model is not None else ""
    if not api_key or not model:
        print("skipped: DEEPGRAM_API_KEY and STT_MODEL must be set")
        return

    if synthetic_count is not None:
        voice = settings.tts_voice.strip() if settings.tts_voice is not None else ""
        if not voice or not voice.startswith("aura-"):
            voice = (
                settings.tts_fallback_voice.strip()
                if settings.tts_fallback_voice is not None
                else ""
            )
        if not voice or not voice.startswith("aura-"):
            raise ValueError(
                "Synthetic mode requires an Aura voice in TTS_VOICE or TTS_FALLBACK_VOICE"
            )
        print(
            "WARNING: --synthetic mode uses Aura TTS audio and ONLY verifies the eval pipeline, "
            "NOT real Indian-accent or microphone accuracy."
        )
        target_dir = await _generate_synthetic_clips(synthetic_count, api_key, voice)
    elif clip_dir is not None:
        target_dir = clip_dir
    else:
        raise ValueError("Provide either --dir <folder> or --synthetic <N>")

    clips = load_clips(target_dir)
    pcm_by_clip = {clip.path: read_wav_pcm16(clip.path) for clip in clips}
    keyterms = build_keyterms(extract_node_keyterms(SAMPLE_WEBHOOK_NODE))
    variants = build_eval_variants(keyterms, selected=selected_variants)
    if not variants:
        raise ValueError(f"No matching variants for selection: {selected_variants}")

    print(
        f"Evaluating {len(clips)} clip(s) x {len(variants)} variant(s) "
        f"on model={model}, keyterms={len(keyterms)}, speed={speed}x, rest={enable_rest}"
    )
    results: list[ClipResult] = []
    if enable_rest:
        async with httpx.AsyncClient(timeout=30.0) as rest_client:
            for variant in variants:
                for clip in clips:
                    row = await eval_single_clip(
                        clip=clip,
                        pcm=pcm_by_clip[clip.path],
                        variant=variant,
                        api_key=api_key,
                        model=model,
                        endpointing_ms=settings.stt_endpointing_ms,
                        utterance_end_ms=settings.stt_utterance_end_ms,
                        speed=speed,
                        rest_client=rest_client,
                    )
                    results.append(row)
    else:
        for variant in variants:
            for clip in clips:
                row = await eval_single_clip(
                    clip=clip,
                    pcm=pcm_by_clip[clip.path],
                    variant=variant,
                    api_key=api_key,
                    model=model,
                    endpointing_ms=settings.stt_endpointing_ms,
                    utterance_end_ms=settings.stt_utterance_end_ms,
                    speed=speed,
                )
                results.append(row)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_json = OUT_DIR / f"eval_{ts}.json"
    payload = {
        "timestamp": ts,
        "model": model,
        "synthetic": synthetic_count is not None,
        "rest_enabled": enable_rest,
        "keyterm_count": len(keyterms),
        "speed": speed,
        "variants": [
            {
                "code": v.code,
                "label": v.label,
                "language": v.language,
                "use_keyterms": v.use_keyterms,
                "smart_format": v.smart_format,
                "query_summary": describe_variant_query(
                    v,
                    model=model,
                    endpointing_ms=settings.stt_endpointing_ms,
                    utterance_end_ms=settings.stt_utterance_end_ms,
                ),
            }
            for v in variants
        ],
        "results": [
            {
                "variant": r.variant,
                "clip": r.clip,
                "clip_index": r.clip_index,
                "audio_suffix": r.audio_suffix,
                "reference": r.reference,
                "hypothesis": r.hypothesis,
                "wer": r.wer,
                "edit_distance": r.edit_distance,
                "ref_words": r.ref_words,
                "term_hits": r.term_hits,
                "term_total": r.term_total,
                "stt_ms": r.stt_ms,
                "interim_count": r.interim_count,
                "no_transcript": r.no_transcript,
                "diagnostic": r.diagnostic,
                "error": r.error,
                "rest_hypothesis": r.rest_hypothesis,
                "rest_wer": r.rest_wer,
                "rest_edit_distance": r.rest_edit_distance,
                "rest_error": r.rest_error,
            }
            for r in results
        ],
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print_report(
        variants,
        results,
        out_json,
        model=model,
        endpointing_ms=settings.stt_endpointing_ms,
        utterance_end_ms=settings.stt_utterance_end_ms,
        show_rest=enable_rest,
    )


def main() -> None:
    """CLI entrypoint for local STT accuracy evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate Deepgram STT variants on WAV clips")
    parser.add_argument(
        "--dir",
        type=Path,
        default=None,
        help="Folder containing clip_NN__*.wav and reference.txt.",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Audio streaming pacing factor (default: 1.0 real-time).",
    )
    parser.add_argument(
        "--variants",
        type=str,
        default="all",
        help="Comma-separated variant codes (A,B,C,D,E) or 'all' (default: all).",
    )
    parser.add_argument(
        "--synthetic",
        type=int,
        default=None,
        help="Generate N synthetic Aura TTS clips for pipeline verification only.",
    )
    parser.add_argument(
        "--rest",
        action="store_true",
        help="Also evaluate every clip/variant via Deepgram pre-recorded REST endpoint.",
    )
    args = parser.parse_args()
    selected = None if args.variants.strip().lower() == "all" else args.variants.split(",")
    asyncio.run(
        run_eval(
            clip_dir=args.dir,
            synthetic_count=args.synthetic,
            speed=float(args.speed),
            selected_variants=selected,
            enable_rest=bool(args.rest),
        )
    )


if __name__ == "__main__":
    main()
