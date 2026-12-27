import asyncio
import wave
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Self

import pytest

from app.voice.stt_stream import DeepgramSttConfig, InterimTranscript, SttEvent, UtteranceComplete
from scripts.stt_eval import (
    ClipInfo,
    ClipResult,
    EvalVariant,
    build_eval_variants,
    build_rest_listen_params,
    compute_term_hit_rate,
    compute_wer,
    describe_variant_query,
    eval_single_clip,
    format_word_diff,
    load_clips,
    parse_clip_filename,
    print_report,
    read_wav_pcm16,
    write_wav_pcm16,
)


def test_compute_wer_cases() -> None:
    """Verify WER for identical, substitution, insertion, deletion, and empty inputs."""
    assert compute_wer("I used express dot JSON", "I used express.json") == (0.0, 0, 3)
    wer_sub, dist_sub, n_sub = compute_wer("verify HMAC signature", "verify JWT signature")
    assert (dist_sub, n_sub) == (1, 3)
    assert wer_sub == pytest.approx(1 / 3)

    wer_ins, dist_ins, n_ins = compute_wer("use redis cache", "use the redis cache")
    assert (dist_ins, n_ins) == (1, 3)
    assert wer_ins == pytest.approx(1 / 3)

    wer_del, dist_del, n_del = compute_wer("use redis cache ttl", "use redis cache")
    assert (dist_del, n_del) == (1, 4)
    assert wer_del == pytest.approx(0.25)

    assert compute_wer("", "") == (0.0, 0, 0)
    assert compute_wer("", "extra words") == (1.0, 2, 0)


def test_compute_term_hit_rate() -> None:
    """Hit rate counts normalized BASE_TECH_TERMS present in ref that appear in hyp."""
    ref = "We verify the HMAC signature and cache sessions in Redis."
    hyp = "We verify the hmac signature and cache sessions in read this."
    hits, total = compute_term_hit_rate(ref, hyp, terms=("verify", "HMAC", "signature", "Redis"))
    assert (hits, total) == (3, 4)


def test_wav_read_write_roundtrip_and_validation(tmp_path: Path) -> None:
    """read_wav_pcm16 reads 16 kHz mono s16le PCM written by stdlib wave."""
    pcm = (b"\x01\x00\xff\x7f" * 80)
    wav_path = tmp_path / "clip_01__ns-on_agc-on_ec-on.wav"
    write_wav_pcm16(wav_path, pcm, sample_rate=16000)
    assert read_wav_pcm16(wav_path) == pcm

    bad_path = tmp_path / "bad_rate.wav"
    with wave.open(str(bad_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(pcm)
    with pytest.raises(ValueError, match="16000 Hz"):
        read_wav_pcm16(bad_path)


def test_parse_clip_filename_and_load_clips(tmp_path: Path) -> None:
    """parse_clip_filename extracts index and settings suffix; load_clips binds reference.txt."""
    assert parse_clip_filename("clip_03__ns-off_agc-on_ec-on.wav") == (
        3,
        "ns-off_agc-on_ec-on",
    )
    assert parse_clip_filename("other.wav") is None

    (tmp_path / "reference.txt").write_text("First sentence.\nSecond sentence.\n", encoding="utf-8")
    write_wav_pcm16(tmp_path / "clip_02__ns-off_agc-on_ec-on.wav", b"\x00\x00" * 100)
    clips = load_clips(tmp_path)
    assert len(clips) == 1
    assert clips[0].clip_index == 2
    assert clips[0].audio_suffix == "ns-off_agc-on_ec-on"
    assert clips[0].reference == "Second sentence."


def test_build_eval_variants_matrix() -> None:
    """Variant matrix defines A-E matching T2.5b spec and honors selection filter."""
    kt = ["HMAC", "express"]
    variants = build_eval_variants(kt)
    assert [v.code for v in variants] == ["A", "B", "C", "D", "E"]
    assert [(v.language, v.use_keyterms, v.smart_format) for v in variants] == [
        ("en-US", False, False),
        ("en-IN", False, False),
        ("en-US", True, False),
        ("en-IN", True, False),
        ("en-IN", True, True),
    ]
    assert variants[0].keyterms == ()
    assert variants[2].keyterms == ("HMAC", "express")

    subset = build_eval_variants(kt, selected=["b", "E"])
    assert [v.code for v in subset] == ["B", "E"]


def test_format_word_diff_highlights_changes() -> None:
    """Word diff marks substitutions clearly."""
    diff = format_word_diff("verify HMAC signature", "verify JWT signature")
    assert "[-hmac-][+jwt+]" in diff


def test_describe_variant_query_and_rest_params_redact_key() -> None:
    """Query summary and REST params expose exact language/model/smart_format/keyterm count."""
    variant = EvalVariant("D", "en-IN + keyterms", "en-IN", True, False, ("HMAC", "Redis"))
    summary = describe_variant_query(variant, model="nova-3")
    assert "model=nova-3" in summary
    assert "language=en-IN" in summary
    assert "smart_format=unset" in summary
    assert "keyterm_count=2" in summary
    assert "redacted" not in summary

    variant_e = EvalVariant("E", "en-IN + kt + sf", "en-IN", True, True, ("HMAC",))
    rest_params = build_rest_listen_params("nova-3", variant_e)
    assert ("model", "nova-3") in rest_params
    assert ("language", "en-IN") in rest_params
    assert ("smart_format", "true") in rest_params
    assert ("keyterm", "HMAC") in rest_params


class _FakeEvalSttSession:
    def __init__(self, events_to_emit: list[tuple[float, SttEvent]]) -> None:
        self._events = events_to_emit
        self.finalize_called = False
        self._queue: asyncio.Queue[SttEvent | None] = asyncio.Queue()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None

    async def send_audio(self, pcm: bytes) -> None:
        return None

    async def finalize(self) -> None:
        self.finalize_called = True
        for delay, event in self._events:
            if delay > 0:
                await asyncio.sleep(delay)
            await self._queue.put(event)

    async def events(self) -> AsyncIterator[SttEvent]:
        while True:
            item = await self._queue.get()
            if item is None:
                break
            yield item


async def test_eval_clip_reproduces_clip11_interims_only_empty_final(tmp_path: Path) -> None:
    """When interims arrive but no final utterance follows Finalize, flag no_transcript."""
    clip_path = tmp_path / "clip_11__ns-on_agc-on_ec-on.wav"
    clip = ClipInfo(
        path=clip_path,
        clip_index=11,
        audio_suffix="ns-on_agc-on_ec-on",
        reference="Redis-backed rate limiting protects our login endpoint.",
    )
    fake_session = _FakeEvalSttSession(
        [
            (0.0, InterimTranscript(text="redis backed")),
            (0.0, InterimTranscript(text="redis backed rate")),
        ]
    )

    def _factory(_cfg: DeepgramSttConfig) -> _FakeEvalSttSession:
        return fake_session

    result = await eval_single_clip(
        clip=clip,
        pcm=b"\x00" * 640,
        variant=EvalVariant("B", "en-IN plain", "en-IN", False, False, ()),
        api_key="test-key",
        model="nova-3",
        endpointing_ms=300,
        utterance_end_ms=1000,
        speed=0.0,
        session_factory=_factory,
        finalize_wait_s=0.08,
    )
    assert fake_session.finalize_called is True
    assert result.hypothesis == ""
    assert result.no_transcript is True
    assert result.interim_count == 2
    assert result.diagnostic == "interims_only_empty_final"


async def test_eval_clip_waits_for_finalize_after_early_speech_final(tmp_path: Path) -> None:
    """Multi-utterance clip waits for from_finalize after an earlier speech_final."""
    clip_path = tmp_path / "clip_01__ns-off_agc-off_ec-off.wav"
    clip = ClipInfo(
        path=clip_path,
        clip_index=1,
        audio_suffix="ns-off_agc-off_ec-off",
        reference="first half second half",
    )
    fake_session = _FakeEvalSttSession(
        [
            (0.0, UtteranceComplete(text="first half", source="speech_final")),
            (0.03, UtteranceComplete(text="second half", source="finalize")),
        ]
    )

    def _factory(_cfg: DeepgramSttConfig) -> _FakeEvalSttSession:
        return fake_session

    result = await eval_single_clip(
        clip=clip,
        pcm=b"\x00" * 640,
        variant=EvalVariant("A", "en-US plain", "en-US", False, False, ()),
        api_key="test-key",
        model="nova-3",
        endpointing_ms=300,
        utterance_end_ms=1000,
        speed=0.0,
        session_factory=_factory,
        finalize_wait_s=0.5,
    )
    assert result.hypothesis == "first half second half"
    assert result.no_transcript is False
    assert result.wer == 0.0


def test_print_report_separates_audio_suffix_tables_and_shows_columns(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Report prints one table per audio suffix with REST WER and No transcript columns."""
    variants = [
        EvalVariant("A", "en-US plain", "en-US", False, False, ()),
        EvalVariant("B", "en-IN plain", "en-IN", False, False, ()),
    ]
    rows = [
        ClipResult(
            variant="A",
            clip="clip_01__ns-on_agc-on_ec-on.wav",
            clip_index=1,
            audio_suffix="ns-on_agc-on_ec-on",
            reference="hello world",
            hypothesis="",
            wer=1.0,
            edit_distance=2,
            ref_words=2,
            term_hits=0,
            term_total=0,
            stt_ms=None,
            no_transcript=True,
            diagnostic="interims_only_empty_final",
            rest_hypothesis="hello world",
            rest_wer=0.0,
            rest_edit_distance=0,
        ),
        ClipResult(
            variant="A",
            clip="clip_01__ns-off_agc-off_ec-off.wav",
            clip_index=1,
            audio_suffix="ns-off_agc-off_ec-off",
            reference="hello world",
            hypothesis="hello world",
            wer=0.0,
            edit_distance=0,
            ref_words=2,
            term_hits=0,
            term_total=0,
            stt_ms=250.0,
            no_transcript=False,
            rest_hypothesis="hello world",
            rest_wer=0.0,
            rest_edit_distance=0,
        ),
    ]
    print_report(
        variants,
        rows,
        tmp_path / "out.json",
        model="nova-3",
        endpointing_ms=300,
        utterance_end_ms=1000,
        show_rest=True,
    )
    out = capsys.readouterr().out
    assert "### Audio settings: ns-on_agc-on_ec-on" in out
    assert "### Audio settings: ns-off_agc-off_ec-off" in out
    assert "| Stream WER | REST WER |" in out
    assert "| No transcript |" in out
    assert "language=en-US" in out
    assert "language=en-IN" in out
