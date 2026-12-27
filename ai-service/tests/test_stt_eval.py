import wave
from pathlib import Path

import pytest

from scripts.stt_eval import (
    build_eval_variants,
    compute_term_hit_rate,
    compute_wer,
    format_word_diff,
    load_clips,
    parse_clip_filename,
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
