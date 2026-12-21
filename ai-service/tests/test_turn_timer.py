from app.voice.turn_timer import TurnTimer


def test_turn_timer_computes_all_stages_in_ms() -> None:
    """All four timestamps yield exact per-stage and total millisecond durations."""
    timer = TurnTimer()
    timer.mark_end_of_speech(10.000)
    timer.mark_stt_final(10.350)
    timer.mark_llm_first_token(10.800)
    timer.mark_llm_first_chunk(10.900)
    timer.mark_first_audio_sent(11.125)

    assert timer.stt_ms == 350.0
    assert timer.llm_ms == 450.0
    assert timer.llm_first_chunk_ms == 550.0
    assert timer.tts_ms == 325.0
    assert timer.total_ms == 1125.0
    assert timer.to_latency_payload() == {
        "type": "latency",
        "stt_ms": 350.0,
        "llm_ms": 450.0,
        "llm_first_chunk_ms": 550.0,
        "tts_ms": 325.0,
        "total_ms": 1125.0,
    }


def test_turn_timer_missing_marks_return_none() -> None:
    """Missing timestamps never raise and yield None for incomplete stages."""
    empty_timer = TurnTimer()
    assert empty_timer.stt_ms is None
    assert empty_timer.llm_ms is None
    assert empty_timer.llm_first_chunk_ms is None
    assert empty_timer.tts_ms is None
    assert empty_timer.total_ms is None
    assert empty_timer.to_latency_payload() == {
        "type": "latency",
        "stt_ms": None,
        "llm_ms": None,
        "llm_first_chunk_ms": None,
        "tts_ms": None,
        "total_ms": None,
    }

    loopback_timer = TurnTimer()
    loopback_timer.mark_end_of_speech(20.000)
    loopback_timer.mark_first_audio_sent(20.015)
    assert loopback_timer.stt_ms is None
    assert loopback_timer.llm_ms is None
    assert loopback_timer.tts_ms is None
    assert loopback_timer.total_ms == 15.0


def test_turn_timer_stt_ms_is_signed_and_unclamped() -> None:
    """stt_ms preserves negative values when end_of_speech is marked after stt_final."""
    timer = TurnTimer()
    timer.mark_stt_final(10.000)
    timer.mark_end_of_speech(10.125)
    assert timer.stt_ms == -125.0
    assert timer.to_latency_payload()["stt_ms"] == -125.0


def test_turn_timer_tts_first_chunk_and_first_byte_and_signed_total() -> None:
    """tts_ms measures tts_first_chunk_sent -> tts_first_byte; total_ms is signed."""
    timer = TurnTimer()
    timer.mark_end_of_speech(10.000)
    timer.mark_stt_final(10.300)
    timer.mark_llm_first_token(10.750)
    timer.mark_llm_first_chunk(10.800)
    timer.mark_tts_first_chunk_sent(10.810)
    timer.mark_tts_first_byte(11.160)
    timer.mark_first_audio_sent(11.165)

    assert timer.tts_ms == 350.0
    assert timer.total_ms == 1165.0

    neg_timer = TurnTimer()
    neg_timer.mark_first_audio_sent(10.000)
    neg_timer.mark_end_of_speech(10.050)
    assert neg_timer.total_ms == -50.0
