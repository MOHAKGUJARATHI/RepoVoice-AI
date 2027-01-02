from app.voice.turn_timer import TurnTimer


def test_turn_timer_computes_all_stages_in_ms() -> None:
    """All timestamps yield exact per-stage and total millisecond durations."""
    timer = TurnTimer()
    timer.mark_end_of_speech(10.000)
    timer.mark_stt_final(10.350)
    timer.mark_decision_done(10.355)
    timer.mark_llm_first_token(10.800)
    timer.mark_llm_first_chunk(10.900)
    timer.mark_first_audio_sent(11.125)

    assert timer.stt_ms == 350.0
    assert timer.decision_ms == 5.0
    assert timer.llm_ms == 450.0
    assert timer.llm_first_chunk_ms == 550.0
    assert timer.tts_ms == 325.0
    assert timer.opener_ms == 775.0
    assert timer.first_question_audio_ms is None
    assert timer.total_ms == 1125.0
    assert timer.to_latency_payload() == {
        "type": "latency",
        "stt_ms": 350.0,
        "decision_ms": 5.0,
        "processing_ms": 770.0,
        "llm_ms": 450.0,
        "llm_first_chunk_ms": 550.0,
        "tts_ms": 325.0,
        "opener_ms": 775.0,
        "first_question_audio_ms": None,
        "total_ms": 1125.0,
        "hold_ms": None,
        "grace_ms": None,
        "total_turn_ms": None,
        "fragments_count": None,
        "base_ms": None,
        "turn_gap_ms": 1125.0,
        "turn_kind": None,
    }


def test_turn_timer_missing_marks_return_none() -> None:
    """Missing timestamps never raise and yield None for incomplete stages."""
    empty_timer = TurnTimer()
    assert empty_timer.stt_ms is None
    assert empty_timer.llm_ms is None
    assert empty_timer.llm_first_chunk_ms is None
    assert empty_timer.tts_ms is None
    assert empty_timer.opener_ms is None
    assert empty_timer.first_question_audio_ms is None
    assert empty_timer.total_ms is None
    assert empty_timer.to_latency_payload() == {
        "type": "latency",
        "stt_ms": None,
        "decision_ms": None,
        "processing_ms": None,
        "llm_ms": None,
        "llm_first_chunk_ms": None,
        "tts_ms": None,
        "opener_ms": None,
        "first_question_audio_ms": None,
        "total_ms": None,
        "hold_ms": None,
        "grace_ms": None,
        "total_turn_ms": None,
        "fragments_count": None,
        "base_ms": None,
        "turn_gap_ms": None,
        "turn_kind": None,
    }

    loopback_timer = TurnTimer()
    loopback_timer.mark_end_of_speech(20.000)
    loopback_timer.mark_first_audio_sent(20.015)
    assert loopback_timer.stt_ms is None
    assert loopback_timer.llm_ms is None
    assert loopback_timer.tts_ms is None
    assert loopback_timer.opener_ms is None
    assert loopback_timer.first_question_audio_ms is None
    assert loopback_timer.total_ms == 15.0


def test_turn_timer_stt_ms_is_signed_and_unclamped() -> None:
    """stt_ms preserves negative values when end_of_speech is marked after stt_final."""
    timer = TurnTimer()
    timer.mark_stt_final(10.000)
    timer.mark_end_of_speech(10.125)
    assert timer.stt_ms == -125.0
    assert timer.to_latency_payload()["stt_ms"] == -125.0


def test_turn_timer_opener_and_question_audio_metrics() -> None:
    """Opener-first timing tracks opener_ms, first_question_audio_ms, and latency_question."""
    timer = TurnTimer()
    timer.mark_end_of_speech(10.000)
    timer.mark_stt_final(10.300)
    timer.mark_tts_first_chunk_sent(10.310)
    timer.mark_tts_first_byte(10.650)
    timer.mark_first_audio_sent(10.655)
    timer.mark_llm_first_token(10.900)
    timer.mark_llm_first_chunk(10.950)
    timer.mark_question_audio_started(11.300)

    assert timer.tts_ms == 340.0
    assert timer.opener_ms == 355.0
    assert timer.total_ms == 655.0
    assert timer.first_question_audio_ms == 1300.0
    assert timer.to_question_latency_payload() == {
        "type": "latency_question",
        "first_question_audio_ms": 1300.0,
    }

    neg_timer = TurnTimer()
    neg_timer.mark_first_audio_sent(10.000)
    neg_timer.mark_end_of_speech(10.050)
    assert neg_timer.total_ms == -50.0
