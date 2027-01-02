import pytest

from app.config import Settings
from app.interview.turn_taking import TurnAggregator, assess_turn, compute_t_end_est


def test_t_end_est_subtracts_hangover_and_clamps_to_last_activity() -> None:
    assert compute_t_end_est(10.35, 350) == pytest.approx(10.0)
    assert compute_t_end_est(10.35, 350, last_activity_ts=10.2) == pytest.approx(10.2)
    assert compute_t_end_est(10.35, 350, last_activity_ts=9.5) == pytest.approx(10.0)


@pytest.mark.parametrize(
    ("text", "peek_cov", "base_ms", "expected_kind", "expected_sub", "expected_ms"),
    [
        # empty / non-substantive -> no-answer ladder (None)
        ("", None, 2000, "empty", False, None),
        ("um", None, 2000, "empty", False, None),
        ("so...", None, 2000, "empty", False, None),
        ("the token", None, 2000, "empty", False, None),
        ("um so", None, 2000, "empty", False, None),
        ("I don't know um JWT", None, 2000, "empty", False, None),
        ("yes", None, 2000, "closed", False, 900),
        ("I don't know", None, 2000, "closed", False, 900),
        ("It checks the cookie first.", None, 2000, "answer", True, 3000),
        ("I use jwt dot verify", None, 2000, "answer", True, 3000),
        # thinking without content -> no-answer ladder
        ("let me think", None, 2000, "thinking", False, None),
        ("give me a second", None, 2000, "thinking", False, None),
        ("hold on", None, 2000, "thinking", False, None),
        # thinking WITH substantive content -> keeps content, waits THINKING_MOVE_ON_S (20000 ms)
        (
            "Requests enter express routes and middleware verifies JWT, let me think",
            None,
            2000,
            "thinking",
            True,
            20000,
        ),
        # closure cues -> INTERVIEW_CLOSED_MS (900)
        ("that's all", None, 2000, "closed", False, 900),
        ("that's it", None, 2000, "closed", False, 900),
        ("i am done", None, 2000, "closed", False, 900),
        ("that's all i have", None, 2000, "closed", False, 900),
        ("that's all i know", None, 2000, "closed", False, 900),
        ("nothing more", None, 2000, "closed", False, 900),
        # commands -> INTERVIEW_COMMAND_MS (800)
        ("end the interview", None, 2000, "closed", False, 800),
        ("sorry i didn't hear you", None, 2000, "closed", False, 800),
        ("could you please repeat", None, 2000, "closed", False, 800),
        # ASR-style substantive answers (punctuation alone never shortens wait!)
        ("I parse the body with express dot json first.", None, 2000, "answer", True, 3000),
        ("I parse the body with express dot json first", None, 2000, "answer", True, 3000),
        # Substantive short tech answer (3 info tokens + tech token JWT) -> +SHORT_EXTRA (1000)
        ("Express verifies JWT tokens", None, 2000, "answer", True, 3000),
        # Trailing connector/filler/comma/ellipsis -> +TAIL_EXTRA (1500)
        (
            "Requests enter express routes, middleware verifies JWT, saves tasks in MongoDB and",
            None,
            2000,
            "answer",
            True,
            3500,
        ),
        (
            "Requests enter express routes, middleware verifies JWT, saves tasks in MongoDB,",
            None,
            2000,
            "answer",
            True,
            3500,
        ),
        (
            "Requests enter express routes, middleware verifies JWT, saves tasks in MongoDB...",
            None,
            2000,
            "answer",
            True,
            3500,
        ),
        # Strong coverage reduces wait by LONG_REDUCE (500)
        (
            "Requests enter express routes, auth middleware verifies the JWT token, "
            "and tasks are stored inside MongoDB database.",
            0.9,
            2000,
            "answer",
            True,
            1500,
        ),
        # 60+ words reduces wait by LONG_REDUCE (500)
        (" ".join(["middleware"] * 60), 0.2, 2000, "answer", True, 1500),
        # Clamped to [SILENCE_MIN_MS (800), SILENCE_MAX_MS (4500)]
        ("Express verifies JWT tokens and", None, 4000, "answer", True, 4500),
        (
            "Requests enter express routes, auth middleware verifies the JWT token, "
            "and tasks are stored inside MongoDB database.",
            0.9,
            1000,
            "answer",
            True,
            800,
        ),
    ],
)
def test_assess_turn_table(
    text: str,
    peek_cov: float | None,
    base_ms: int,
    expected_kind: str,
    expected_sub: bool,
    expected_ms: int | None,
) -> None:
    s = Settings()
    res = assess_turn(text, peek_cov, base_ms, settings=s)
    assert res.kind == expected_kind
    assert res.substantive is expected_sub
    assert res.silence_ms == expected_ms
    assert res.reasons


def test_aggregator_no_answer_ladder_and_reset() -> None:
    s = Settings()
    agg = TurnAggregator(s, clock=lambda: 0.0)
    agg.note_interviewer_finished(now=0.0)

    assert agg.poll(now=7.9).next_event is None
    n1 = agg.poll(now=8.0)
    assert n1.regime == "no_answer" and n1.next_event == "nudge1" and n1.patience_stage == "nudge1"
    assert agg.poll(now=13.9).next_event is None
    n2 = agg.poll(now=14.0)
    assert n2.next_event == "nudge2" and n2.patience_stage == "nudge2"
    assert agg.poll(now=19.9).next_event is None
    mo = agg.poll(now=20.0)
    assert mo.state == "ready" and mo.next_event == "move_on" and mo.patience_stage == "move_on"

    # New speech resets nudge state and timer
    agg2 = TurnAggregator(s, clock=lambda: 0.0)
    agg2.add_fragment("um", now=0.35, eos_arrival_ts=0.35)
    assert agg2.regime == "no_answer"
    assert agg2.poll(now=8.0).next_event == "nudge1"
    agg2.on_speech_start(now=9.0)
    assert agg2.patience_stage == "none"
    agg2.add_fragment("so...", now=10.35, eos_arrival_ts=10.35)
    assert agg2.poll(now=17.9).next_event is None
    assert agg2.poll(now=18.0).next_event == "nudge1"


def test_aggregator_adaptive_base_up_and_down() -> None:
    s = Settings(
        interview_silence_after_answer_ms=2000,
        interview_adapt_step_ms=600,
        interview_adapt_max_ms=4000,
    )
    agg = TurnAggregator(s, clock=lambda: 0.0)
    assert agg.base_ms == 2000

    # Rollbacks raise base_ms by 600 capped at 4000
    assert agg.record_rollback() == 2600
    assert agg.record_rollback() == 3200
    assert agg.record_rollback() == 3800
    assert agg.record_rollback() == 4000
    assert agg.record_rollback() == 4000

    # 4 consecutive clean decisions lower base_ms by 200 (never below initial 2000)
    assert agg.record_clean_decision() == 4000
    assert agg.record_clean_decision() == 4000
    assert agg.record_clean_decision() == 4000
    assert agg.record_clean_decision() == 3800
    for _ in range(40):
        agg.record_clean_decision()
    assert agg.base_ms == 2000


def test_aggregator_hangover_math_and_delayed_apology() -> None:
    s = Settings(interview_vad_hangover_ms=350, interview_apology_after_ms=1200)
    agg = TurnAggregator(s, clock=lambda: 0.0)
    # 10+ informative tokens -> base silence 2000 ms from t_end_est (1.0), NOT eos (1.35)
    agg.add_fragment(
        "Requests enter express routes, auth middleware checks headers, "
        "and records save inside MongoDB database.",
        now=1.35,
        eos_arrival_ts=1.35,
    )
    p = agg.poll(now=1.35)
    assert p.regime == "answer"
    assert p.t_end_est == pytest.approx(1.0)
    assert p.deadline == pytest.approx(3.0)
    assert agg.poll(now=2.99).state == "holding"
    assert agg.poll(now=3.0).state == "ready"

    # Delayed apology waits APOLOGY_AFTER_MS (1.2 s) from t_end_est
    agg.reopen("Previous fragment", now=5.0)
    agg.schedule_delayed_apology(now=6.35, eos_arrival_ts=6.35)
    assert agg.poll(now=7.19).next_event is None
    ap = agg.poll(now=7.2)
    assert ap.next_event == "apology"


def test_aggregator_merged_turn_hold_ms_vs_total_turn_ms() -> None:
    s = Settings(interview_vad_hangover_ms=350, interview_silence_after_answer_ms=2000)
    agg = TurnAggregator(s, clock=lambda: 0.0)
    # Fragment 1 arrives at t=1.35 (empty/no_answer, waits 6 s before fragment 2).
    agg.add_fragment("um", now=1.35, eos_arrival_ts=1.35)
    # Fragment 2 arrives at t=7.35 (6 s gap); t_end_est = 7.0.
    agg.add_fragment("It checks the cookie first.", now=7.35, eos_arrival_ts=7.35)
    p_hold = agg.poll(now=7.35)
    assert p_hold.regime == "answer"
    assert p_hold.fragments_count == 2
    assert p_hold.silence_ms == 3000
    assert p_hold.t_end_est == pytest.approx(7.0)
    assert p_hold.deadline == pytest.approx(10.0)

    p_ready = agg.poll(now=10.0)
    assert p_ready.state == "ready"
    # held_ms is measured from t_end_est of the LAST fragment (10.0 - 7.0 = 3000 ms), NOT 6000+.
    assert p_ready.held_ms == pytest.approx(3000.0)
    # total_turn_ms tracks from first fragment arrival (10.0 - 1.35 = 8650 ms).
    assert p_ready.total_turn_ms == pytest.approx(8650.0)
    assert p_ready.fragments_count == 2


def test_tech_token_plus_one_info_is_not_substantive_but_two_is() -> None:
    s = Settings()
    # "the jwt" -> tech marker present, only 1 informative token -> empty (no_answer)
    low = assess_turn("the jwt", None, 2000, settings=s)
    assert low.kind == "empty"
    assert low.substantive is False
    assert low.silence_ms is None
    # "uses jwt" -> tech marker present + 2 informative tokens -> substantive, short (3000 ms)
    ok = assess_turn("uses jwt", None, 2000, settings=s)
    assert ok.kind == "answer"
    assert ok.substantive is True
    assert ok.silence_ms == 3000


def test_long_20s_speech_then_2s_silence_reports_hold_ms_2000() -> None:
    s = Settings(interview_vad_hangover_ms=350, interview_silence_after_answer_ms=2000)
    agg = TurnAggregator(s, clock=lambda: 0.0)
    agg.note_interviewer_finished(now=0.0)

    # Candidate speaks continuously for 20 seconds (t=1.0 -> t=21.0).
    agg.on_speech_start(now=1.0)
    agg.add_fragment(
        "Requests enter express routes, auth middleware verifies the JWT token, "
        "checks subscription plan limits, and persists tasks inside MongoDB.",
        now=21.0,
        eos_arrival_ts=21.0,
    )
    # t_end_est = 20.65, decision at 22.65 -> hold_ms = 2000 ms (NOT 21650 ms).
    p_hold = agg.poll(now=21.0)
    assert p_hold.held_ms == pytest.approx(350.0)
    p_ready = agg.poll(now=22.65)
    assert p_ready.state == "ready"
    assert p_ready.held_ms == pytest.approx(2000.0)

    # Prior filler fragment + 20 s speech: hold_ms is still 2000 ms, total_turn_ms tracks full turn.
    agg2 = TurnAggregator(s, clock=lambda: 0.0)
    agg2.add_fragment("um", now=1.0, eos_arrival_ts=1.0)
    agg2.on_speech_start(now=2.0)
    assert agg2.poll(now=10.0).held_ms == 0.0
    agg2.add_fragment(
        "Requests enter express routes, auth middleware verifies the JWT token, "
        "checks subscription plan limits, and persists tasks inside MongoDB.",
        now=22.0,
        eos_arrival_ts=22.0,
    )
    p2_ready = agg2.poll(now=23.65)
    assert p2_ready.state == "ready"
    assert p2_ready.held_ms == pytest.approx(2000.0)
    assert p2_ready.total_turn_ms == pytest.approx(22650.0)
    assert p2_ready.fragments_count == 2


def test_attention_check_uses_command_grace() -> None:
    s = Settings(interview_command_ms=800)
    res = assess_turn("Hello, are you there?", None, 2000, settings=s)
    assert res.kind == "closed"
    assert res.silence_ms == 800
    assert res.reasons == ["command:attention_check"]
