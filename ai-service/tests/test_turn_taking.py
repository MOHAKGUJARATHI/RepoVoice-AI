import pytest

from app.config import Settings
from app.interview.turn_taking import TurnAggregator, assess_turn


def test_patience_presets_and_individual_overrides() -> None:
    s_rel = Settings()
    p_rel = s_rel.resolve_patience()
    assert (
        p_rel.name,
        p_rel.grace_closed_ms,
        p_rel.grace_base_ms,
        p_rel.grace_short_ms,
        p_rel.grace_open_ms,
        p_rel.nudge1_s,
        p_rel.nudge1_no_speech_s,
        p_rel.nudge2_s,
        p_rel.move_on_s,
        p_rel.continuation_window_s,
    ) == ("relaxed", 900, 2500, 3000, None, 6.0, 8.0, 12.0, 18.0, 3.0)

    p_bal = Settings(interview_patience="balanced").resolve_patience()
    assert (
        p_bal.grace_closed_ms,
        p_bal.grace_base_ms,
        p_bal.grace_short_ms,
        p_bal.grace_open_ms,
        p_bal.nudge1_s,
        p_bal.nudge1_no_speech_s,
        p_bal.nudge2_s,
        p_bal.move_on_s,
        p_bal.continuation_window_s,
    ) == (700, 1800, 2200, None, 5.0, 7.0, 10.0, 15.0, 2.5)

    p_qk = Settings(interview_patience="quick").resolve_patience()
    assert (p_qk.grace_closed_ms, p_qk.grace_base_ms, p_qk.grace_short_ms, p_qk.grace_open_ms) == (
        700,
        700,
        1500,
        3000,
    )

    p_ovr = Settings(
        interview_patience="relaxed",
        interview_grace_base_ms=2100,
        interview_move_on_s=22.0,
    ).resolve_patience()
    assert p_ovr.grace_base_ms == 2100
    assert p_ovr.move_on_s == 22.0
    assert p_ovr.grace_closed_ms == 900


@pytest.mark.parametrize(
    ("text", "peek_cov", "expected_kind", "expected_grace"),
    [
        # thinking -> ladder only
        ("let me think", None, "thinking", None),
        ("give me a second", None, "thinking", None),
        ("umm", None, "thinking", None),
        ("wait", None, "thinking", None),
        # closed (closure cues & commands) -> GRACE_CLOSED_MS (900 relaxed)
        ("that's all", None, "closed", 900),
        ("that's it", None, "closed", 900),
        ("i am done", None, "closed", 900),
        ("that's how it works", None, "closed", 900),
        ("so yeah that's it", None, "closed", 900),
        ("that is all i have", None, "closed", 900),
        ("End the interview", None, "closed", 900),
        ("sorry i didn't hear you", None, "closed", 900),
        ("could you please repeat", None, "closed", 900),
        ("I don't know", None, "closed", 900),
        # open -> ladder only (no terminal punctuation, comma, ellipsis, connector)
        ("Requests enter Express routes and", None, "open", None),
        ("we verify the token and then", None, "open", None),
        ("so basically that", None, "open", None),
        ("Then we save the task,", None, "open", None),
        ("It checks the token...", None, "open", None),
        ("authcontroller.js handles logic", None, "open", None),
        # short (terminal punctuation, < 8 words, connector allowed after terminal punct)
        ("I haven't worked on that.", None, "short", 3000),
        ("My teammate did that.", None, "short", 3000),
        ("That's all I have for now.", None, "closed", 900),
        ("I use it for that.", None, "short", 3000),
        ("It verifies JWT with secret.", None, "short", 3000),
        # settled (terminal punctuation, 8+ words) with coverage & length adjustments
        # 9 words: relaxed base 2500 + 700 (<15) = 3200
        ("I parse the body with express dot json first.", None, "settled", 3200),
        # 9 words + weak coverage (<0.35, <40 words): 2500 + 700 + 500 = 3700 (clamped)
        ("I parse the body with express dot json first.", 0.0, "settled", 3700),
        # 9 words + strong coverage (>=0.7): 2500 + 700 - 500 = 2700
        ("I parse the body with express dot json first.", 0.8, "settled", 2700),
        # 16 words + strong coverage: 2500 - 500 = 2000
        (
            "Requests enter Express routes and pass through middleware to verify the "
            "incoming JWT token before querying MongoDB.",
            0.9,
            "settled",
            2000,
        ),
        # 60+ words: 2500 - 500 = 2000
        (" ".join(["word"] * 60) + ".", 0.5, "settled", 2000),
    ],
)
def test_assess_turn_table(
    text: str,
    peek_cov: float | None,
    expected_kind: str,
    expected_grace: int | None,
) -> None:
    s = Settings(interview_patience="relaxed")
    res = assess_turn(text, peek_cov, 0.0, settings=s)
    assert res.kind == expected_kind
    assert res.grace_ms == expected_grace
    assert res.reasons


def test_assess_turn_checks_terminal_punctuation_on_last_fragment_only() -> None:
    s = Settings(interview_patience="relaxed")
    merged = "First sentence ends cleanly. And then we also check"
    res = assess_turn(merged, None, 0.0, last_fragment="And then we also check", settings=s)
    assert res.kind == "open"
    assert res.grace_ms is None


def test_aggregator_patience_ladder_no_speech_vs_speech_and_reset() -> None:
    s = Settings(interview_patience="relaxed")
    agg = TurnAggregator(s, clock=lambda: 0.0)

    # No speech yet: nudge1 at 8s, nudge2 at 12s, move_on at 18s
    agg.note_interviewer_finished(now=0.0)
    assert agg.poll(now=7.9).next_event is None
    n1 = agg.poll(now=8.0)
    assert n1.state == "holding" and n1.next_event == "nudge1" and n1.patience_stage == "nudge1"
    n2 = agg.poll(now=12.0)
    assert n2.state == "holding" and n2.next_event == "nudge2" and n2.patience_stage == "nudge2"
    mo = agg.poll(now=18.0)
    assert mo.state == "ready" and mo.next_event == "move_on" and mo.patience_stage == "move_on"

    # With speech (open fragment): nudge1 at 6s, nudge2 at 12s, move_on at 18s
    agg2 = TurnAggregator(s, clock=lambda: 0.0)
    agg2.add_fragment("So first the request goes to", now=0.0)
    assert agg2.poll(now=5.9).next_event is None
    assert agg2.poll(now=6.0).next_event == "nudge1"
    # New speech resets nudge stage and timers!
    agg2.on_speech_start(now=7.0)
    assert agg2.patience_stage == "none"
    agg2.add_fragment("the Express router and auth middleware", now=8.0)
    assert agg2.poll(now=13.9).next_event is None
    assert agg2.poll(now=14.0).next_event == "nudge1"
    assert agg2.poll(now=20.0).next_event == "nudge2"
    mo2 = agg2.poll(now=26.0)
    assert mo2.state == "ready" and mo2.next_event == "move_on"
    assert "Express router" in mo2.merged_text


def test_aggregator_reopen_tracks_new_text_and_apology_hold() -> None:
    s = Settings(interview_patience="relaxed")
    agg = TurnAggregator(s, clock=lambda: 0.0)
    agg.reopen("Previous fragment.", now=10.0)
    assert agg.is_reopened is True
    assert agg.new_text == ""
    agg.add_fragment("wait i wasn't done", now=11.0)
    assert agg.new_text == "wait i wasn't done"
    assert "Previous fragment." in agg.merged_text

    agg.keep_open_after_apology(now=11.5)
    assert agg.is_reopened is False
    assert agg.current_assessment is not None and agg.current_assessment.kind == "open"
    assert agg.poll(now=17.4).next_event is None
    assert agg.poll(now=17.5).next_event == "nudge1"
