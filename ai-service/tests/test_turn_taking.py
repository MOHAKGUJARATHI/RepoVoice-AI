import pytest

from app.config import Settings
from app.interview.turn_taking import (
    HARD_CAP_NORMAL_S,
    HARD_CAP_THINKING_S,
    TurnAggregator,
    assess_completeness,
)


@pytest.mark.parametrize(
    ("text", "expected_kind"),
    [
        # thinking
        ("let me think", "thinking"),
        ("Let me think.", "thinking"),
        ("give me a second", "thinking"),
        ("one second", "thinking"),
        ("hold on", "thinking"),
        ("just a moment", "thinking"),
        ("let me recall", "thinking"),
        ("let me remember", "thinking"),
        ("wait", "thinking"),
        ("umm", "thinking"),
        ("hmm", "thinking"),
        ("uh", "thinking"),
        ("um, let me think.", "thinking"),
        # incomplete (no terminal punctuation, comma, or ellipsis)
        ("", "incomplete"),
        ("hi", "incomplete"),
        ("authcontroller.js handles logic", "incomplete"),
        ("Requests enter express routes and", "incomplete"),
        ("We check the JWT token because", "incomplete"),
        ("Then we save the task to the database,", "incomplete"),
        ("It checks the token...", "incomplete"),
        ("I mean it checks the token, you know", "incomplete"),
        ("Basically we validate the body actually", "incomplete"),
        ("It runs middleware and then sort of", "incomplete"),
        ("we verify the token and then", "incomplete"),
        ("so basically that", "incomplete"),
        # terminal punctuation overrides connector last-word rule
        ("My teammate did that.", "medium"),
        ("I haven't worked on that.", "medium"),
        ("That's all I have for now.", "medium"),
        ("I use it for that.", "medium"),
        ("It validates the signature and.", "medium"),
        ("Middleware checks the token before saving.", "medium"),
        # medium
        ("It verifies JWT with secret.", "medium"),
        ("It checks the token, I think.", "medium"),
        ("We store tasks in MongoDB maybe.", "medium"),
        (
            "the request comes into express router passes through auth middleware "
            "verifies the token and queries mongo database for user tasks",
            "medium",
        ),
        # complete
        (
            "Requests enter Express routes, middleware verifies the JWT token, "
            "and tasks are saved in MongoDB.",
            "complete",
        ),
        (
            "Let me think, requests enter Express routes and middleware verifies "
            "the JWT token before saving.",
            "complete",
        ),
    ],
)
def test_assess_completeness_table(text: str, expected_kind: str) -> None:
    res = assess_completeness(text)
    assert res.kind == expected_kind
    assert res.reason


@pytest.mark.parametrize(
    ("text", "pending_confirm_end"),
    [
        ("End the interview", False),
        ("No, continue", True),
        ("Yes end it", True),
        ("Can you repeat that", False),
        ("Let's move on", False),
        ("I don't know", False),
    ],
)
def test_aggregator_command_grace_800ms_and_resume_merge(
    text: str,
    pending_confirm_end: bool,
) -> None:
    s = Settings(
        interview_grace_complete_ms=700,
        interview_grace_medium_ms=1500,
        interview_grace_incomplete_ms=3000,
        interview_grace_command_ms=800,
        interview_grace_thinking_ms=20000,
    )
    agg = TurnAggregator(s, clock=lambda: 0.0)
    agg.add_fragment(text, now=0.0, pending_confirm_end=pending_confirm_end)
    p0 = agg.poll(now=0.0)
    assert p0.state == "holding"
    assert p0.grace_ms == pytest.approx(800.0)
    assert p0.deadline == pytest.approx(0.8)

    # Not ready before 800 ms, ready at 800 ms
    assert agg.poll(now=0.79).state == "holding"
    ready = agg.poll(now=0.8)
    assert ready.state == "ready"
    assert ready.fragments_count == 1

    # Resumed speech within 800 ms still cancels and merges
    agg2 = TurnAggregator(s, clock=lambda: 0.0)
    agg2.add_fragment(text, now=0.0, pending_confirm_end=pending_confirm_end)
    agg2.on_speech_start(now=0.4)
    assert agg2.poll(now=0.9).state == "holding"
    agg2.add_fragment("actually let me explain the JWT middleware flow properly.", now=1.0)
    merged_poll = agg2.poll(now=1.0)
    assert merged_poll.state == "holding"
    assert merged_poll.fragments_count == 2
    assert text in merged_poll.merged_text


def test_aggregator_merge_within_grace_and_no_double_ready() -> None:
    now = [0.0]
    s = Settings(
        interview_grace_complete_ms=700,
        interview_grace_medium_ms=1500,
        interview_grace_incomplete_ms=3000,
        interview_grace_command_ms=800,
        interview_grace_thinking_ms=20000,
    )
    agg = TurnAggregator(s, clock=lambda: now[0])

    assert agg.poll(now=0.0).state == "idle"

    agg.add_fragment("Requests enter Express routes and", now=0.0)
    p1 = agg.poll(now=0.0)
    assert p1.state == "holding"
    assert p1.completeness is not None and p1.completeness.kind == "incomplete"
    assert p1.deadline == pytest.approx(3.0)

    # Candidate resumes after 1.8 s (within 3.0 s incomplete grace)
    now[0] = 1.8
    agg.on_speech_start(now=1.8)
    assert agg.poll(now=2.5).state == "holding"
    agg.on_interim(now=2.6)
    assert agg.poll(now=3.1).state == "holding"

    # Second fragment arrives and completes the sentence (re-assessed on merged text)
    now[0] = 3.2
    agg.add_fragment("middleware verifies the JWT token in MongoDB.", now=3.2)
    p2 = agg.poll(now=3.2)
    assert p2.state == "holding"
    assert p2.completeness is not None and p2.completeness.kind == "complete"
    assert p2.deadline == pytest.approx(3.9)

    # Ready exactly once at deadline
    now[0] = 3.9
    ready = agg.poll(now=3.9)
    assert ready.state == "ready"
    assert (
        ready.merged_text
        == "Requests enter Express routes and middleware verifies the JWT token in MongoDB."
    )
    assert ready.held_ms == pytest.approx(3900.0)
    assert ready.grace_ms == pytest.approx(700.0)
    assert ready.fragments_count == 2
    assert ready.timed_out_thinking is False

    # Subsequent polls return idle (no double ready)
    assert agg.poll(now=4.5).state == "idle"


def test_aggregator_thinking_ack_once_and_resume_vs_timeout() -> None:
    s = Settings(
        interview_grace_complete_ms=700,
        interview_grace_medium_ms=1500,
        interview_grace_incomplete_ms=3000,
        interview_grace_command_ms=800,
        interview_grace_thinking_ms=20000,
    )
    agg = TurnAggregator(s, clock=lambda: 0.0)

    agg.add_fragment("let me think", now=0.0)
    p0 = agg.poll(now=0.0)
    assert p0.state == "holding"
    assert p0.ack_thinking is True
    assert p0.grace_ms == pytest.approx(20000.0)
    assert p0.deadline == pytest.approx(20.0)

    # Second poll does not re-emit ack_thinking
    p1 = agg.poll(now=2.0)
    assert p1.state == "holding"
    assert p1.ack_thinking is False

    # Second thinking fragment still does not re-emit ack_thinking
    agg.add_fragment("one second", now=4.0)
    p2 = agg.poll(now=4.0)
    assert p2.ack_thinking is False
    assert p2.deadline == pytest.approx(24.0)

    # Resume with real answer 6 s after first fragment
    agg.add_fragment("It verifies the JWT token and returns 401 when invalid.", now=6.0)
    p3 = agg.poll(now=6.0)
    assert p3.state == "holding"
    assert p3.completeness is not None and p3.completeness.kind == "complete"
    assert p3.deadline == pytest.approx(6.7)
    ready = agg.poll(now=6.7)
    assert ready.state == "ready"
    assert ready.timed_out_thinking is False

    # Thinking-only timeout -> timed_out_thinking=True
    agg2 = TurnAggregator(s, clock=lambda: 0.0)
    agg2.add_fragment("let me think", now=10.0)
    assert agg2.poll(now=10.0).ack_thinking is True
    timeout_poll = agg2.poll(now=30.0)
    assert timeout_poll.state == "ready"
    assert timeout_poll.timed_out_thinking is True


def test_aggregator_hard_caps_normal_and_thinking() -> None:
    s = Settings(
        interview_grace_incomplete_ms=5000,
        interview_grace_thinking_ms=20000,
    )
    # Normal mode caps at 25 s
    agg = TurnAggregator(s, clock=lambda: 0.0)
    agg.add_fragment("We start by", now=0.0)
    for t in (4.0, 8.0, 12.0, 16.0, 20.0, 24.0):
        agg.on_speech_start(now=t)
    assert agg.poll(now=24.9).state == "holding"
    assert agg.poll(now=HARD_CAP_NORMAL_S).state == "ready"

    # Thinking mode caps at 45 s
    agg_t = TurnAggregator(s, clock=lambda: 0.0)
    agg_t.add_fragment("let me think", now=0.0)
    for t in (15.0, 30.0, 40.0):
        agg_t.on_speech_start(now=t)
    assert agg_t.poll(now=44.9).state == "holding"
    p_cap = agg_t.poll(now=HARD_CAP_THINKING_S)
    assert p_cap.state == "ready"
    assert p_cap.timed_out_thinking is True
