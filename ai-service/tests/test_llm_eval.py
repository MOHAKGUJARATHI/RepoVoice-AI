from app.voice.llm_client import LlmUnavailableError
from app.voice.sample_node import SAMPLE_WEBHOOK_NODE
from scripts.llm_eval import (
    CHECK_NAMES,
    check_no_answer_leak,
    check_no_you_mentioned,
    check_opener_diversity,
    check_supportive_only_for_nonanswer,
    compute_pass_rates,
    evaluate_reply,
    find_leaked_signal_phrases,
    format_error_reason,
    is_rate_limited,
)


def test_evaluate_reply_passes_clean_human_reply() -> None:
    """Clean spoken question passes all automated checks."""
    reply = "Hm. How does verifyWebhookSignature handle a malformed signature header?"
    checks = evaluate_reply(
        reply,
        max_words=35,
        candidate_answer="For security.",
        expected_signals=SAMPLE_WEBHOOK_NODE.expected_signals,
    )
    assert all(checks.values())


def test_evaluate_reply_flags_each_violation() -> None:
    """Each check catches its targeted quality violation."""
    bad = (
        "You said certainly delve into src/routes/webhooks.ts? "
        "And **why** did you skip timestamp tolerance and replay attacks? "
        + " ".join(["word"] * 35)
    )
    checks = evaluate_reply(
        bad,
        max_words=35,
        candidate_answer="For security.",
        expected_signals=SAMPLE_WEBHOOK_NODE.expected_signals,
    )
    assert checks["one_question_mark"] is False
    assert checks["word_count_ok"] is False
    assert checks["no_banned_phrases"] is False
    assert checks["no_restating_opener"] is False
    assert checks["no_path_separator"] is False
    assert checks["no_markdown"] is False
    assert checks["no_answer_leak"] is False


def test_no_answer_leak_ignores_candidate_terms_and_substrings() -> None:
    """Candidate-mentioned phrases and overlapping substrings do not falsely trip the check."""
    signals = SAMPLE_WEBHOOK_NODE.expected_signals
    # Two new phrases -> leak
    assert (
        check_no_answer_leak(
            "Why check timestamp tolerance to stop replay attacks?",
            "For security.",
            signals,
        )
        is False
    )
    # One phrase already in candidate answer -> only one new phrase -> allowed
    assert (
        check_no_answer_leak(
            "Why check timestamp tolerance to stop replay attacks?",
            "I verify timestamp tolerance.",
            signals,
        )
        is True
    )
    # Overlapping substring ("constant-time" inside "constant-time comparison") counts as one
    leaked = find_leaked_signal_phrases(
        "Why use constant-time comparison here?",
        "For security.",
        signals,
    )
    assert leaked == ["constant-time comparison"]
    assert check_no_answer_leak("Why use constant-time comparison here?", "For security.", signals)


def test_check_opener_diversity() -> None:
    """No single opener may exceed 40% of replies."""
    ok, share, counts = check_opener_diversity(["Hm.", "Okay.", "Mm.", "Sorry,", ""])
    assert ok is True
    assert share == 0.2
    assert counts["<none>"] == 1

    bad, bad_share, _ = check_opener_diversity(["Hm.", "Hm.", "Hm.", "Okay.", ""])
    assert bad is False
    assert bad_share == 0.6

    empty_ok, empty_share, empty_counts = check_opener_diversity([])
    assert empty_ok is False
    assert empty_share == 0.0
    assert empty_counts == {}


def test_compute_pass_rates_counts_errors_in_total_runs() -> None:
    """Pass rates divide by total_runs when provided so errors count as failures."""
    r1 = evaluate_reply("What happens if Stripe retries that event?", max_words=35)
    r2 = evaluate_reply("You said yes. What happens?", max_words=35)
    rates = compute_pass_rates([r1, r2], total_runs=4)
    assert rates["one_question_mark"] == 0.5
    assert rates["no_restating_opener"] == 0.25
    assert compute_pass_rates([], total_runs=4)["one_question_mark"] == 0.0


def test_error_reason_and_rate_limit_helpers() -> None:
    """Structured LlmUnavailableError reasons surface cleanly for eval reporting."""
    err = LlmUnavailableError(
        "failed",
        reasons=("groq:m1=http_429(retry_after=5.0s)",),
        retry_after_seconds=5.0,
    )
    assert format_error_reason(err) == "groq:m1=http_429(retry_after=5.0s)"
    assert is_rate_limited(err) is True
    other = LlmUnavailableError("down", reasons=("groq:m1=http_503",))
    assert is_rate_limited(other) is False
    assert format_error_reason(RuntimeError("boom")) == "RuntimeError"


def test_supportive_only_for_nonanswer() -> None:
    """'That's fine' / 'That is fine' is allowed only for non-answers."""
    assert "supportive_only_for_nonanswer" in CHECK_NAMES
    normal_answer = "I parse the JSON body first with express.json and then run HMAC checks."
    assert (
        check_supportive_only_for_nonanswer("That's fine. Why parse first?", normal_answer) is False
    )
    assert (
        check_supportive_only_for_nonanswer("That is fine. Why parse first?", normal_answer)
        is False
    )
    assert check_supportive_only_for_nonanswer("Why parse first?", normal_answer) is True
    assert (
        check_supportive_only_for_nonanswer("That's fine. What runs first?", "I don't know.")
        is True
    )
    assert check_supportive_only_for_nonanswer("That is fine. What runs first?", "yes") is True

    bad_checks = evaluate_reply(
        "That's fine. Why parse first?",
        max_words=35,
        candidate_answer=normal_answer,
        expected_signals=SAMPLE_WEBHOOK_NODE.expected_signals,
    )
    assert bad_checks["supportive_only_for_nonanswer"] is False


def test_no_you_mentioned_check() -> None:
    """Flag 'In your answer', 'you mentioned', 'you said', 'you asked' anywhere in reply."""
    assert "no_you_mentioned" in CHECK_NAMES
    assert check_no_you_mentioned("In your answer, why parse JSON first?") is False
    assert check_no_you_mentioned("Wait, you mentioned express.json - why?") is False
    assert check_no_you_mentioned("Earlier you said raw bytes stay intact?") is False
    assert check_no_you_mentioned("After you asked about HMAC, what broke?") is False
    assert check_no_you_mentioned("Why parse JSON before checking the signature?") is True
