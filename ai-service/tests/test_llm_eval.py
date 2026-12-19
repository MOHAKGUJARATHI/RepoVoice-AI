from scripts.llm_eval import compute_pass_rates, evaluate_reply


def test_evaluate_reply_passes_clean_human_reply() -> None:
    """Clean spoken question passes all automated checks."""
    reply = "Hm. How does verifyWebhookSignature stop timing leaks without fixed-length bytes?"
    checks = evaluate_reply(reply, max_words=35)
    assert all(checks.values())


def test_evaluate_reply_flags_each_violation() -> None:
    """Each check catches its targeted quality violation."""
    bad = (
        "You said certainly delve into src/routes/webhooks.ts? "
        "And **why** did you do that? " + " ".join(["word"] * 35)
    )
    checks = evaluate_reply(bad, max_words=35)
    assert checks["one_question_mark"] is False
    assert checks["word_count_ok"] is False
    assert checks["no_banned_phrases"] is False
    assert checks["no_restating_opener"] is False
    assert checks["no_path_separator"] is False
    assert checks["no_markdown"] is False


def test_compute_pass_rates() -> None:
    """Pass rates calculate per-check fractions accurately."""
    r1 = evaluate_reply("Right. What happens if Stripe retries that event?", max_words=35)
    r2 = evaluate_reply("You said yes. What happens?", max_words=35)
    rates = compute_pass_rates([r1, r2])
    assert rates["one_question_mark"] == 1.0
    assert rates["no_restating_opener"] == 0.5
    assert compute_pass_rates([])["one_question_mark"] == 0.0
