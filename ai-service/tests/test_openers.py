import random

from app.voice.openers import BLIND_SAFE_OPENERS, OPENER_POOLS, choose_opener, extract_opener


def test_opener_pools_are_blind_safe_only() -> None:
    """Every state pool uses strictly blind-safe openers with no agreement/disagreement."""
    expected = {"Hm.", "Okay.", "Mm.", "Alright.", "So,", ""}
    assert set(BLIND_SAFE_OPENERS) == expected
    for state, pool in OPENER_POOLS.items():
        assert set(pool) == expected, f"Non-blind-safe entry in {state} pool: {pool}"
        assert "Sorry," not in pool
        assert "Got it." not in pool
        assert "Hold on," not in pool
        assert "Okay, but" not in pool


def test_choose_opener_excludes_last_two_assistant_openers() -> None:
    """Opener selection never repeats either of the last 2 recorded openers."""
    rng = random.Random(42)
    history = ["Hm.", "Okay.", "Mm."]
    for _ in range(50):
        picked = choose_opener("CLARIFY", history, rng=rng)
        assert picked in OPENER_POOLS["CLARIFY"]
        assert picked not in {"Okay.", "Mm."}


def test_choose_opener_excludes_empty_opener_when_recent() -> None:
    """Empty (no-opener) turns are tracked and avoided like word openers."""
    rng = random.Random(7)
    history = ["", "Alright."]
    for _ in range(30):
        picked = choose_opener("EDGE_CASE", history, rng=rng)
        assert picked in {"Hm.", "Okay.", "Mm.", "So,"}


def test_extract_opener_skips_leading_supportive_clause() -> None:
    """Leading 'That's fine.' / 'That is fine.' is skipped before matching opener."""
    assert extract_opener("That's fine. Mm. What happens on retry?") == "Mm."
    assert extract_opener("That is fine. Hm. How do you verify it?") == "Hm."
    assert extract_opener("That's fine. What happens on retry?") == ""
    assert extract_opener("So, why mount it there?") == "So,"
    assert extract_opener("Alright. Next question?") == "Alright."
    assert extract_opener("okay. What happens on retry?") == "Okay."
    assert extract_opener("What happens if Stripe retries?") == ""
    assert extract_opener("Okayish question?") == ""
