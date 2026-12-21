import random

from app.voice.openers import BLIND_SAFE_OPENERS, OPENER_POOLS, choose_opener, extract_opener


def test_opener_pools_are_blind_safe_only() -> None:
    """Every state pool uses the confirmed filler-free blind-safe opener set."""
    expected = {"Okay.", "Alright.", "So,", "Okay, so", "Let's see.", ""}
    assert set(BLIND_SAFE_OPENERS) == expected
    for state, pool in OPENER_POOLS.items():
        assert set(pool) == expected, f"Unexpected entry in {state} pool: {pool}"
        assert "Hm." not in pool
        assert "Mm." not in pool
        assert "Sorry," not in pool
        assert "Got it." not in pool
        assert "Hold on," not in pool
        assert "Okay, but" not in pool


def test_choose_opener_excludes_last_two_assistant_openers() -> None:
    """Opener selection never repeats either of the last 2 recorded openers."""
    rng = random.Random(42)
    history = ["Okay.", "Alright.", "So,"]
    for _ in range(50):
        picked = choose_opener("CLARIFY", history, rng=rng)
        assert picked in OPENER_POOLS["CLARIFY"]
        assert picked not in {"Alright.", "So,"}


def test_choose_opener_excludes_empty_opener_when_recent() -> None:
    """Empty (no-opener) turns are tracked and avoided like word openers."""
    rng = random.Random(7)
    history = ["", "Alright."]
    for _ in range(30):
        picked = choose_opener("EDGE_CASE", history, rng=rng)
        assert picked in {"Okay.", "So,", "Okay, so", "Let's see."}


def test_extract_opener_skips_leading_supportive_clause_and_prefers_longest() -> None:
    """Leading 'That's fine.' is skipped and multi-word openers match before prefixes."""
    assert extract_opener("That's fine. Okay, so why mount it there?") == "Okay, so"
    assert extract_opener("That is fine. Let's see. How do you verify it?") == "Let's see."
    assert extract_opener("That's fine. What happens on retry?") == ""
    assert extract_opener("So, why mount it there?") == "So,"
    assert extract_opener("Alright. Next question?") == "Alright."
    assert extract_opener("okay. What happens on retry?") == "Okay."
    assert extract_opener("What happens if Stripe retries?") == ""
    assert extract_opener("Okayish question?") == ""
