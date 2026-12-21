import random

from app.voice.openers import OPENER_POOLS, choose_opener, extract_opener


def test_opener_pools_exclude_sorry() -> None:
    """'Sorry,' is removed from every state opener pool."""
    for state, pool in OPENER_POOLS.items():
        assert "Sorry," not in pool, f"Unexpected 'Sorry,' in {state} pool"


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
    history = ["", "Hold on,"]
    for _ in range(30):
        picked = choose_opener("EDGE_CASE", history, rng=rng)
        assert picked in {"Okay, but", "Hm."}


def test_choose_opener_state_pools_and_fallback() -> None:
    """All states return valid pool items; PIVOT uses its own pool."""
    rng = random.Random(1)
    assert choose_opener("PIVOT", ["Alright.", "Okay."], rng=rng) in {"Got it.", ""}
    assert choose_opener("TRADE_OFF", ["Hold on,", "Okay, but"], rng=rng) in {"Hm.", ""}
    assert choose_opener("SCALE_STRESS", [], rng=rng) in OPENER_POOLS["SCALE_STRESS"]


def test_extract_opener_skips_leading_supportive_clause() -> None:
    """Leading 'That's fine.' / 'That is fine.' is skipped before matching opener."""
    assert extract_opener("That's fine. Mm. What happens on retry?") == "Mm."
    assert extract_opener("That is fine. Hm. How do you verify it?") == "Hm."
    assert extract_opener("That's fine. What happens on retry?") == ""
    assert extract_opener("Okay, but what happens on retry?") == "Okay, but"
    assert extract_opener("okay. What happens on retry?") == "Okay."
    assert extract_opener("Hold on, why mount it there?") == "Hold on,"
    assert extract_opener("What happens if Stripe retries?") == ""
    assert extract_opener("Okayish question?") == ""
