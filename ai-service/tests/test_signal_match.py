import pytest

from app.interview.signal_match import match_signals


@pytest.mark.parametrize(
    ("answer", "signals", "expected_hits"),
    [
        (
            "I use jwt dot verify with the secret from the environment",
            ["verifies JWT with secret"],
            [True],
        ),
        (
            "We persist each user account inside MongoDB and validate tokens",
            ["stores user in database", "verifies JWT token"],
            [True, True],
        ),
        (
            "We check request quota and return a 429 exception when exceeded",
            ["compares request count against limit", "returns 429 error when exceeded"],
            [False, True],
        ),
        (
            "It verifies the signatur before saving cookies",  # edit distance 1 on 6+ char word
            ["verifies signature cookie"],
            [True],
        ),
        (
            "The frontend renders buttons in blue and shows a loading spinner.",
            ["verifies JWT with secret", "stores tasks in MongoDB"],
            [False, False],
        ),
        (
            "We use express middleware",
            ["express routes handle requests"],  # 3 content tokens (express, rout, handl, request)
            [False],
        ),
        (
            "We validate cookies and return exceptions on auth failure.",
            ["cookie check", "returns error on failure"],
            [True, True],
        ),
    ],
)
def test_match_signals_table(
    answer: str,
    signals: list[str],
    expected_hits: list[bool],
) -> None:
    res = match_signals(answer, signals)
    assert res.hits == expected_hits
    expected_cov = round(sum(expected_hits) / len(expected_hits), 4)
    assert res.coverage == expected_cov
    # Indexes only — never leak text.
    assert set(res.model_dump().keys()) == {"hits", "coverage"}
    assert res.hit_indexes == [i for i, h in enumerate(expected_hits) if h]


def test_match_signals_empty_cases() -> None:
    assert match_signals("anything", []).hits == []
    assert match_signals("anything", []).coverage == 0.0
    assert match_signals("", ["verifies JWT token"]).hits == [False]
    assert match_signals("jwt", ["   "]).hits == [False]
