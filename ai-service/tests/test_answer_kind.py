import pytest

from app.voice.answer_kind import is_non_answer


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", True),
        ("yes", True),
        ("idk", True),
        ("For security.", True),
        ("I'm not quite sure", True),
        ("I don't know much about that", True),
        ("Honestly I have no idea how webhooks work", True),
        ("I am not sure how Express parses bodies", True),
        ("I have no clue about signature validation", True),
        ("Please skip this question for now", True),
        ("I want to pass on this one", True),
        (
            "I pass the raw Buffer to crypto.createHmac before parsing JSON.",
            False,
        ),
        (
            "I mount express.raw on the webhook route before express.json middleware runs.",
            False,
        ),
    ],
)
def test_is_non_answer_cases(text: str, expected: bool) -> None:
    """Short responses (<=4 words) and don't-know/skip phrases are flagged as non-answers."""
    assert is_non_answer(text) is expected
