import re

MAX_NON_ANSWER_WORDS = 4

_DONT_KNOW_RE = re.compile(
    r"\b(?:i\s+don'?t\s+know|no\s+idea|i'?m\s+not\s+sure|not\s+sure|no\s+clue)\b"
    r"|^\s*(?:please\s+)?(?:skip|pass)\b"
    r"|\b(?:let'?s|can\s+we|want\s+to)\s+(?:skip|pass)\b"
    r"|\bpass\s+on\s+this\b",
    re.IGNORECASE,
)


def is_non_answer(text: str) -> bool:
    """True when text is <= 4 words or matches a common don't-know / skip pattern."""
    stripped = text.strip()
    if len(stripped.split()) <= MAX_NON_ANSWER_WORDS:
        return True
    return _DONT_KNOW_RE.search(stripped) is not None
