"""Pure rule-based turn intent classifier for deterministic interview control."""

from __future__ import annotations

import re
from typing import Literal

from app.voice.answer_kind import is_non_answer

TurnIntent = Literal[
    "answer",
    "non_answer",
    "repeat_request",
    "clarify_request",
    "skip_request",
    "finish_request",
]

_FINISH_RE = re.compile(
    r"^\s*(?:please\s+|okay,?\s*|alright,?\s*)?"
    r"(?:end\s+the\s+interview|stop\s+the\s+interview|i(?:'d|\s+would)\s+like\s+to\s+stop"
    r"|i\s+want\s+to\s+stop|that'?s\s+all(?:\s+for\s+today|\s+from\s+me)?|i'?m\s+done"
    r"|we'?re\s+done)(?:\s+(?:now|here))?\s*[.!?]?\s*$",
    re.IGNORECASE,
)
_REPEAT_RE = re.compile(
    r"^\s*(?:sorry\??|pardon(?:\s+me)?\??|excuse\s+me\??|come\s+again\??)\s*$"
    r"|\b(?:can\s+you\s+repeat|could\s+you\s+repeat|please\s+repeat|repeat\s+that"
    r"|repeat\s+the\s+question|say\s+that\s+again|ask\s+that\s+again)\b",
    re.IGNORECASE,
)
_CLARIFY_RE = re.compile(
    r"\b(?:what\s+do\s+you\s+mean|can\s+you\s+rephrase|could\s+you\s+rephrase"
    r"|rephrase\s+that|i\s+didn'?t\s+understand|i\s+don'?t\s+understand"
    r"|could\s+you\s+clarify|can\s+you\s+clarify|clarify\s+that)\b",
    re.IGNORECASE,
)
_SKIP_RE = re.compile(
    r"^\s*(?:please\s+)?(?:skip|skip\s+this(?:\s+question)?|skip\s+it|pass|pass\s+on\s+this"
    r"|next\s+question|let'?s\s+move\s+on|move\s+on|i(?:'d|\s+would)\s+rather\s+not\s+answer"
    r"|prefer\s+not\s+to\s+answer)\s*[.!?]?\s*$"
    r"|\b(?:let'?s\s+move\s+on|next\s+question|i(?:'d|\s+would)\s+rather\s+not\s+answer)\b",
    re.IGNORECASE,
)


def classify_turn(text: str) -> TurnIntent:
    """Classify a candidate utterance into a deterministic TurnIntent."""
    stripped = text.strip()
    if not stripped:
        return "non_answer"
    if _FINISH_RE.search(stripped):
        return "finish_request"
    if _REPEAT_RE.search(stripped):
        return "repeat_request"
    if _CLARIFY_RE.search(stripped):
        return "clarify_request"
    if _SKIP_RE.search(stripped):
        return "skip_request"
    if is_non_answer(stripped):
        return "non_answer"
    return "answer"
