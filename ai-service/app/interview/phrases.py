"""Code-controlled interviewer phrase pools with tone awareness and no-repeat selection."""

from __future__ import annotations

import random

SUPPORTIVE_POOL: tuple[str, ...] = (
    "That's okay.",
    "No worries.",
    "Fair enough.",
)
POSITIVE_TRANSITION_POOL: tuple[str, ...] = (
    "Good, let's look at another part.",
    "Nice, let's move on.",
    "Okay, good. Next topic.",
)
NEUTRAL_TRANSITION_POOL: tuple[str, ...] = (
    "Alright, let's move to another part.",
    "Okay, let's switch topics.",
    "Let's look at something else.",
)
REPEAT_PREFIX_POOL: tuple[str, ...] = (
    "Sure.",
    "Of course.",
)
SKIP_ACK_POOL: tuple[str, ...] = (
    "Okay, no problem.",
    "Got it, let's move ahead.",
)
PRAISE_WORDS: frozenset[str] = frozenset({"good", "nice", "great", "excellent", "perfect"})


def greeting(project_name: str | None = None) -> str:
    """Return a clean opening greeting with no fillers or ellipses."""
    if project_name and project_name.strip():
        return f"Hi, thanks for joining. Let's start with your {project_name.strip()}."
    return "Hi, thanks for joining. Let's get started."


def closing(project_name: str | None = None) -> str:
    """Return a neutral closing line with no fillers, praise words, or ellipses."""
    if project_name and project_name.strip():
        return (
            f"Thanks for walking through {project_name.strip()} with me today. "
            "That wraps up our interview."
        )
    return "Thanks for walking through your project with me today. That wraps up our interview."


class PhrasePicker:
    """Stateful phrase picker guaranteeing no immediate repeat within any pool."""

    def __init__(self, rng: random.Random | None = None) -> None:
        self._rng = rng if rng is not None else random.Random()
        self._last_index: dict[str, int] = {}

    def _pick(self, pool_name: str, pool: tuple[str, ...]) -> str:
        if len(pool) == 1:
            return pool[0]
        last = self._last_index.get(pool_name)
        choices = [i for i in range(len(pool)) if i != last]
        chosen = self._rng.choice(choices)
        self._last_index[pool_name] = chosen
        return pool[chosen]

    def supportive(self) -> str:
        return self._pick("supportive", SUPPORTIVE_POOL)

    def transition(self, *, positive: bool = False) -> str:
        if positive:
            return self._pick("transition_positive", POSITIVE_TRANSITION_POOL)
        return self._pick("transition_neutral", NEUTRAL_TRANSITION_POOL)

    def repeat_prefix(self) -> str:
        return self._pick("repeat_prefix", REPEAT_PREFIX_POOL)

    def skip_ack(self) -> str:
        return self._pick("skip_ack", SKIP_ACK_POOL)
