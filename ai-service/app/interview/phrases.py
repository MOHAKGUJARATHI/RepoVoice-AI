"""Code-controlled interviewer phrase pools with no-repeat selection (no fillers/ellipses)."""

from __future__ import annotations

import random

SUPPORTIVE_POOL: tuple[str, ...] = (
    "That's okay.",
    "No worries.",
    "Fair enough.",
)
TRANSITION_POOL: tuple[str, ...] = (
    "Alright, let's look at another part.",
    "Okay, moving on.",
    "Good, let's switch topics.",
)
REPEAT_PREFIX_POOL: tuple[str, ...] = (
    "Sure.",
    "Of course.",
)
SKIP_ACK_POOL: tuple[str, ...] = (
    "Okay, no problem.",
    "Got it, let's move ahead.",
)


def greeting(project_name: str | None = None) -> str:
    """Return a clean opening greeting with no fillers or ellipses."""
    if project_name and project_name.strip():
        return f"Hi, I'm ready to talk through your {project_name.strip()} project."
    return "Hi, I'm ready to talk through your project."


def closing(project_name: str | None = None) -> str:
    """Return a clean closing line with no fillers or ellipses."""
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

    def transition(self) -> str:
        return self._pick("transition", TRANSITION_POOL)

    def repeat_prefix(self) -> str:
        return self._pick("repeat_prefix", REPEAT_PREFIX_POOL)

    def skip_ack(self) -> str:
        return self._pick("skip_ack", SKIP_ACK_POOL)
