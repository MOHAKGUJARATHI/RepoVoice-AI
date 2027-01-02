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
ATTENTION_ACK_POOL: tuple[str, ...] = (
    "Yes, I can hear you.",
    "I'm here.",
)
SKIP_ACK_POOL: tuple[str, ...] = (
    "Okay, no problem.",
    "Got it, let's move ahead.",
)
ACK_THINKING_POOL: tuple[str, ...] = (
    "Sure, take your time.",
    "Take a second, go ahead.",
    "No rush, think it through.",
)
CONFIRM_END_POOL: tuple[str, ...] = (
    "Do you want to end the interview here?",
    "Would you like to wrap up the interview now?",
)
WRAP_UP_HINT_POOL: tuple[str, ...] = (
    "Let me know if you'd rather wrap up, otherwise here's the next one.",
    "We can wrap up anytime if you prefer, otherwise let's try the next topic.",
)
GENERIC_FOLLOWUP_POOL: tuple[str, ...] = (
    "Can you say a bit more about that?",
    "Can you take me through that step by step?",
    "What happens next in that flow?",
    "Can you give me a concrete example from your code?",
)
NUDGE_POOL: tuple[str, ...] = (
    "Take your time.",
    "No hurry.",
    "Take your time, there's no rush.",
)
NUDGE2_POOL: tuple[str, ...] = (
    "Whenever you're ready.",
    "Feel free to think out loud.",
    "No pressure, take your time.",
)
MOVE_ON_POOL: tuple[str, ...] = (
    "Okay, let's move forward.",
    "Alright, let's move forward.",
    "Okay, no problem. Let's move forward.",
)
APOLOGY_POOL: tuple[str, ...] = (
    "Sorry for interrupting, please continue.",
    "Sorry, please go ahead.",
    "Oh, sorry about that. Please continue.",
    "Sorry to cut in, go ahead.",
)
INTERRUPT_PREFIX_POOL: tuple[str, ...] = (
    "Thanks, sorry for cutting in earlier.",
    "Sorry for cutting in earlier, thanks.",
)
SILENCE_REPEAT_PREFIX_POOL: tuple[str, ...] = (
    "Let me repeat the question.",
    "I'll repeat that question.",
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

    def attention_ack(self) -> str:
        return self._pick("attention_ack", ATTENTION_ACK_POOL)

    def skip_ack(self) -> str:
        return self._pick("skip_ack", SKIP_ACK_POOL)

    def ack_thinking(self) -> str:
        return self._pick("ack_thinking", ACK_THINKING_POOL)

    def confirm_end(self) -> str:
        return self._pick("confirm_end", CONFIRM_END_POOL)

    def wrap_up_hint(self) -> str:
        return self._pick("wrap_up_hint", WRAP_UP_HINT_POOL)

    def generic_followup(self) -> str:
        return self._pick("generic_followup", GENERIC_FOLLOWUP_POOL)

    def nudge(self) -> str:
        return self._pick("nudge", NUDGE_POOL)

    def nudge2(self) -> str:
        return self._pick("nudge2", NUDGE2_POOL)

    def move_on(self) -> str:
        return self._pick("move_on", MOVE_ON_POOL)

    def apology(self) -> str:
        return self._pick("apology", APOLOGY_POOL)

    def interrupt_prefix(self) -> str:
        return self._pick("interrupt_prefix", INTERRUPT_PREFIX_POOL)

    def silence_repeat_prefix(self) -> str:
        return self._pick("silence_repeat_prefix", SILENCE_REPEAT_PREFIX_POOL)
