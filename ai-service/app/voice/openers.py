import random
import re
from collections.abc import Sequence

from app.voice.reply_parser import ReplyState

# Blind-safe openers spoken before the LLM finishes (no fillers or agreement/disagreement).
BLIND_SAFE_OPENERS: tuple[str, ...] = (
    "Okay.",
    "Alright.",
    "So,",
    "Okay, so",
    "Let's see.",
    "",
)

OPENER_POOLS: dict[ReplyState, tuple[str, ...]] = {
    "CLARIFY": BLIND_SAFE_OPENERS,
    "EDGE_CASE": BLIND_SAFE_OPENERS,
    "TRADE_OFF": BLIND_SAFE_OPENERS,
    "SCALE_STRESS": BLIND_SAFE_OPENERS,
    "PIVOT": BLIND_SAFE_OPENERS,
}

# Longest-first matching so "Okay, so" matches before "Okay.".
KNOWN_OPENERS: tuple[str, ...] = tuple(
    sorted(
        {opener for pool in OPENER_POOLS.values() for opener in pool if opener},
        key=len,
        reverse=True,
    )
)

_LEADING_SUPPORT_RE = re.compile(
    r"^\s*that(?:'s|\s+is)\s+fine[.!,]?\s*",
    re.IGNORECASE,
)


def choose_opener(
    state: ReplyState,
    history: Sequence[str],
    *,
    rng: random.Random | None = None,
) -> str:
    """Pick a blind-safe opener not used in the last 2 assistant replies."""
    pool = OPENER_POOLS[state]
    recent = set(history[-2:])
    candidates = [opener for opener in pool if opener not in recent]
    if not candidates:
        candidates = list(pool)
    chooser = rng if rng is not None else random
    return chooser.choice(candidates)


def extract_opener(reply_text: str) -> str:
    """Return the matched canonical opener at the start of reply_text, or '' for none."""
    stripped = _LEADING_SUPPORT_RE.sub("", reply_text.lstrip(), count=1)
    lowered = stripped.lower()
    for opener in KNOWN_OPENERS:
        op_lower = opener.lower()
        if lowered == op_lower or lowered.startswith(f"{op_lower} "):
            return opener
    return ""
