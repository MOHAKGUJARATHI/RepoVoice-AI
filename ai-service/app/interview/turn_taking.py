"""Pure turn-taking completeness assessment and fragment aggregator (no I/O, no LLM)."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, ConfigDict

from app.config import Settings

CompletenessKind = Literal["complete", "medium", "incomplete", "thinking"]
AggregatorState = Literal["idle", "holding", "ready"]

HARD_CAP_NORMAL_S = 25.0
HARD_CAP_THINKING_S = 45.0
COMMAND_GRACE_MAX_WORDS = 6

_COMMAND_INTENTS: frozenset[str] = frozenset(
    {"repeat_request", "clarify_request", "skip_request", "finish_request"}
)
_SHORT_NON_ANSWER_INTENTS: frozenset[str] = frozenset({"dont_know", "ack_only"})

_THINKING_PHRASES = (
    r"let\s+me\s+think(?:\s+for\s+a\s+(?:sec|second|moment|minute))?"
    r"|let\s+me\s+recall"
    r"|let\s+me\s+remember"
    r"|give\s+me\s+a\s+(?:sec|second|moment|minute)"
    r"|one\s+(?:sec|second|moment)"
    r"|just\s+a\s+(?:sec|second|moment)"
    r"|hold\s+on(?:\s+a\s+(?:sec|second|moment))?"
    r"|wait\s+a\s+(?:sec|second|moment|minute)"
)

_LEADING_FILLER_RE = re.compile(
    r"^(?:(?:um+|uh+|hmm+|hm+|mm+|okay|ok|alright|well|yeah|so)[,.\s]+)+",
    re.IGNORECASE,
)

_THINKING_ONLY_RE = re.compile(
    rf"^(?:{_THINKING_PHRASES}|wait|um+|uh+|hmm+|hm+|mm+)(?:\s+please)?[\s,.!?…]*$",
    re.IGNORECASE,
)

_THINKING_PREFIX_RE = re.compile(
    rf"^(?:(?:um+|uh+|hmm+|hm+|mm+|okay|ok|alright|well|yeah)[,.\s]+)*"
    rf"(?:{_THINKING_PHRASES})(?:[,.\s!?…]+|$)",
    re.IGNORECASE,
)

_THINKING_FILLER_ONLY_RE = re.compile(r"^(?:um+|uh+|hmm+|hm+|mm+)[\s,.!?…]*$", re.IGNORECASE)
_THINKING_WAIT_ONLY_RE = re.compile(r"^wait[\s,.!?…]*$", re.IGNORECASE)

_CONNECTOR_WORDS: frozenset[str] = frozenset(
    {
        "and",
        "but",
        "so",
        "because",
        "then",
        "also",
        "like",
        "or",
        "if",
        "when",
        "that",
        "which",
        "the",
        "a",
        "an",
        "to",
        "of",
        "with",
        "for",
        "um",
        "uh",
        "umm",
        "hmm",
        "hm",
        "basically",
        "actually",
    }
)

_CONNECTOR_PHRASES: tuple[str, ...] = (
    "i mean",
    "you know",
    "kind of",
    "sort of",
)

_TRAILING_HEDGE_RE = re.compile(
    r"\b(?:i\s+think|maybe|i\s+guess|probably|perhaps)\s*[.!?]+\s*$",
    re.IGNORECASE,
)

_TERMINAL_PUNCT_RE = re.compile(r"[.!?]+$")
_TRAILING_ELLIPSIS_RE = re.compile(r"(?:\.{3}|…)$")
_WORD_RE = re.compile(r"[A-Za-z0-9']+(?:\.[A-Za-z0-9_]+)*")


class Completeness(BaseModel):
    """Turn completeness classification with reason code."""

    model_config = ConfigDict(extra="forbid")

    kind: CompletenessKind
    reason: str


class TurnPoll(BaseModel):
    """Result of polling TurnAggregator at a monotonic timestamp."""

    model_config = ConfigDict(extra="forbid")

    state: AggregatorState
    deadline: float | None = None
    merged_text: str = ""
    completeness: Completeness | None = None
    held_ms: float = 0.0
    grace_ms: float = 0.0
    fragments_count: int = 0
    ack_thinking: bool = False
    timed_out_thinking: bool = False
    last_fragment_ts: float | None = None


def strip_leading_thinking(text: str) -> str:
    """Strip standalone leading thinking cues when substantive text follows."""
    stripped = text.strip()
    if not stripped:
        return ""
    current = stripped
    while True:
        match = _THINKING_PREFIX_RE.match(current)
        if match is None:
            break
        remainder = current[match.end() :].strip()
        if not remainder:
            return current
        current = remainder
    return current


def _extract_words(text: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(text)]


def _ends_with_connector(words: list[str]) -> bool:
    if not words:
        return False
    if words[-1] in _CONNECTOR_WORDS:
        return True
    if len(words) >= 2:
        tail_two = f"{words[-2]} {words[-1]}"
        if tail_two in _CONNECTOR_PHRASES:
            return True
    return False


def assess_completeness(text: str) -> Completeness:
    """Assess whether an utterance sounds thinking, incomplete, medium, or complete.

    The trailing connector/filler rule applies only when there is no terminal
    punctuation, or when the text ends with a comma or ellipsis. Sentences ending
    with `.`, `?`, or `!` are classified as `complete` or `medium` by word count.
    """
    raw = text.strip()
    if not raw:
        return Completeness(kind="incomplete", reason="empty")

    if _THINKING_FILLER_ONLY_RE.match(raw):
        return Completeness(kind="thinking", reason="thinking_filler")
    if _THINKING_WAIT_ONLY_RE.match(raw):
        return Completeness(kind="thinking", reason="thinking_wait")

    without_fillers = _LEADING_FILLER_RE.sub("", raw).strip()
    if _THINKING_ONLY_RE.match(raw) or (
        without_fillers and _THINKING_ONLY_RE.match(without_fillers)
    ):
        return Completeness(kind="thinking", reason="thinking_phrase")

    effective = strip_leading_thinking(raw)
    if _THINKING_ONLY_RE.match(effective):
        return Completeness(kind="thinking", reason="thinking_phrase")

    if _TRAILING_ELLIPSIS_RE.search(effective):
        return Completeness(kind="incomplete", reason="trailing_ellipsis")
    if effective.endswith(","):
        return Completeness(kind="incomplete", reason="trailing_comma")

    words = _extract_words(effective)
    word_count = len(words)
    has_terminal = _TERMINAL_PUNCT_RE.search(effective) is not None

    if not has_terminal:
        if _ends_with_connector(words):
            return Completeness(kind="incomplete", reason="trailing_connector")
        if word_count >= 15:
            return Completeness(kind="medium", reason="long_unpunctuated")
        if word_count < 4:
            return Completeness(kind="incomplete", reason="short_no_punctuation")
        return Completeness(kind="incomplete", reason="no_punctuation")

    if _TRAILING_HEDGE_RE.search(effective):
        return Completeness(kind="medium", reason="trailing_hedge")
    if word_count < 8:
        return Completeness(kind="medium", reason="short_punctuated")
    return Completeness(kind="complete", reason="complete_sentence")


class TurnAggregator:
    """Aggregates STT fragments across thinking pauses with configurable grace windows."""

    def __init__(
        self,
        settings: Settings,
        clock: Callable[[], float] | None = None,
        pending_confirm_end_fn: Callable[[], bool] | None = None,
    ) -> None:
        self._settings = settings
        self._clock = clock if clock is not None else time.monotonic
        self._pending_confirm_end_fn = pending_confirm_end_fn
        self._fragments: list[str] = []
        self._first_fragment_ts: float | None = None
        self._last_activity_ts: float | None = None
        self._last_fragment_ts: float | None = None
        self._deadline: float | None = None
        self._applied_grace_s: float = 0.0
        self._completeness: Completeness | None = None
        self._speech_active = False
        self._thinking_seen_in_turn = False
        self._ack_thinking_pending = False
        self._in_thinking_mode = False

    def _grace_seconds(self, kind: CompletenessKind) -> float:
        ms_map: dict[CompletenessKind, int] = {
            "complete": self._settings.interview_grace_complete_ms,
            "medium": self._settings.interview_grace_medium_ms,
            "incomplete": self._settings.interview_grace_incomplete_ms,
            "thinking": self._settings.interview_grace_thinking_ms,
        }
        return max(0.0, float(ms_map[kind]) / 1000.0)

    def _is_command_grace_eligible(
        self,
        merged: str,
        comp: Completeness,
        *,
        pending_confirm_end: bool,
    ) -> bool:
        if comp.kind == "thinking":
            return False
        from app.interview.intents import classify_turn, is_no_like, is_yes_like

        if pending_confirm_end and (is_yes_like(merged) or is_no_like(merged)):
            return True

        cls = classify_turn(merged)
        if cls.intent in _COMMAND_INTENTS:
            return True

        if cls.intent in _SHORT_NON_ANSWER_INTENTS:
            words = _extract_words(merged)
            if len(words) <= COMMAND_GRACE_MAX_WORDS and not _ends_with_connector(words):
                return True

        return False

    def _effective_grace_seconds(
        self,
        merged: str,
        comp: Completeness,
        *,
        pending_confirm_end: bool,
    ) -> float:
        base_s = self._grace_seconds(comp.kind)
        if self._is_command_grace_eligible(
            merged, comp, pending_confirm_end=pending_confirm_end
        ):
            cmd_s = max(0.0, float(self._settings.interview_grace_command_ms) / 1000.0)
            return min(base_s, cmd_s)
        return base_s

    def _hard_cap_ts(self) -> float | None:
        if self._first_fragment_ts is None:
            return None
        cap_s = HARD_CAP_THINKING_S if self._in_thinking_mode else HARD_CAP_NORMAL_S
        return self._first_fragment_ts + cap_s

    @property
    def is_holding(self) -> bool:
        return bool(self._fragments)

    @property
    def pending_completeness(self) -> Completeness | None:
        return self._completeness

    def add_fragment(
        self,
        text: str,
        now: float | None = None,
        *,
        pending_confirm_end: bool | None = None,
    ) -> None:
        """Append one UtteranceComplete fragment and recompute hold deadline on merged text."""
        stripped = text.strip()
        if not stripped:
            return
        ts = self._clock() if now is None else now
        if not self._fragments:
            self._first_fragment_ts = ts
            self._thinking_seen_in_turn = False
            self._ack_thinking_pending = False
            self._in_thinking_mode = False

        self._fragments.append(stripped)
        self._last_activity_ts = ts
        self._last_fragment_ts = ts
        self._speech_active = False

        merged = " ".join(self._fragments)
        comp = assess_completeness(merged)
        self._completeness = comp

        if comp.kind == "thinking":
            self._in_thinking_mode = True
            if not self._thinking_seen_in_turn:
                self._thinking_seen_in_turn = True
                self._ack_thinking_pending = True

        confirm_active = (
            pending_confirm_end
            if pending_confirm_end is not None
            else (
                self._pending_confirm_end_fn()
                if self._pending_confirm_end_fn is not None
                else False
            )
        )
        grace_s = self._effective_grace_seconds(
            merged, comp, pending_confirm_end=confirm_active
        )
        self._applied_grace_s = grace_s
        hard_cap = self._hard_cap_ts()
        assert hard_cap is not None
        self._deadline = min(hard_cap, ts + grace_s)

    def on_speech_start(self, now: float | None = None) -> None:
        """Record resumed speech and cancel any pending turn finalization."""
        if not self._fragments:
            return
        ts = self._clock() if now is None else now
        self._speech_active = True
        self._last_activity_ts = ts
        hard_cap = self._hard_cap_ts()
        if hard_cap is not None and self._completeness is not None:
            self._deadline = min(hard_cap, ts + self._applied_grace_s)

    def on_interim(self, now: float | None = None) -> None:
        """Record active interim transcript and extend the hold deadline."""
        if not self._fragments:
            return
        ts = self._clock() if now is None else now
        self._speech_active = True
        self._last_activity_ts = ts
        hard_cap = self._hard_cap_ts()
        if hard_cap is not None and self._completeness is not None:
            self._deadline = min(hard_cap, ts + self._applied_grace_s)

    def poll(self, now: float | None = None) -> TurnPoll:
        """Poll aggregator state; returns ready once per turn and then resets to idle."""
        if not self._fragments or self._first_fragment_ts is None or self._completeness is None:
            return TurnPoll(state="idle")

        ts = self._clock() if now is None else now
        hard_cap = self._hard_cap_ts()
        assert hard_cap is not None
        base_deadline = self._deadline if self._deadline is not None else hard_cap
        effective_deadline = min(base_deadline, hard_cap)

        ack = False
        if self._ack_thinking_pending:
            ack = True
            self._ack_thinking_pending = False

        held_ms = round(max(0.0, (ts - self._first_fragment_ts) * 1000.0), 2)
        grace_ms = round(self._applied_grace_s * 1000.0, 2)
        frag_count = len(self._fragments)
        merged = " ".join(self._fragments)
        comp = self._completeness
        last_frag_ts = self._last_fragment_ts

        is_ready = (ts + 1e-9 >= hard_cap) or (
            not self._speech_active and ts + 1e-9 >= effective_deadline
        )
        if is_ready:
            timed_out_thinking = comp.kind == "thinking"
            self.reset()
            return TurnPoll(
                state="ready",
                deadline=None,
                merged_text=merged,
                completeness=comp,
                held_ms=held_ms,
                grace_ms=grace_ms,
                fragments_count=frag_count,
                ack_thinking=ack,
                timed_out_thinking=timed_out_thinking,
                last_fragment_ts=last_frag_ts,
            )

        reported_deadline = hard_cap if self._speech_active else effective_deadline
        return TurnPoll(
            state="holding",
            deadline=reported_deadline,
            merged_text=merged,
            completeness=comp,
            held_ms=held_ms,
            grace_ms=grace_ms,
            fragments_count=frag_count,
            ack_thinking=ack,
            timed_out_thinking=False,
            last_fragment_ts=last_frag_ts,
        )

    def reset(self) -> None:
        """Discard any pending fragments and timers."""
        self._fragments.clear()
        self._first_fragment_ts = None
        self._last_activity_ts = None
        self._last_fragment_ts = None
        self._deadline = None
        self._applied_grace_s = 0.0
        self._completeness = None
        self._speech_active = False
        self._thinking_seen_in_turn = False
        self._ack_thinking_pending = False
        self._in_thinking_mode = False
