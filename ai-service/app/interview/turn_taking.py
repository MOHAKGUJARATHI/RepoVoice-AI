"""Pure turn-taking assessment, patience ladder, and fragment aggregator (no I/O, no LLM)."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.config import Settings

TurnKind = Literal["closed", "settled", "short", "open", "thinking"]
PatienceStage = Literal["none", "nudge1", "nudge2", "move_on"]
AggregatorState = Literal["idle", "holding", "ready"]

MAX_SETTLED_GRACE_MS = 3700
HARD_CAP_NORMAL_S = 25.0
HARD_CAP_THINKING_S = 45.0
COMMAND_GRACE_MAX_WORDS = 6
BARE_REPEAT_WINDOW_S = 6.0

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

_CLOSURE_TRAILING_RE = re.compile(
    r"(?:[,.;!\s]+|^)(?:"
    r"so\s+yeah\s+that'?s\s+it"
    r"|that\s+is\s+all\s+i\s+(?:have|know)(?:\s+for\s+(?:now|today|this))?"
    r"|that'?s\s+all\s+i\s+(?:have|know)(?:\s+for\s+(?:now|today|this))?"
    r"|that'?s\s+how\s+it\s+works"
    r"|i\s+think\s+that'?s\s+about\s+it"
    r"|that'?s\s+about\s+it"
    r"|that'?s\s+it|that\s+is\s+it"
    r"|that'?s\s+all(?:\s+for\s+(?:now|this))?|that\s+is\s+all"
    r"|nothing\s+more(?:\s+to\s+add)?|nothing\s+else(?:\s+to\s+add)?"
    r"|i\s+am\s+done|i'?m\s+done|done"
    r")[\s,.!?]*$",
    re.IGNORECASE,
)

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

_TERMINAL_PUNCT_RE = re.compile(r"[.!?]+$")
_TRAILING_ELLIPSIS_RE = re.compile(r"(?:\.{3}|…)$")
_WORD_RE = re.compile(r"[A-Za-z0-9']+(?:\.[A-Za-z0-9_]+)*")


def _empty_str_list() -> list[str]:
    return []


class TurnAssessment(BaseModel):
    """Structured turn-taking assessment for a merged candidate utterance."""

    model_config = ConfigDict(extra="forbid")

    kind: TurnKind
    grace_ms: int | None = None
    reasons: list[str] = Field(default_factory=_empty_str_list)


class TurnPoll(BaseModel):
    """Result of polling TurnAggregator at a monotonic timestamp."""

    model_config = ConfigDict(extra="forbid")

    state: AggregatorState
    deadline: float | None = None
    next_event: Literal["decide", "nudge1", "nudge2", "move_on"] | None = None
    patience_stage: PatienceStage = "none"
    merged_text: str = ""
    new_text: str = ""
    assessment: TurnAssessment | None = None
    held_ms: float = 0.0
    grace_ms: float | None = None
    fragments_count: int = 0
    ack_thinking: bool = False
    is_reopened: bool = False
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


def is_thinking_only(text: str) -> bool:
    """True when the utterance consists solely of a thinking cue or filler."""
    raw = text.strip()
    if not raw:
        return False
    if _THINKING_FILLER_ONLY_RE.match(raw) or _THINKING_WAIT_ONLY_RE.match(raw):
        return True
    without_fillers = _LEADING_FILLER_RE.sub("", raw).strip()
    if _THINKING_ONLY_RE.match(raw):
        return True
    if without_fillers and _THINKING_ONLY_RE.match(without_fillers):
        return True
    effective = strip_leading_thinking(raw)
    return _THINKING_ONLY_RE.match(effective) is not None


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


def assess_turn(
    text: str,
    peek_coverage: float | None = None,
    now: float = 0.0,
    *,
    last_fragment: str | None = None,
    settings: Settings | None = None,
    pending_confirm_end: bool = False,
    seconds_since_interviewer_ended: float | None = None,
) -> TurnAssessment:
    """Assess turn kind (closed|settled|short|open|thinking) and grace window in ms.

    Terminal punctuation is checked strictly on `last_fragment` (defaults to `text`).
    The connector/filler rule applies only without terminal punctuation or after a
    comma/ellipsis, so punctuated sentences like "I haven't worked on that." stay
    `short` or `settled`.
    """
    _ = now
    cfg = settings if settings is not None else Settings()
    patience = cfg.resolve_patience()
    raw = text.strip()
    if not raw:
        return TurnAssessment(kind="open", grace_ms=None, reasons=["empty"])

    tail = last_fragment.strip() if last_fragment is not None else raw

    # 1. Thinking cues (stay on patience ladder; never decide early).
    if is_thinking_only(raw):
        return TurnAssessment(kind="thinking", grace_ms=None, reasons=["thinking_cue"])

    # 2. Check explicit closure cue, command intent, confirm_end reply, or short non-answer.
    from app.interview.intents import (
        classify_turn,
        is_bare_repeat,
        is_no_like,
        is_yes_like,
    )

    if pending_confirm_end and (is_yes_like(raw) or is_no_like(raw)):
        return TurnAssessment(
            kind="closed",
            grace_ms=patience.grace_closed_ms,
            reasons=["confirm_end_reply"],
        )

    if (
        seconds_since_interviewer_ended is not None
        and seconds_since_interviewer_ended <= BARE_REPEAT_WINDOW_S
        and is_bare_repeat(raw)
    ):
        return TurnAssessment(
            kind="closed",
            grace_ms=patience.grace_closed_ms,
            reasons=["bare_repeat_command"],
        )

    cls = classify_turn(raw)
    if cls.intent in _COMMAND_INTENTS:
        return TurnAssessment(
            kind="closed",
            grace_ms=patience.grace_closed_ms,
            reasons=[f"command:{cls.intent}"],
        )

    if _CLOSURE_TRAILING_RE.search(tail) or cls.answer_closed:
        return TurnAssessment(
            kind="closed",
            grace_ms=patience.grace_closed_ms,
            reasons=["closure_cue"],
        )

    effective = strip_leading_thinking(raw)
    eff_words = _extract_words(effective)
    tail_words = _extract_words(tail)

    if (
        cls.intent in _SHORT_NON_ANSWER_INTENTS
        and len(eff_words) <= COMMAND_GRACE_MAX_WORDS
        and not _ends_with_connector(tail_words)
    ):
        return TurnAssessment(
            kind="closed",
            grace_ms=patience.grace_closed_ms,
            reasons=[f"short_{cls.intent}"],
        )

    # 3. Terminal punctuation & trailing connector check on LAST fragment only.
    if _TRAILING_ELLIPSIS_RE.search(tail):
        return TurnAssessment(kind="open", grace_ms=None, reasons=["trailing_ellipsis"])
    if tail.endswith(","):
        return TurnAssessment(kind="open", grace_ms=None, reasons=["trailing_comma"])

    has_terminal = _TERMINAL_PUNCT_RE.search(tail) is not None
    if not has_terminal:
        reasons = ["no_terminal_punctuation"]
        if _ends_with_connector(tail_words):
            reasons.append("trailing_connector")
        return TurnAssessment(kind="open", grace_ms=None, reasons=reasons)

    # 4. Short punctuated turn (< 8 words).
    if len(eff_words) < 8:
        return TurnAssessment(
            kind="short",
            grace_ms=patience.grace_short_ms,
            reasons=["short_punctuated"],
        )

    # 5. Settled turn (terminal punctuation, 8+ words) with coverage/length adjustments.
    grace_ms = patience.grace_base_ms
    reasons = ["settled_base"]
    word_count = len(eff_words)
    if word_count < 15:
        grace_ms += 700
        reasons.append("under_15_words:+700")
    if peek_coverage is not None:
        if peek_coverage < cfg.interview_weak_coverage and word_count < 40:
            grace_ms += 500
            reasons.append("weak_under_40:+500")
        elif peek_coverage >= cfg.interview_strong_coverage:
            grace_ms -= 500
            reasons.append("strong_coverage:-500")
    if word_count >= 60:
        grace_ms -= 500
        reasons.append("over_60_words:-500")

    clamped = max(patience.grace_closed_ms, min(MAX_SETTLED_GRACE_MS, grace_ms))
    if clamped != grace_ms:
        reasons.append(f"clamped:{clamped}")
    return TurnAssessment(kind="settled", grace_ms=clamped, reasons=reasons)


class TurnAggregator:
    """Aggregates fragments with patient grace windows and a nudge1/nudge2/move_on ladder."""

    def __init__(
        self,
        settings: Settings,
        clock: Callable[[], float] | None = None,
        pending_confirm_end_fn: Callable[[], bool] | None = None,
        peek_coverage_fn: Callable[[str], float] | None = None,
    ) -> None:
        self._settings = settings
        self._clock = clock if clock is not None else time.monotonic
        self._pending_confirm_end_fn = pending_confirm_end_fn
        self._peek_coverage_fn = peek_coverage_fn

        self._fragments: list[str] = []
        self._reopened_prefix_count: int = 0
        self._reopened: bool = False
        self._first_fragment_ts: float | None = None
        self._last_activity_ts: float | None = None
        self._last_fragment_ts: float | None = None
        self._silence_anchor_ts: float | None = None
        self._has_speech: bool = False
        self._speech_active: bool = False
        self._deadline: float | None = None
        self._assessment: TurnAssessment | None = None
        self._thinking_seen_in_turn: bool = False
        self._ack_thinking_pending: bool = False
        self._patience_stage: PatienceStage = "none"
        self._waiting_for_silence: bool = False
        self._interviewer_ended_ts: float | None = None

    @property
    def is_holding(self) -> bool:
        return bool(self._fragments)

    @property
    def is_ladder_active(self) -> bool:
        return self._waiting_for_silence or (
            bool(self._fragments)
            and self._assessment is not None
            and self._assessment.kind in ("open", "thinking")
        )

    @property
    def is_reopened(self) -> bool:
        return self._reopened

    @property
    def current_assessment(self) -> TurnAssessment | None:
        return self._assessment

    @property
    def patience_stage(self) -> PatienceStage:
        return self._patience_stage

    @property
    def merged_text(self) -> str:
        return " ".join(self._fragments)

    @property
    def new_text(self) -> str:
        if self._reopened_prefix_count >= len(self._fragments):
            return ""
        return " ".join(self._fragments[self._reopened_prefix_count :])

    def note_interviewer_finished(self, now: float | None = None) -> None:
        """Record when the interviewer finished speaking (for silence ladder & bare repeats)."""
        ts = self._clock() if now is None else now
        self._interviewer_ended_ts = ts
        if not self._fragments:
            self._silence_anchor_ts = ts
            self._has_speech = False
            self._patience_stage = "none"
            self._waiting_for_silence = True

    def seconds_since_interviewer_ended(self, now: float | None = None) -> float | None:
        if self._interviewer_ended_ts is None:
            return None
        ts = self._clock() if now is None else now
        return max(0.0, ts - self._interviewer_ended_ts)

    def _clear_nudges(self) -> None:
        self._patience_stage = "none"

    def _next_ladder_event(
        self,
        anchor_ts: float,
    ) -> tuple[PatienceStage, Literal["nudge1", "nudge2", "move_on"], float]:
        p = self._settings.resolve_patience()
        nudge1_delay = p.nudge1_s if self._has_speech else p.nudge1_no_speech_s
        if self._patience_stage == "none":
            return "nudge1", "nudge1", anchor_ts + nudge1_delay
        if self._patience_stage == "nudge1":
            return "nudge2", "nudge2", anchor_ts + p.nudge2_s
        return "move_on", "move_on", anchor_ts + p.move_on_s

    def _eval_merged(self, now: float) -> TurnAssessment:
        merged = " ".join(self._fragments)
        last_frag = self._fragments[-1]
        cov = self._peek_coverage_fn(merged) if self._peek_coverage_fn is not None else None
        confirm_active = (
            self._pending_confirm_end_fn() if self._pending_confirm_end_fn is not None else False
        )
        since_ended = self.seconds_since_interviewer_ended(now)
        return assess_turn(
            merged,
            cov,
            now,
            last_fragment=last_frag,
            settings=self._settings,
            pending_confirm_end=confirm_active,
            seconds_since_interviewer_ended=since_ended,
        )

    def add_fragment(
        self,
        text: str,
        now: float | None = None,
        *,
        pending_confirm_end: bool | None = None,
    ) -> None:
        """Append one fragment, reset nudge timers, and reassess the merged text."""
        stripped = text.strip()
        if not stripped:
            return
        ts = self._clock() if now is None else now
        if not self._fragments:
            self._first_fragment_ts = ts
            self._thinking_seen_in_turn = False
            self._ack_thinking_pending = False

        self._waiting_for_silence = False
        self._has_speech = True
        self._fragments.append(stripped)
        self._last_activity_ts = ts
        self._last_fragment_ts = ts
        self._silence_anchor_ts = ts
        self._speech_active = False
        self._clear_nudges()

        merged = " ".join(self._fragments)
        last_frag = self._fragments[-1]
        cov = self._peek_coverage_fn(merged) if self._peek_coverage_fn is not None else None
        confirm_active = (
            pending_confirm_end
            if pending_confirm_end is not None
            else (
                self._pending_confirm_end_fn()
                if self._pending_confirm_end_fn is not None
                else False
            )
        )
        since_ended = self.seconds_since_interviewer_ended(ts)
        assessment = assess_turn(
            merged,
            cov,
            ts,
            last_fragment=last_frag,
            settings=self._settings,
            pending_confirm_end=confirm_active,
            seconds_since_interviewer_ended=since_ended,
        )
        self._assessment = assessment

        if assessment.kind == "thinking" and not self._thinking_seen_in_turn:
            self._thinking_seen_in_turn = True
            self._ack_thinking_pending = True

        if assessment.grace_ms is not None:
            self._deadline = ts + (float(assessment.grace_ms) / 1000.0)
        else:
            self._deadline = None

    def reopen(self, prev_text: str, now: float | None = None) -> None:
        """Re-open a rolled-back turn with previous text and wait patiently for continuation."""
        ts = self._clock() if now is None else now
        cleaned = prev_text.strip()
        self._fragments = [cleaned] if cleaned else []
        self._reopened_prefix_count = len(self._fragments)
        self._reopened = True
        self._first_fragment_ts = ts
        self._last_activity_ts = ts
        self._last_fragment_ts = ts
        self._silence_anchor_ts = ts
        self._has_speech = True
        self._speech_active = True
        self._waiting_for_silence = False
        self._clear_nudges()
        self._ack_thinking_pending = False
        self._assessment = TurnAssessment(
            kind="open",
            grace_ms=None,
            reasons=["reopened_after_interrupt"],
        )
        self._deadline = None

    def keep_open_after_apology(self, now: float | None = None) -> None:
        """After speaking an apology, remain in patient open mode with fresh nudge timers."""
        ts = self._clock() if now is None else now
        self._last_activity_ts = ts
        self._silence_anchor_ts = ts
        self._has_speech = True
        self._speech_active = False
        self._waiting_for_silence = False
        self._clear_nudges()
        self._reopened = False
        self._assessment = TurnAssessment(
            kind="open",
            grace_ms=None,
            reasons=["apology_hold_open"],
        )
        self._deadline = None

    def on_speech_start(self, now: float | None = None) -> None:
        """Record resumed speech, cancel pending decide/nudges, and extend grace."""
        ts = self._clock() if now is None else now
        self._speech_active = True
        self._has_speech = True
        self._last_activity_ts = ts
        self._silence_anchor_ts = ts
        self._clear_nudges()
        if self._fragments and self._assessment is not None and self._assessment.grace_ms:
            self._deadline = ts + (float(self._assessment.grace_ms) / 1000.0)

    def on_interim(self, now: float | None = None) -> None:
        """Record active interim transcript, resetting nudge timers and grace."""
        ts = self._clock() if now is None else now
        self._speech_active = True
        self._has_speech = True
        self._last_activity_ts = ts
        self._silence_anchor_ts = ts
        self._clear_nudges()
        if self._fragments and self._assessment is not None and self._assessment.grace_ms:
            self._deadline = ts + (float(self._assessment.grace_ms) / 1000.0)

    def poll(self, now: float | None = None) -> TurnPoll:
        """Poll aggregator state; advances decide deadline or patience ladder cleanly."""
        ts = self._clock() if now is None else now

        # Case A: Waiting in silence before any fragment arrived.
        if not self._fragments:
            if not self._waiting_for_silence or self._silence_anchor_ts is None:
                return TurnPoll(state="idle", patience_stage=self._patience_stage)
            if self._speech_active:
                return TurnPoll(
                    state="holding",
                    deadline=None,
                    next_event=None,
                    patience_stage=self._patience_stage,
                )
            next_stage, ev_kind, due = self._next_ladder_event(self._silence_anchor_ts)
            if ts + 1e-9 >= due:
                self._patience_stage = next_stage
                if next_stage == "move_on":
                    self._waiting_for_silence = False
                    self._silence_anchor_ts = None
                    return TurnPoll(
                        state="ready",
                        deadline=None,
                        next_event="move_on",
                        patience_stage="move_on",
                        merged_text="",
                        new_text="",
                        assessment=TurnAssessment(
                            kind="open", grace_ms=None, reasons=["silence_move_on"]
                        ),
                    )
                _, _, following_due = self._next_ladder_event(self._silence_anchor_ts)
                return TurnPoll(
                    state="holding",
                    deadline=following_due,
                    next_event=ev_kind,
                    patience_stage=next_stage,
                )
            return TurnPoll(
                state="holding",
                deadline=due,
                next_event=None,
                patience_stage=self._patience_stage,
            )

        # Case B: Fragments present.
        assert self._first_fragment_ts is not None
        assert self._assessment is not None
        merged = " ".join(self._fragments)
        new_part = self.new_text
        assessment = self._assessment
        held_ms = round(max(0.0, (ts - self._first_fragment_ts) * 1000.0), 2)
        grace_val = float(assessment.grace_ms) if assessment.grace_ms is not None else None
        frag_count = len(self._fragments)
        last_frag_ts = self._last_fragment_ts
        reopened = self._reopened

        ack = False
        if self._ack_thinking_pending:
            ack = True
            self._ack_thinking_pending = False

        # Sub-case B1: Grace-based decision (closed / settled / short).
        if assessment.grace_ms is not None and self._deadline is not None:
            if not self._speech_active and ts + 1e-9 >= self._deadline:
                self.reset()
                return TurnPoll(
                    state="ready",
                    deadline=None,
                    next_event="decide",
                    patience_stage="none",
                    merged_text=merged,
                    new_text=new_part,
                    assessment=assessment,
                    held_ms=held_ms,
                    grace_ms=grace_val,
                    fragments_count=frag_count,
                    ack_thinking=ack,
                    is_reopened=reopened,
                    last_fragment_ts=last_frag_ts,
                )
            return TurnPoll(
                state="holding",
                deadline=None if self._speech_active else self._deadline,
                next_event=None,
                patience_stage="none",
                merged_text=merged,
                new_text=new_part,
                assessment=assessment,
                held_ms=held_ms,
                grace_ms=grace_val,
                fragments_count=frag_count,
                ack_thinking=ack,
                is_reopened=reopened,
                last_fragment_ts=last_frag_ts,
            )

        # Sub-case B2: Open / thinking turn governed by the patience ladder.
        anchor = (
            self._silence_anchor_ts
            if self._silence_anchor_ts is not None
            else self._first_fragment_ts
        )
        if self._speech_active:
            return TurnPoll(
                state="holding",
                deadline=None,
                next_event=None,
                patience_stage=self._patience_stage,
                merged_text=merged,
                new_text=new_part,
                assessment=assessment,
                held_ms=held_ms,
                grace_ms=None,
                fragments_count=frag_count,
                ack_thinking=ack,
                is_reopened=reopened,
                last_fragment_ts=last_frag_ts,
            )

        next_stage, ev_kind, due = self._next_ladder_event(anchor)
        if ts + 1e-9 >= due:
            self._patience_stage = next_stage
            if next_stage == "move_on":
                self.reset()
                return TurnPoll(
                    state="ready",
                    deadline=None,
                    next_event="move_on",
                    patience_stage="move_on",
                    merged_text=merged,
                    new_text=new_part,
                    assessment=assessment,
                    held_ms=held_ms,
                    grace_ms=None,
                    fragments_count=frag_count,
                    ack_thinking=ack,
                    is_reopened=reopened,
                    last_fragment_ts=last_frag_ts,
                )
            _, _, following_due = self._next_ladder_event(anchor)
            return TurnPoll(
                state="holding",
                deadline=following_due,
                next_event=ev_kind,
                patience_stage=next_stage,
                merged_text=merged,
                new_text=new_part,
                assessment=assessment,
                held_ms=held_ms,
                grace_ms=None,
                fragments_count=frag_count,
                ack_thinking=ack,
                is_reopened=reopened,
                last_fragment_ts=last_frag_ts,
            )

        return TurnPoll(
            state="holding",
            deadline=due,
            next_event=None,
            patience_stage=self._patience_stage,
            merged_text=merged,
            new_text=new_part,
            assessment=assessment,
            held_ms=held_ms,
            grace_ms=None,
            fragments_count=frag_count,
            ack_thinking=ack,
            is_reopened=reopened,
            last_fragment_ts=last_frag_ts,
        )

    def reset(self) -> None:
        """Discard pending fragments, timers, and ladder state."""
        self._fragments.clear()
        self._reopened_prefix_count = 0
        self._reopened = False
        self._first_fragment_ts = None
        self._last_activity_ts = None
        self._last_fragment_ts = None
        self._silence_anchor_ts = None
        self._has_speech = False
        self._speech_active = False
        self._deadline = None
        self._assessment = None
        self._thinking_seen_in_turn = False
        self._ack_thinking_pending = False
        self._patience_stage = "none"
        self._waiting_for_silence = False
