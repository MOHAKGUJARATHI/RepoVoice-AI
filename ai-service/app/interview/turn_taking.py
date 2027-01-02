"""Pure two-regime turn-taking policy, adaptive silence, and ladder (no I/O, no LLM)."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.config import Settings

TurnKind = Literal["answer", "closed", "thinking", "empty"]
Regime = Literal["answer", "no_answer"]
PatienceStage = Literal["none", "nudge1", "nudge2", "move_on"]
AggregatorState = Literal["idle", "holding", "ready"]
NextEvent = Literal["decide", "apology", "nudge1", "nudge2", "move_on"]

BARE_REPEAT_WINDOW_S = 6.0
ADAPT_DOWN_STEP_MS = 200
ADAPT_DOWN_CONSECUTIVE_TURNS = 4
APOLOGY_MAX_INFO_WORDS = 4

_COMMAND_INTENTS: frozenset[str] = frozenset(
    {"repeat_request", "attention_check", "clarify_request", "skip_request", "finish_request"}
)
_NON_ANSWER_INTENTS: frozenset[str] = frozenset({"dont_know", "ack_only"})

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
    rf"^(?:{_THINKING_PHRASES}|wait)(?:\s+please)?[\s,.!?…]*$",
    re.IGNORECASE,
)

_THINKING_PREFIX_RE = re.compile(
    rf"^(?:(?:um+|uh+|hmm+|hm+|mm+|okay|ok|alright|well|yeah)[,.\s]+)*"
    rf"(?:{_THINKING_PHRASES})(?:[,.\s!?…]+|$)",
    re.IGNORECASE,
)

_THINKING_ANY_RE = re.compile(
    rf"\b(?:{_THINKING_PHRASES})\b",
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
    r"|that'?s\s+all(?:\s+for\s+(?:now|today|this))?|that\s+is\s+all"
    r"|nothing\s+more(?:\s+to\s+add)?|nothing\s+else(?:\s+to\s+add)?"
    r"|i\s+am\s+done|i'?m\s+done|(?<!wasn't\s)(?<!not\s)(?<!was\snot\s)done"
    r")[\s,.!?]*$",
    re.IGNORECASE,
)

_TAIL_CONNECTOR_WORDS: frozenset[str] = frozenset(
    {
        "and",
        "but",
        "so",
        "because",
        "then",
        "like",
        "um",
        "uh",
        "umm",
        "hmm",
        "hm",
        "basically",
        "the",
        "a",
        "to",
        "of",
        "with",
        "if",
        "when",
    }
)
_TAIL_CONNECTOR_PHRASES: tuple[str, ...] = ("you know", "i mean")
_TRAILING_ELLIPSIS_RE = re.compile(r"(?:\.{3}|…)$")
_WORD_RE = re.compile(r"[A-Za-z0-9']+(?:\.[A-Za-z0-9_]+)*")


def _empty_str_list() -> list[str]:
    return []


class TurnAssessment(BaseModel):
    """Structured turn-taking assessment for a merged candidate utterance."""

    model_config = ConfigDict(extra="forbid")

    kind: TurnKind
    silence_ms: int | None = None
    substantive: bool = False
    reasons: list[str] = Field(default_factory=_empty_str_list)


class TurnPoll(BaseModel):
    """Result of polling TurnAggregator at a monotonic timestamp."""

    model_config = ConfigDict(extra="forbid")

    state: AggregatorState
    regime: Regime = "no_answer"
    deadline: float | None = None
    next_event: NextEvent | None = None
    next_action_in_ms: int | None = None
    patience_stage: PatienceStage = "none"
    merged_text: str = ""
    new_text: str = ""
    assessment: TurnAssessment | None = None
    held_ms: float = 0.0
    total_turn_ms: float = 0.0
    silence_ms: int | None = None
    fragments_count: int = 0
    ack_thinking: bool = False
    thinking_with_content: bool = False
    is_reopened: bool = False
    t_end_est: float | None = None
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


def strip_thinking_cues(text: str) -> str:
    """Remove all standalone thinking cues from text while keeping surrounding content."""
    cleaned = _THINKING_ANY_RE.sub(" ", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.;:!?")
    return cleaned


def _extract_words(text: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(text)]


def is_thinking_only(text: str) -> bool:
    """True when the utterance consists solely of an explicit thinking cue."""
    raw = text.strip()
    if not raw:
        return False
    if _THINKING_FILLER_ONLY_RE.match(raw):
        return False
    if _THINKING_WAIT_ONLY_RE.match(raw):
        return True
    without_fillers = _LEADING_FILLER_RE.sub("", raw).strip()
    if _THINKING_ONLY_RE.match(raw):
        return True
    if without_fillers and _THINKING_ONLY_RE.match(without_fillers):
        return True
    effective = strip_leading_thinking(raw)
    return _THINKING_ONLY_RE.match(effective) is not None


def _looks_like_unfinished_tail(text: str) -> bool:
    tail = text.strip()
    if not tail:
        return False
    if _TRAILING_ELLIPSIS_RE.search(tail) or tail.endswith(","):
        return True
    # Strip trailing period/question/exclamation ONLY for connector detection on the tail?
    # Spec: terminal punctuation alone never shortens; missing period alone never lengthens
    # beyond the tail rule. "and then" or "and then." both show unfinished trailing connectors
    # only when unpunctuated or comma/ellipsis — check the raw unpunctuated tail word.
    if tail[-1] in ".?!":
        return False
    words = _extract_words(tail)
    if not words:
        return False
    if words[-1] in _TAIL_CONNECTOR_WORDS:
        return True
    return bool(len(words) >= 2 and f"{words[-2]} {words[-1]}" in _TAIL_CONNECTOR_PHRASES)


def compute_t_end_est(
    eos_arrival_ts: float,
    hangover_ms: int,
    last_activity_ts: float | None = None,
) -> float:
    """Estimate real end of speech by subtracting VAD hangover, clamped to last activity."""
    est = eos_arrival_ts - max(0.0, float(hangover_ms) / 1000.0)
    if last_activity_ts is not None and est < last_activity_ts:
        return last_activity_ts
    return est


def _is_substantive(text: str) -> tuple[bool, int, bool]:
    from app.interview.intents import (
        count_informative_tokens,
        has_technical_marker,
        strip_non_substantive_cues,
    )

    cleaned = strip_non_substantive_cues(strip_thinking_cues(text))
    info_count = count_informative_tokens(cleaned)
    has_tech = has_technical_marker(cleaned)
    substantive = info_count >= 3 or (has_tech and info_count >= 2)
    return substantive, info_count, has_tech


def assess_turn(
    text: str,
    peek_coverage: float | None = None,
    base_ms: int | None = None,
    *,
    last_fragment: str | None = None,
    settings: Settings | None = None,
    pending_confirm_end: bool = False,
    seconds_since_interviewer_ended: float | None = None,
) -> TurnAssessment:
    """Classify turn into answer|closed|thinking|empty and compute adaptive silence_ms.

    ASR punctuation is never trusted to shorten the wait: terminal punctuation alone
    never reduces silence, and missing punctuation alone never pushes a substantive
    answer into the 20 s no-answer ladder.
    """
    cfg = settings if settings is not None else Settings()
    eff_base = cfg.interview_silence_after_answer_ms if base_ms is None else base_ms
    raw = text.strip()
    if not raw:
        return TurnAssessment(kind="empty", silence_ms=None, substantive=False, reasons=["empty"])

    tail = last_fragment.strip() if last_fragment is not None else raw

    from app.interview.intents import (
        classify_turn,
        is_bare_repeat,
        is_no_like,
        is_yes_like,
    )

    # 1. Explicit commands and confirmation replies -> INTERVIEW_COMMAND_MS.
    if pending_confirm_end and (is_yes_like(raw) or is_no_like(raw)):
        return TurnAssessment(
            kind="closed",
            silence_ms=cfg.interview_command_ms,
            substantive=False,
            reasons=["confirm_end_reply"],
        )

    if (
        seconds_since_interviewer_ended is not None
        and seconds_since_interviewer_ended <= BARE_REPEAT_WINDOW_S
        and is_bare_repeat(raw)
    ):
        return TurnAssessment(
            kind="closed",
            silence_ms=cfg.interview_command_ms,
            substantive=False,
            reasons=["bare_repeat_command"],
        )

    cls = classify_turn(raw)
    if cls.intent in _COMMAND_INTENTS:
        return TurnAssessment(
            kind="closed",
            silence_ms=cfg.interview_command_ms,
            substantive=False,
            reasons=[f"command:{cls.intent}"],
        )

    # 2. Thinking cue anywhere: if substantive content precedes it, keep the content.
    if _THINKING_ANY_RE.search(raw) or is_thinking_only(raw):
        content_without_thinking = strip_thinking_cues(raw)
        has_sub, _info_n, _has_t = _is_substantive(content_without_thinking)
        if has_sub:
            return TurnAssessment(
                kind="thinking",
                silence_ms=int(cfg.interview_thinking_move_on_s * 1000),
                substantive=True,
                reasons=["thinking_with_content"],
            )
        return TurnAssessment(
            kind="thinking",
            silence_ms=None,
            substantive=False,
            reasons=["thinking_only"],
        )

    # 3. Closure cues ("that's all", "that's it", "i am done", etc.) -> INTERVIEW_CLOSED_MS.
    if _CLOSURE_TRAILING_RE.search(tail) or cls.answer_closed:
        cleaned_close = _CLOSURE_TRAILING_RE.sub("", raw).strip()
        sub_before, _n, _t = _is_substantive(cleaned_close)
        return TurnAssessment(
            kind="closed",
            silence_ms=cfg.interview_closed_ms,
            substantive=sub_before,
            reasons=["closure_cue"],
        )

    # 4. Short dont_know / ack_only (excluding pure hesitation fillers like "um"/"uh"/"hmm").
    if _THINKING_FILLER_ONLY_RE.match(raw):
        return TurnAssessment(
            kind="empty",
            silence_ms=None,
            substantive=False,
            reasons=["filler_only"],
        )
    if cls.intent in _NON_ANSWER_INTENTS:
        cleaned_na = strip_thinking_cues(raw)
        sub_na, _n, _t = _is_substantive(cleaned_na)
        if not sub_na:
            return TurnAssessment(
                kind="closed",
                silence_ms=cfg.interview_closed_ms,
                substantive=False,
                reasons=[f"non_answer:{cls.intent}"],
            )

    # 5. Evaluate substantive content (removing fillers and thinking cues).
    content = strip_thinking_cues(raw)
    substantive, info_count, _has_tech = _is_substantive(content)
    if not substantive:
        return TurnAssessment(
            kind="empty",
            silence_ms=None,
            substantive=False,
            reasons=["not_substantive"],
        )

    # 6. Substantive answer: adaptive silence_ms (punctuation never shortens wait).
    silence_ms = eff_base
    reasons = [f"answer_base:{eff_base}"]
    if _looks_like_unfinished_tail(tail):
        silence_ms += cfg.interview_tail_extra_ms
        reasons.append(f"tail_extra:+{cfg.interview_tail_extra_ms}")
    if info_count < 8:
        silence_ms += cfg.interview_short_extra_ms
        reasons.append(f"short_extra:+{cfg.interview_short_extra_ms}")
    word_count = len(_extract_words(content))
    if word_count >= 60:
        silence_ms -= cfg.interview_long_reduce_ms
        reasons.append(f"long_60w:-{cfg.interview_long_reduce_ms}")
    elif peek_coverage is not None and peek_coverage >= cfg.interview_strong_coverage:
        silence_ms -= cfg.interview_long_reduce_ms
        reasons.append(f"strong_cov:-{cfg.interview_long_reduce_ms}")

    clamped = max(cfg.interview_silence_min_ms, min(cfg.interview_silence_max_ms, silence_ms))
    if clamped != silence_ms:
        reasons.append(f"clamped:{clamped}")
    return TurnAssessment(
        kind="answer",
        silence_ms=clamped,
        substantive=True,
        reasons=reasons,
    )


class TurnAggregator:
    """Two-regime fragment aggregator with adaptive silence, ladder, and apology delay."""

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

        self._initial_base_ms: int = settings.interview_silence_after_answer_ms
        self._base_ms: int = settings.interview_silence_after_answer_ms
        self._clean_decisions_streak: int = 0

        self._fragments: list[str] = []
        self._reopened_prefix_count: int = 0
        self._reopened: bool = False
        self._first_fragment_ts: float | None = None
        self._last_activity_ts: float | None = None
        self._last_fragment_ts: float | None = None
        self._last_t_end_est: float | None = None
        self._silence_anchor_ts: float | None = None
        self._speech_active: bool = False
        self._deadline: float | None = None
        self._assessment: TurnAssessment | None = None
        self._thinking_seen_in_turn: bool = False
        self._ack_thinking_pending: bool = False
        self._patience_stage: PatienceStage = "none"
        self._waiting_for_silence: bool = False
        self._interviewer_ended_ts: float | None = None
        self._apology_deadline: float | None = None
        self._apology_pending_timer: bool = False

    @property
    def base_ms(self) -> int:
        return self._base_ms

    @property
    def regime(self) -> Regime:
        if self._assessment is not None and self._assessment.kind in ("answer", "closed"):
            return "answer"
        if (
            self._assessment is not None
            and self._assessment.kind == "thinking"
            and self._assessment.substantive
        ):
            return "answer"
        return "no_answer"

    @property
    def is_holding(self) -> bool:
        return bool(self._fragments)

    @property
    def is_ladder_active(self) -> bool:
        return self._waiting_for_silence or (bool(self._fragments) and self.regime == "no_answer")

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

    @property
    def last_t_end_est(self) -> float | None:
        return self._last_t_end_est

    def record_rollback(self) -> int:
        """Raise adaptive base_ms after an interruption rollback; reset clean streak."""
        self._clean_decisions_streak = 0
        self._base_ms = min(
            self._settings.interview_adapt_max_ms,
            self._base_ms + self._settings.interview_adapt_step_ms,
        )
        return self._base_ms

    def record_clean_decision(self) -> int:
        """After 4 consecutive decisions with no resumption, lower base_ms by 200 (floor)."""
        self._clean_decisions_streak += 1
        if self._clean_decisions_streak >= ADAPT_DOWN_CONSECUTIVE_TURNS:
            self._clean_decisions_streak = 0
            self._base_ms = max(self._initial_base_ms, self._base_ms - ADAPT_DOWN_STEP_MS)
        return self._base_ms

    def note_interviewer_finished(self, now: float | None = None) -> None:
        """Record when the interviewer finished speaking (no-answer ladder anchor)."""
        ts = self._clock() if now is None else now
        self._interviewer_ended_ts = ts
        if not self._fragments:
            self._silence_anchor_ts = ts
            self._patience_stage = "none"
            self._waiting_for_silence = True

    def seconds_since_interviewer_ended(self, now: float | None = None) -> float | None:
        if self._interviewer_ended_ts is None:
            return None
        ts = self._clock() if now is None else now
        return max(0.0, ts - self._interviewer_ended_ts)

    def _next_ladder_event(
        self,
        anchor_ts: float,
    ) -> tuple[PatienceStage, Literal["nudge1", "nudge2", "move_on"], float]:
        if self._patience_stage == "none":
            return "nudge1", "nudge1", anchor_ts + self._settings.interview_no_answer_nudge1_s
        if self._patience_stage == "nudge1":
            return "nudge2", "nudge2", anchor_ts + self._settings.interview_no_answer_nudge2_s
        return "move_on", "move_on", anchor_ts + self._settings.interview_no_answer_move_on_s

    def add_fragment(
        self,
        text: str,
        now: float | None = None,
        *,
        eos_arrival_ts: float | None = None,
        pending_confirm_end: bool | None = None,
    ) -> None:
        """Append one fragment, compute t_end_est from hangover, and reassess merged text."""
        stripped = text.strip()
        if not stripped:
            return
        ts = self._clock() if now is None else now
        if not self._fragments:
            self._first_fragment_ts = ts
            self._thinking_seen_in_turn = False
            self._ack_thinking_pending = False

        eos_ts = ts if eos_arrival_ts is None else eos_arrival_ts
        t_end = compute_t_end_est(
            eos_ts,
            self._settings.interview_vad_hangover_ms,
            self._last_activity_ts if self._speech_active else None,
        )

        self._waiting_for_silence = False
        self._apology_pending_timer = False
        self._apology_deadline = None
        self._fragments.append(stripped)
        self._last_activity_ts = t_end
        self._last_fragment_ts = ts
        self._last_t_end_est = t_end
        self._silence_anchor_ts = t_end
        self._speech_active = False
        self._patience_stage = "none"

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
            self._base_ms,
            last_fragment=last_frag,
            settings=self._settings,
            pending_confirm_end=confirm_active,
            seconds_since_interviewer_ended=since_ended,
        )
        self._assessment = assessment

        if assessment.kind == "thinking" and not self._thinking_seen_in_turn:
            self._thinking_seen_in_turn = True
            self._ack_thinking_pending = True

        if assessment.kind in ("answer", "closed") and assessment.silence_ms is not None:
            self._deadline = t_end + (float(assessment.silence_ms) / 1000.0)
        elif assessment.kind == "thinking" and assessment.substantive:
            self._deadline = t_end + self._settings.interview_thinking_move_on_s
        else:
            self._deadline = None

    def schedule_delayed_apology(
        self,
        now: float | None = None,
        *,
        eos_arrival_ts: float | None = None,
    ) -> None:
        """Schedule apology speech after APOLOGY_AFTER_MS of silence (never while speaking)."""
        ts = self._clock() if now is None else now
        eos_ts = ts if eos_arrival_ts is None else eos_arrival_ts
        t_end = compute_t_end_est(
            eos_ts,
            self._settings.interview_vad_hangover_ms,
            self._last_activity_ts if self._speech_active else None,
        )
        self._speech_active = False
        self._last_activity_ts = t_end
        self._last_t_end_est = t_end
        self._apology_pending_timer = True
        self._apology_deadline = t_end + (float(self._settings.interview_apology_after_ms) / 1000.0)

    def reopen(self, prev_text: str, now: float | None = None) -> None:
        """Re-open a rolled-back turn with previous merged text as the first fragment."""
        ts = self._clock() if now is None else now
        cleaned = prev_text.strip()
        self._fragments = [cleaned] if cleaned else []
        self._reopened_prefix_count = len(self._fragments)
        self._reopened = True
        self._first_fragment_ts = ts
        self._last_activity_ts = ts
        self._last_fragment_ts = ts
        self._last_t_end_est = ts
        self._silence_anchor_ts = ts
        self._speech_active = True
        self._waiting_for_silence = False
        self._patience_stage = "none"
        self._ack_thinking_pending = False
        self._apology_pending_timer = False
        self._apology_deadline = None
        self._assessment = TurnAssessment(
            kind="empty",
            silence_ms=None,
            substantive=False,
            reasons=["reopened_after_rollback"],
        )
        self._deadline = None

    def keep_open_after_apology(self, now: float | None = None) -> None:
        """After speaking an apology, remain open under the normal silence/answer rule."""
        ts = self._clock() if now is None else now
        self._apology_pending_timer = False
        self._apology_deadline = None
        self._reopened = False
        self._last_activity_ts = ts
        self._silence_anchor_ts = ts
        self._speech_active = False
        self._patience_stage = "none"
        if self._fragments:
            merged = " ".join(self._fragments)
            cov = self._peek_coverage_fn(merged) if self._peek_coverage_fn is not None else None
            assessment = assess_turn(
                merged,
                cov,
                self._base_ms,
                last_fragment=self._fragments[-1],
                settings=self._settings,
            )
            self._assessment = assessment
            if assessment.kind in ("answer", "closed") and assessment.silence_ms is not None:
                self._deadline = ts + (float(assessment.silence_ms) / 1000.0)
            else:
                self._deadline = None

    def on_speech_start(self, now: float | None = None) -> None:
        """Record resumed speech: cancel all timers, clear nudge state, keep fragments."""
        ts = self._clock() if now is None else now
        self._speech_active = True
        self._last_activity_ts = ts
        self._silence_anchor_ts = ts
        self._patience_stage = "none"
        self._apology_pending_timer = False
        self._apology_deadline = None
        if self._fragments and self._assessment is not None:
            if self._assessment.kind in ("answer", "closed") and self._assessment.silence_ms:
                self._deadline = ts + (float(self._assessment.silence_ms) / 1000.0)
            elif self._assessment.kind == "thinking" and self._assessment.substantive:
                self._deadline = ts + self._settings.interview_thinking_move_on_s

    def on_interim(self, now: float | None = None) -> None:
        """Record interim transcript activity: cancel timers and clear nudge state."""
        self.on_speech_start(now=now)

    def poll(self, now: float | None = None) -> TurnPoll:
        """Poll aggregator state; computes exact countdown `next_action_in_ms`."""
        ts = self._clock() if now is None else now

        # Sub-case 0: Delayed apology after short interruption once silent APOLOGY_AFTER_MS.
        if self._apology_pending_timer and self._apology_deadline is not None:
            if not self._speech_active and ts + 1e-9 >= self._apology_deadline:
                return TurnPoll(
                    state="holding",
                    regime=self.regime,
                    deadline=None,
                    next_event="apology",
                    next_action_in_ms=0,
                    patience_stage="none",
                    merged_text=self.merged_text,
                    new_text=self.new_text,
                    assessment=self._assessment,
                    is_reopened=self._reopened,
                )
            rem_ms = round(max(0.0, (self._apology_deadline - ts) * 1000.0))
            return TurnPoll(
                state="holding",
                regime=self.regime,
                deadline=None if self._speech_active else self._apology_deadline,
                next_event=None,
                next_action_in_ms=None if self._speech_active else rem_ms,
                patience_stage="none",
                merged_text=self.merged_text,
                new_text=self.new_text,
                assessment=self._assessment,
                is_reopened=self._reopened,
            )

        # Case A: No fragments yet (no_answer ladder after playback end).
        if not self._fragments:
            if not self._waiting_for_silence or self._silence_anchor_ts is None:
                return TurnPoll(
                    state="idle", regime="no_answer", patience_stage=self._patience_stage
                )
            if self._speech_active:
                return TurnPoll(
                    state="holding",
                    regime="no_answer",
                    deadline=None,
                    next_action_in_ms=None,
                    patience_stage=self._patience_stage,
                )
            anchor = self._silence_anchor_ts
            next_stage, ev_kind, due = self._next_ladder_event(anchor)
            if ts + 1e-9 >= due:
                self._patience_stage = next_stage
                if next_stage == "move_on":
                    self._waiting_for_silence = False
                    self._silence_anchor_ts = None
                    return TurnPoll(
                        state="ready",
                        regime="no_answer",
                        deadline=None,
                        next_event="move_on",
                        next_action_in_ms=0,
                        patience_stage="move_on",
                        assessment=TurnAssessment(
                            kind="empty", silence_ms=None, substantive=False, reasons=["move_on"]
                        ),
                    )
                _, _, next_due = self._next_ladder_event(anchor)
                rem_ms = round(max(0.0, (next_due - ts) * 1000.0))
                return TurnPoll(
                    state="holding",
                    regime="no_answer",
                    deadline=next_due,
                    next_event=ev_kind,
                    next_action_in_ms=rem_ms,
                    patience_stage=next_stage,
                )
            rem_ms = round(max(0.0, (due - ts) * 1000.0))
            return TurnPoll(
                state="holding",
                regime="no_answer",
                deadline=due,
                next_action_in_ms=rem_ms,
                patience_stage=self._patience_stage,
            )

        # Case B: Fragments present.
        assert self._first_fragment_ts is not None
        assert self._assessment is not None
        merged = " ".join(self._fragments)
        new_part = self.new_text
        assessment = self._assessment
        total_turn_ms = round(max(0.0, (ts - self._first_fragment_ts) * 1000.0), 2)
        t_end_est = self._last_t_end_est
        held_ms = (
            0.0
            if self._speech_active
            else (
                round(max(0.0, (ts - t_end_est) * 1000.0), 2)
                if t_end_est is not None
                else total_turn_ms
            )
        )
        frag_count = len(self._fragments)
        last_frag_ts = self._last_fragment_ts
        reopened = self._reopened
        regime = self.regime

        ack = False
        if self._ack_thinking_pending:
            ack = True
            self._ack_thinking_pending = False

        # B1: answer / closed -> decide at t_end_est + silence_ms (NO nudges).
        if assessment.kind in ("answer", "closed") and self._deadline is not None:
            if not self._speech_active and ts + 1e-9 >= self._deadline:
                self.reset()
                return TurnPoll(
                    state="ready",
                    regime="answer",
                    deadline=None,
                    next_event="decide",
                    next_action_in_ms=0,
                    patience_stage="none",
                    merged_text=merged,
                    new_text=new_part,
                    assessment=assessment,
                    held_ms=held_ms,
                    total_turn_ms=total_turn_ms,
                    silence_ms=assessment.silence_ms,
                    fragments_count=frag_count,
                    ack_thinking=ack,
                    is_reopened=reopened,
                    t_end_est=t_end_est,
                    last_fragment_ts=last_frag_ts,
                )
            rem_ms = round(max(0.0, (self._deadline - ts) * 1000.0))
            return TurnPoll(
                state="holding",
                regime="answer",
                deadline=None if self._speech_active else self._deadline,
                next_action_in_ms=None if self._speech_active else rem_ms,
                patience_stage="none",
                merged_text=merged,
                new_text=new_part,
                assessment=assessment,
                held_ms=held_ms,
                total_turn_ms=total_turn_ms,
                silence_ms=assessment.silence_ms,
                fragments_count=frag_count,
                ack_thinking=ack,
                is_reopened=reopened,
                t_end_est=t_end_est,
                last_fragment_ts=last_frag_ts,
            )

        # B2: thinking WITH substantive content -> immediate ack, then wait THINKING_MOVE_ON_S.
        if assessment.kind == "thinking" and assessment.substantive and self._deadline is not None:
            if not self._speech_active and ts + 1e-9 >= self._deadline:
                self.reset()
                return TurnPoll(
                    state="ready",
                    regime="answer",
                    deadline=None,
                    next_event="decide",
                    next_action_in_ms=0,
                    patience_stage="move_on",
                    merged_text=merged,
                    new_text=new_part,
                    assessment=assessment,
                    held_ms=held_ms,
                    total_turn_ms=total_turn_ms,
                    silence_ms=assessment.silence_ms,
                    fragments_count=frag_count,
                    ack_thinking=ack,
                    thinking_with_content=True,
                    is_reopened=reopened,
                    t_end_est=t_end_est,
                    last_fragment_ts=last_frag_ts,
                )
            rem_ms = round(max(0.0, (self._deadline - ts) * 1000.0))
            return TurnPoll(
                state="holding",
                regime="answer",
                deadline=None if self._speech_active else self._deadline,
                next_action_in_ms=None if self._speech_active else rem_ms,
                patience_stage="none",
                merged_text=merged,
                new_text=new_part,
                assessment=assessment,
                held_ms=held_ms,
                total_turn_ms=total_turn_ms,
                silence_ms=assessment.silence_ms,
                fragments_count=frag_count,
                ack_thinking=ack,
                thinking_with_content=True,
                is_reopened=reopened,
                t_end_est=t_end_est,
                last_fragment_ts=last_frag_ts,
            )

        # B3: no_answer regime (empty or thinking without content) -> nudge1 / nudge2 / move_on.
        anchor = (
            self._silence_anchor_ts
            if self._silence_anchor_ts is not None
            else self._first_fragment_ts
        )
        if self._speech_active:
            return TurnPoll(
                state="holding",
                regime="no_answer",
                deadline=None,
                next_action_in_ms=None,
                patience_stage=self._patience_stage,
                merged_text=merged,
                new_text=new_part,
                assessment=assessment,
                held_ms=held_ms,
                total_turn_ms=total_turn_ms,
                silence_ms=None,
                fragments_count=frag_count,
                ack_thinking=ack,
                is_reopened=reopened,
                t_end_est=t_end_est,
                last_fragment_ts=last_frag_ts,
            )

        next_stage, ev_kind, due = self._next_ladder_event(anchor)
        if ts + 1e-9 >= due:
            self._patience_stage = next_stage
            if next_stage == "move_on":
                self.reset()
                return TurnPoll(
                    state="ready",
                    regime="no_answer",
                    deadline=None,
                    next_event="move_on",
                    next_action_in_ms=0,
                    patience_stage="move_on",
                    merged_text=merged,
                    new_text=new_part,
                    assessment=assessment,
                    held_ms=held_ms,
                    total_turn_ms=total_turn_ms,
                    silence_ms=None,
                    fragments_count=frag_count,
                    ack_thinking=ack,
                    is_reopened=reopened,
                    t_end_est=t_end_est,
                    last_fragment_ts=last_frag_ts,
                )
            _, _, next_due = self._next_ladder_event(anchor)
            rem_ms = round(max(0.0, (next_due - ts) * 1000.0))
            return TurnPoll(
                state="holding",
                regime=regime,
                deadline=next_due,
                next_event=ev_kind,
                next_action_in_ms=rem_ms,
                patience_stage=next_stage,
                merged_text=merged,
                new_text=new_part,
                assessment=assessment,
                held_ms=held_ms,
                total_turn_ms=total_turn_ms,
                silence_ms=None,
                fragments_count=frag_count,
                ack_thinking=ack,
                is_reopened=reopened,
                t_end_est=t_end_est,
                last_fragment_ts=last_frag_ts,
            )

        rem_ms = round(max(0.0, (due - ts) * 1000.0))
        return TurnPoll(
            state="holding",
            regime="no_answer",
            deadline=due,
            next_event=None,
            next_action_in_ms=rem_ms,
            patience_stage=self._patience_stage,
            merged_text=merged,
            new_text=new_part,
            assessment=assessment,
            held_ms=held_ms,
            total_turn_ms=total_turn_ms,
            silence_ms=None,
            fragments_count=frag_count,
            ack_thinking=ack,
            is_reopened=reopened,
            t_end_est=t_end_est,
            last_fragment_ts=last_frag_ts,
        )

    def reset(self) -> None:
        """Discard pending fragments, timers, and ladder state (keeps adaptive base_ms)."""
        self._fragments.clear()
        self._reopened_prefix_count = 0
        self._reopened = False
        self._first_fragment_ts = None
        self._last_activity_ts = None
        self._last_fragment_ts = None
        self._last_t_end_est = None
        self._silence_anchor_ts = None
        self._speech_active = False
        self._deadline = None
        self._assessment = None
        self._thinking_seen_in_turn = False
        self._ack_thinking_pending = False
        self._patience_stage = "none"
        self._waiting_for_silence = False
        self._apology_pending_timer = False
        self._apology_deadline = None
