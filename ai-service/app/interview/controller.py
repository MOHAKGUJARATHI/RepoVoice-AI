"""Pure deterministic Probe Controller over an in-memory QuestionGraph (no I/O, no LLM)."""

from __future__ import annotations

import copy
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.builder.schemas import QuestionGraph, QuestionNode
from app.config import Settings
from app.interview.intents import (
    TurnClassification,
    TurnIntent,
    classify_turn,
    count_informative_tokens,
    is_bare_repeat,
    is_no_like,
    is_yes_like,
)
from app.interview.phrases import PhrasePicker, closing, greeting
from app.interview.signal_match import match_signals
from app.voice.speakable import to_caption_text, to_speakable

ProbeType = Literal["clarify", "edge_case", "trade_off", "scale"]
Phase = Literal["greeting", "asking", "closing", "done"]
SilenceStage = Literal["nudge", "repeat", "give_up"]
PatienceLadderStage = Literal["nudge1", "nudge2", "move_on"]
DecisionKind = Literal[
    "ask_seed",
    "ask_probe",
    "support",
    "pivot",
    "repeat",
    "skip",
    "close",
    "nudge",
    "ack_thinking",
    "confirm_end",
    "generic_followup",
    "apology",
]
Tone = Literal["positive", "neutral"]

TIME_COMPRESSION_SECONDS_PER_NODE = 90.0
_STRONG_PROBE_ORDER: tuple[ProbeType, ...] = ("trade_off", "scale", "edge_case")
_WEAK_PROBE_ORDER: tuple[ProbeType, ...] = ("clarify",)
_PARTIAL_PROBE_ORDER: tuple[ProbeType, ...] = ("edge_case", "trade_off", "clarify", "scale")


def _empty_bool_dict() -> dict[str, bool]:
    return {}


def _empty_int_list() -> list[int]:
    return []


class Decision(BaseModel):
    """Structured outcome returned by InterviewController for each turn."""

    model_config = ConfigDict(extra="forbid")

    kind: DecisionKind
    speak_chunks: list[str]
    caption_chunks: list[str]
    node_id: str | None = None
    probe_type: ProbeType | None = None
    reason: str
    tone: Tone = "neutral"
    intent: TurnIntent | None = None
    flags: dict[str, bool] = Field(default_factory=_empty_bool_dict)
    coverage: float = 0.0
    signals_hit: int = 0
    signals_total: int = 0
    answered_cov: float | None = None
    answered_hits: int | None = None
    answered_total: int | None = None
    hit_indexes: list[int] = Field(default_factory=_empty_int_list)
    time_left_s: float = 0.0
    node_index: int = 0
    node_total: int = 0
    phase: Phase = "asking"
    probes_used: int = 0


class TurnRecord(BaseModel):
    """In-memory turn record for later grading (answer_text is never logged)."""

    model_config = ConfigDict(extra="forbid")

    index: int
    node_id: str
    intent: TurnIntent
    hedged: bool = False
    answer_closed: bool = False
    thin: bool = False
    technical: bool = False
    probe_type: ProbeType | None = None
    coverage_after: float
    hit_indexes: list[int]
    answer_word_count: int
    started_at: float
    ended_at: float
    answer_text: str


def _empty_probe_set() -> set[tuple[ProbeType, int]]:
    return set()


def _empty_int_set() -> set[int]:
    return set()


@dataclass
class _NodeState:
    used_probes: set[tuple[ProbeType, int]] = field(default_factory=_empty_probe_set)
    hit_indexes: set[int] = field(default_factory=_empty_int_set)
    probes_used: int = 0
    last_probe_type: ProbeType | None = None
    supportive_used: bool = False
    dont_know_count: int = 0
    generic_followup_used: bool = False
    shortened: bool = False
    turns: int = 0
    consecutive_stalled_answers: int = 0
    probe_type_counts: dict[ProbeType, int] = field(
        default_factory=lambda: {"clarify": 0, "edge_case": 0, "trade_off": 0, "scale": 0}
    )


def _format_chunks(raw_chunks: list[str]) -> tuple[list[str], list[str]]:
    speak: list[str] = []
    caption: list[str] = []
    for raw in raw_chunks:
        cap = to_caption_text(raw)
        if not cap:
            continue
        spk = to_speakable(raw) or cap
        caption.append(cap)
        speak.append(spk)
    return speak, caption


def _flags_dict(cls: TurnClassification) -> dict[str, bool]:
    return {
        "hedged": cls.hedged,
        "answer_closed": cls.answer_closed,
        "thin": cls.thin,
        "technical": cls.technical,
    }


def load_interview_graph(path_str: str | None) -> tuple[QuestionGraph | None, str | None]:
    """Load and validate a QuestionGraph JSON file; return (graph, None) or (None, reason_code)."""
    if not path_str or not path_str.strip():
        return None, None
    path = Path(path_str.strip())
    if not path.is_file():
        return None, "graph_file_missing"
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError:
        return None, "graph_read_error"
    try:
        graph = QuestionGraph.model_validate_json(raw_text)
    except ValidationError:
        return None, "graph_validation_error"
    if not graph.nodes:
        return None, "graph_empty"
    return graph, None


@dataclass
class ControllerSnapshot:
    """Deep copy of mutable controller state (excludes PhrasePicker no-repeat state)."""

    phase: Phase
    node_idx: int
    start_ts: float | None
    last_question_ts: float | None
    last_question_text: str
    last_probe_type: ProbeType | None
    consecutive_weak_or_non: int
    shorten_next_node: bool
    wrap_up_hint_used: bool
    pending_confirm_end: bool
    silence_stages_sent: set[SilenceStage]
    states: dict[str, _NodeState]
    turns_len: int
    visited_nodes: set[str]


class InterviewController:
    """Deterministic interview state machine over an ordered QuestionGraph."""

    def __init__(
        self,
        graph: QuestionGraph,
        settings: Settings,
        *,
        clock: Callable[[], float] | None = None,
        rng: random.Random | None = None,
    ) -> None:
        self._graph = graph
        self._nodes: list[QuestionNode] = self._ordered_nodes(graph)
        self._settings = settings
        self._clock = clock if clock is not None else time.monotonic
        self._phrases = PhrasePicker(rng=rng)
        self._low_signal_ids: set[str] = set(graph.meta.signals_low_nodes)

        self._phase: Phase = "greeting"
        self._node_idx: int = 0
        self._start_ts: float | None = None
        self._last_question_ts: float | None = None
        self._last_question_text: str = ""
        self._last_probe_type: ProbeType | None = None
        self._consecutive_weak_or_non: int = 0
        self._shorten_next_node: bool = False
        self._wrap_up_hint_used: bool = False
        self._pending_confirm_end: bool = False
        self._silence_stages_sent: set[SilenceStage] = set()
        self._states: dict[str, _NodeState] = {n.node_id: _NodeState() for n in self._nodes}
        self._turns: list[TurnRecord] = []
        self._visited_nodes: set[str] = set()

    @staticmethod
    def _ordered_nodes(graph: QuestionGraph) -> list[QuestionNode]:
        if not graph.order:
            return list(graph.nodes)
        by_id = {n.node_id: n for n in graph.nodes}
        ordered = [by_id[nid] for nid in graph.order if nid in by_id]
        seen = {n.node_id for n in ordered}
        for node in graph.nodes:
            if node.node_id not in seen:
                ordered.append(node)
        return ordered

    @property
    def phase(self) -> Phase:
        return self._phase

    @property
    def turns(self) -> list[TurnRecord]:
        return list(self._turns)

    @property
    def nodes_covered(self) -> int:
        return len(self._visited_nodes)

    @property
    def project_name(self) -> str | None:
        return self._graph.meta.project_name

    @property
    def pending_confirm_end(self) -> bool:
        return self._pending_confirm_end

    def snapshot(self) -> ControllerSnapshot:
        """Capture mutable interview state for interruption rollback (excludes phrase picker)."""
        return ControllerSnapshot(
            phase=self._phase,
            node_idx=self._node_idx,
            start_ts=self._start_ts,
            last_question_ts=self._last_question_ts,
            last_question_text=self._last_question_text,
            last_probe_type=self._last_probe_type,
            consecutive_weak_or_non=self._consecutive_weak_or_non,
            shorten_next_node=self._shorten_next_node,
            wrap_up_hint_used=self._wrap_up_hint_used,
            pending_confirm_end=self._pending_confirm_end,
            silence_stages_sent=set(self._silence_stages_sent),
            states=copy.deepcopy(self._states),
            turns_len=len(self._turns),
            visited_nodes=set(self._visited_nodes),
        )

    def restore(self, snap: ControllerSnapshot) -> None:
        """Restore mutable interview state from snapshot, preserving PhrasePicker history."""
        self._phase = snap.phase
        self._node_idx = snap.node_idx
        self._start_ts = snap.start_ts
        self._last_question_ts = snap.last_question_ts
        self._last_question_text = snap.last_question_text
        self._last_probe_type = snap.last_probe_type
        self._consecutive_weak_or_non = snap.consecutive_weak_or_non
        self._shorten_next_node = snap.shorten_next_node
        self._wrap_up_hint_used = snap.wrap_up_hint_used
        self._pending_confirm_end = snap.pending_confirm_end
        self._silence_stages_sent = set(snap.silence_stages_sent)
        self._states = copy.deepcopy(snap.states)
        del self._turns[snap.turns_len :]
        self._visited_nodes = set(snap.visited_nodes)

    def peek_coverage(self, text: str) -> float:
        """Compute hypothetical cumulative coverage on the current node without mutating state."""
        if not self._nodes or self._phase in ("closing", "done"):
            return 0.0
        node = self._current_node()
        total = len(node.expected_signals)
        if total == 0:
            return 0.0
        state = self._state(node)
        sm = match_signals(text, node.expected_signals)
        hits = state.hit_indexes | set(sm.hit_indexes)
        return round(len(hits) / total, 4)

    def apology_decision(self, now: float | None = None) -> Decision:
        """Speak a neutral interruption apology without advancing interview state."""
        ts = self._clock() if now is None else now
        node = self._current_node() if self._nodes else None
        return self._decision(
            "apology",
            [self._phrases.apology()],
            node=node,
            probe_type=self._last_probe_type,
            reason="interrupt_apology",
            now=ts,
            tone="neutral",
        )

    def prefix_with_interrupt_apology(self, decision: Decision) -> Decision:
        """Prepend a short apology line to a continuation decision's spoken/caption chunks."""
        line = self._phrases.interrupt_prefix()
        spk, cap = _format_chunks([line])
        return decision.model_copy(
            update={
                "speak_chunks": [*spk, *decision.speak_chunks],
                "caption_chunks": [*cap, *decision.caption_chunks],
                "reason": f"continued_{decision.reason}",
            }
        )

    def on_patience_event(
        self,
        stage: PatienceLadderStage,
        merged_text: str = "",
        now: float | None = None,
    ) -> Decision | None:
        """Handle patience ladder events: nudge1, nudge2, or move_on."""
        ts = self._clock() if now is None else now
        if self._phase in ("closing", "done") or not self._nodes:
            return None
        node = self._current_node()
        if stage == "nudge1":
            return self._decision(
                "nudge",
                [self._phrases.nudge()],
                node=node,
                probe_type=self._last_probe_type,
                reason="patience_nudge1",
                now=ts,
                tone="neutral",
            )
        if stage == "nudge2":
            return self._decision(
                "nudge",
                [self._phrases.nudge2()],
                node=node,
                probe_type=self._last_probe_type,
                reason="patience_nudge2",
                now=ts,
                tone="neutral",
            )
        # move_on
        lead = self._phrases.move_on()
        info_count = count_informative_tokens(merged_text)
        if info_count >= 8:
            dec = self.on_answer(
                merged_text,
                now=ts,
                force_answer_closed=True,
                override_transition_prefix=lead,
            )
            if dec.kind in ("ask_probe", "support", "generic_followup"):
                return dec.model_copy(
                    update={
                        "speak_chunks": [*_format_chunks([lead])[0], *dec.speak_chunks],
                        "caption_chunks": [*_format_chunks([lead])[1], *dec.caption_chunks],
                    }
                )
            return dec

        # Thin/empty move_on: silence non-answer with move_on transition.
        state = self._state(node)
        state.turns += 1
        state.dont_know_count += 1
        state.consecutive_stalled_answers = 0
        self._consecutive_weak_or_non += 1
        if self._consecutive_weak_or_non >= 2:
            self._shorten_next_node = True
        started_at = self._last_question_ts if self._last_question_ts is not None else ts
        cov, _hit, _total = self._coverage_stats(node, state)
        self._turns.append(
            TurnRecord(
                index=len(self._turns) + 1,
                node_id=node.node_id,
                intent="dont_know",
                probe_type=self._last_probe_type,
                coverage_after=cov,
                hit_indexes=sorted(state.hit_indexes),
                answer_word_count=len(merged_text.split()),
                started_at=started_at,
                ended_at=ts,
                answer_text=merged_text,
            )
        )
        if self._time_left_s(ts) <= 0:
            return self._close_decision(
                ts, reason="time_up", prefix=lead, tone="neutral", intent="dont_know"
            )
        max_probes, _cap_reason = self._effective_max_probes(node, ts)
        if state.dont_know_count == 1 and state.probes_used < max_probes:
            clarify_pick = self._next_unused_probe(node, state, "clarify")
            if clarify_pick is not None:
                p_idx, p_text = clarify_pick
                sup = self._phrases.supportive() if not state.supportive_used else None
                if sup is not None:
                    state.supportive_used = True
                state.used_probes.add(("clarify", p_idx))
                state.probes_used += 1
                state.probe_type_counts["clarify"] += 1
                state.last_probe_type = "clarify"
                self._last_probe_type = "clarify"
                self._last_question_text = p_text
                self._last_question_ts = ts
                self._reset_silence()
                chunks = [sup, lead, p_text] if sup else [lead, p_text]
                return self._decision(
                    "support" if sup else "ask_probe",
                    chunks,
                    node=node,
                    probe_type="clarify",
                    reason="patience_move_on_support",
                    now=ts,
                    tone="neutral",
                    intent="dont_know",
                )
        return self._pivot_decision(
            ts,
            reason="patience_move_on_pivot",
            prefix=lead,
            positive=False,
            intent="dont_know",
        )

    def expected_signals_for(self, node_id: str | None) -> list[str]:
        """Return expected_signals text for a node_id (for local dev turn log only)."""
        if not node_id:
            return []
        for node in self._nodes:
            if node.node_id == node_id:
                return list(node.expected_signals)
        return []

    def _current_node(self) -> QuestionNode:
        return self._nodes[self._node_idx]

    def _state(self, node: QuestionNode) -> _NodeState:
        st = self._states.get(node.node_id)
        if st is None:
            st = _NodeState()
            self._states[node.node_id] = st
        return st

    def _reset_silence(self) -> None:
        self._silence_stages_sent.clear()

    def _time_left_s(self, now: float) -> float:
        budget_s = float(max(1, self._settings.interview_max_minutes)) * 60.0
        if self._start_ts is None:
            return round(budget_s, 2)
        return round(max(0.0, budget_s - max(0.0, now - self._start_ts)), 2)

    def _is_signals_low(self, node: QuestionNode) -> bool:
        return node.signals_low or (node.node_id in self._low_signal_ids)

    def _effective_max_probes(self, node: QuestionNode, now: float) -> tuple[int, str]:
        cap = max(0, self._settings.interview_max_probes_per_node)
        reason = "max_probes"
        st = self._state(node)
        if st.shortened and cap > 1:
            cap = 1
            reason = "consecutive_weak_cap"
        if self._is_signals_low(node) and cap > 1:
            cap = 1
            reason = "signals_low_cap"
        remaining_nodes = max(1, len(self._nodes) - self._node_idx)
        time_left = self._time_left_s(now)
        if (time_left / remaining_nodes) < TIME_COMPRESSION_SECONDS_PER_NODE and cap > 1:
            cap = 1
            reason = "time_compressed"
        return cap, reason

    def _probe_list(self, node: QuestionNode, probe_type: ProbeType) -> list[str]:
        return list(getattr(node.probes, probe_type))

    def _next_unused_probe(
        self,
        node: QuestionNode,
        state: _NodeState,
        probe_type: ProbeType,
    ) -> tuple[int, str] | None:
        items = self._probe_list(node, probe_type)
        for idx, text in enumerate(items):
            if (probe_type, idx) not in state.used_probes and text.strip():
                return idx, text
        return None

    def _pick_probe(
        self,
        node: QuestionNode,
        state: _NodeState,
        priority_order: tuple[ProbeType, ...],
        *,
        least_used_first: bool = False,
    ) -> tuple[ProbeType, int, str] | None:
        if least_used_first:
            order = tuple(
                sorted(
                    priority_order,
                    key=lambda pt: (state.probe_type_counts[pt], priority_order.index(pt)),
                )
            )
        else:
            order = priority_order

        deferred: tuple[ProbeType, int, str] | None = None
        for pt in order:
            cand = self._next_unused_probe(node, state, pt)
            if cand is None:
                continue
            idx, text = cand
            if pt == state.last_probe_type:
                if deferred is None:
                    deferred = (pt, idx, text)
                continue
            return pt, idx, text
        return deferred

    def _coverage_stats(self, node: QuestionNode, state: _NodeState) -> tuple[float, int, int]:
        total = len(node.expected_signals)
        hit = len(state.hit_indexes)
        cov = round(hit / total, 4) if total > 0 else 0.0
        return cov, hit, total

    def _decision(
        self,
        kind: DecisionKind,
        raw_chunks: list[str],
        *,
        node: QuestionNode | None,
        probe_type: ProbeType | None,
        reason: str,
        now: float,
        tone: Tone = "neutral",
        intent: TurnIntent | None = None,
        flags: dict[str, bool] | None = None,
        answered_stats: tuple[float, int, int] | None = None,
    ) -> Decision:
        speak, caption = _format_chunks(raw_chunks)
        if node is not None:
            st = self._state(node)
            cov, hit, total = self._coverage_stats(node, st)
            hit_idxs = sorted(st.hit_indexes)
            probes_used = st.probes_used
            node_id: str | None = node.node_id
            node_index = min(self._node_idx + 1, len(self._nodes))
        else:
            cov, hit, total, probes_used, node_id = 0.0, 0, 0, 0, None
            hit_idxs = []
            node_index = len(self._nodes)
        ans_cov = answered_stats[0] if answered_stats is not None else None
        ans_hit = answered_stats[1] if answered_stats is not None else None
        ans_tot = answered_stats[2] if answered_stats is not None else None
        return Decision(
            kind=kind,
            speak_chunks=speak,
            caption_chunks=caption,
            node_id=node_id,
            probe_type=probe_type,
            reason=reason,
            tone=tone,
            intent=intent,
            flags=flags if flags is not None else {},
            coverage=cov,
            signals_hit=hit,
            signals_total=total,
            answered_cov=ans_cov,
            answered_hits=ans_hit,
            answered_total=ans_tot,
            hit_indexes=hit_idxs,
            time_left_s=self._time_left_s(now),
            node_index=node_index,
            node_total=len(self._nodes),
            phase=self._phase,
            probes_used=probes_used,
        )

    def _close_decision(
        self,
        now: float,
        reason: str,
        prefix: str | None = None,
        *,
        tone: Tone = "neutral",
        intent: TurnIntent | None = None,
        flags: dict[str, bool] | None = None,
    ) -> Decision:
        self._phase = "done"
        self._pending_confirm_end = False
        self._reset_silence()
        close_line = closing(self._graph.meta.project_name)
        chunks = [prefix, close_line] if prefix else [close_line]
        node = self._current_node() if self._nodes else None
        answered_stats = (
            self._coverage_stats(node, self._state(node)) if node is not None else None
        )
        return self._decision(
            "close",
            chunks,
            node=node,
            probe_type=None,
            reason=reason,
            now=now,
            tone=tone,
            intent=intent,
            flags=flags,
            answered_stats=answered_stats,
        )

    def _maybe_wrap_up_hint(self) -> str | None:
        if self._consecutive_weak_or_non >= 3 and not self._wrap_up_hint_used:
            self._wrap_up_hint_used = True
            return self._phrases.wrap_up_hint()
        return None

    def _pivot_decision(
        self,
        now: float,
        reason: str,
        prefix: str | None = None,
        *,
        positive: bool = False,
        supportive_lead: str | None = None,
        intent: TurnIntent | None = None,
        flags: dict[str, bool] | None = None,
    ) -> Decision:
        tone: Tone = "positive" if positive else "neutral"
        prev_node = self._current_node()
        answered_stats = self._coverage_stats(prev_node, self._state(prev_node))
        if self._node_idx + 1 >= len(self._nodes):
            lead_close = supportive_lead if supportive_lead is not None else prefix
            return self._close_decision(
                now,
                reason=f"{reason}_last_node",
                prefix=lead_close,
                tone="neutral",
                intent=intent,
                flags=flags,
            )
        self._node_idx += 1
        next_node = self._current_node()
        next_state = self._state(next_node)
        if self._shorten_next_node:
            next_state.shortened = True
            self._shorten_next_node = False
        self._visited_nodes.add(next_node.node_id)
        self._last_question_text = next_node.seed_question
        self._last_question_ts = now
        self._last_probe_type = None
        self._reset_silence()

        wrap_hint = self._maybe_wrap_up_hint() if not positive else None
        if wrap_hint is not None:
            lead = wrap_hint
        elif prefix is not None:
            lead = prefix
        else:
            lead = self._phrases.transition(positive=positive)
        if supportive_lead:
            lead = f"{supportive_lead} {lead}"
        return self._decision(
            "pivot",
            [lead, next_node.seed_question],
            node=next_node,
            probe_type=None,
            reason=reason,
            now=now,
            tone=tone,
            intent=intent,
            flags=flags,
            answered_stats=answered_stats,
        )

    def _is_strong_on_node(self, node: QuestionNode, state: _NodeState) -> bool:
        cov, _hit, _total = self._coverage_stats(node, state)
        return cov >= self._settings.interview_strong_coverage

    def on_start(self, now: float | None = None) -> Decision:
        """Start the interview: emit greeting + first node seed question."""
        ts = self._clock() if now is None else now
        if not self._nodes:
            return self._close_decision(ts, reason="empty_graph")
        self._start_ts = ts
        self._last_question_ts = ts
        self._phase = "asking"
        self._node_idx = 0
        self._pending_confirm_end = False
        self._reset_silence()
        first = self._nodes[0]
        self._visited_nodes.add(first.node_id)
        self._last_question_text = first.seed_question
        self._last_probe_type = None
        greet = greeting(self._graph.meta.project_name)
        return self._decision(
            "ask_seed",
            [greet, first.seed_question],
            node=first,
            probe_type=None,
            reason="start_seed",
            now=ts,
            tone="neutral",
        )

    def mark_ended_early(self, now: float | None = None) -> Decision:
        """Close the interview early (e.g. client clicked End interview)."""
        ts = self._clock() if now is None else now
        return self._close_decision(ts, reason="client_end", tone="neutral")

    def ack_thinking(self, now: float | None = None) -> Decision:
        """Return a one-time neutral thinking acknowledgement without advancing state."""
        ts = self._clock() if now is None else now
        node = self._current_node() if self._nodes else None
        return self._decision(
            "ack_thinking",
            [self._phrases.ack_thinking()],
            node=node,
            probe_type=self._last_probe_type,
            reason="ack_thinking",
            now=ts,
            tone="neutral",
            intent="thinking",
        )

    def on_silence(self, stage: SilenceStage, now: float | None = None) -> Decision | None:
        """Handle silence escalation stages (nudge, repeat, give_up), each once per question."""
        ts = self._clock() if now is None else now
        if self._phase in ("closing", "done") or not self._nodes:
            return None
        if stage in self._silence_stages_sent:
            return None
        self._silence_stages_sent.add(stage)

        node = self._current_node()
        state = self._state(node)

        if stage == "nudge":
            return self._decision(
                "nudge",
                [self._phrases.nudge()],
                node=node,
                probe_type=self._last_probe_type,
                reason="silence_nudge",
                now=ts,
                tone="neutral",
            )

        if stage == "repeat":
            question = self._last_question_text or node.seed_question
            return self._decision(
                "repeat",
                [self._phrases.silence_repeat_prefix(), question],
                node=node,
                probe_type=self._last_probe_type,
                reason="silence_repeat",
                now=ts,
                tone="neutral",
            )

        # give_up: counts as a silence non-answer per the dont_know ladder.
        state.turns += 1
        state.dont_know_count += 1
        state.consecutive_stalled_answers = 0
        self._consecutive_weak_or_non += 1
        if self._consecutive_weak_or_non >= 2:
            self._shorten_next_node = True
        started_at = self._last_question_ts if self._last_question_ts is not None else ts
        cov, _hit, _total = self._coverage_stats(node, state)
        self._turns.append(
            TurnRecord(
                index=len(self._turns) + 1,
                node_id=node.node_id,
                intent="dont_know",
                probe_type=self._last_probe_type,
                coverage_after=cov,
                hit_indexes=sorted(state.hit_indexes),
                answer_word_count=0,
                started_at=started_at,
                ended_at=ts,
                answer_text="",
            )
        )

        if self._time_left_s(ts) <= 0:
            return self._close_decision(ts, reason="time_up", tone="neutral", intent="dont_know")

        max_probes, _cap_reason = self._effective_max_probes(node, ts)
        if state.dont_know_count == 1:
            sup = self._phrases.supportive() if not state.supportive_used else None
            if sup is not None:
                state.supportive_used = True
            if state.probes_used < max_probes:
                clarify_pick = self._next_unused_probe(node, state, "clarify")
                if clarify_pick is not None:
                    p_idx, p_text = clarify_pick
                    state.used_probes.add(("clarify", p_idx))
                    state.probes_used += 1
                    state.probe_type_counts["clarify"] += 1
                    state.last_probe_type = "clarify"
                    self._last_probe_type = "clarify"
                    self._last_question_text = p_text
                    self._last_question_ts = ts
                    self._reset_silence()
                    chunks = [sup, p_text] if sup else [p_text]
                    return self._decision(
                        "support",
                        chunks,
                        node=node,
                        probe_type="clarify",
                        reason="silence_give_up_support",
                        now=ts,
                        tone="neutral",
                        intent="dont_know",
                    )
            return self._pivot_decision(
                ts,
                reason="silence_give_up_pivot",
                positive=False,
                supportive_lead=sup,
                intent="dont_know",
            )

        return self._pivot_decision(
            ts,
            reason="silence_give_up_pivot",
            positive=False,
            intent="dont_know",
        )

    def _emit_support_or_clarify(
        self,
        node: QuestionNode,
        state: _NodeState,
        *,
        ts: float,
        cls: TurnClassification,
        flags: dict[str, bool],
        max_probes: int,
        support_reason: str,
        pivot_reason: str,
        force_supportive_on_pivot: bool,
    ) -> Decision:
        sup: str | None = None
        if not state.supportive_used:
            state.supportive_used = True
            sup = self._phrases.supportive()
        if state.probes_used < max_probes:
            clarify_pick = self._next_unused_probe(node, state, "clarify")
            if clarify_pick is not None:
                p_idx, p_text = clarify_pick
                state.used_probes.add(("clarify", p_idx))
                state.probes_used += 1
                state.probe_type_counts["clarify"] += 1
                state.last_probe_type = "clarify"
                self._last_probe_type = "clarify"
                self._last_question_text = p_text
                self._last_question_ts = ts
                self._reset_silence()
                chunks = [sup, p_text] if sup else [p_text]
                return self._decision(
                    "support" if sup is not None else "ask_probe",
                    chunks,
                    node=node,
                    probe_type="clarify",
                    reason=support_reason,
                    now=ts,
                    tone="neutral",
                    intent=cls.intent,
                    flags=flags,
                )
        return self._pivot_decision(
            ts,
            reason=pivot_reason,
            positive=False,
            supportive_lead=sup if force_supportive_on_pivot else None,
            intent=cls.intent,
            flags=flags,
        )

    def on_answer(
        self,
        text: str,
        now: float | None = None,
        *,
        force_answer_closed: bool = False,
        override_transition_prefix: str | None = None,
        allow_bare_repeat: bool = False,
    ) -> Decision:
        """Classify candidate utterance, update coverage/state, and return next Decision."""
        ts = self._clock() if now is None else now
        if self._phase in ("closing", "done") or not self._nodes:
            return self._decision(
                "close",
                [],
                node=self._current_node() if self._nodes else None,
                probe_type=None,
                reason="already_done",
                now=ts,
                tone="neutral",
            )
        if self._start_ts is None:
            self._start_ts = ts

        node = self._current_node()
        state = self._state(node)
        started_at = self._last_question_ts if self._last_question_ts is not None else ts

        # Handle confirm_end response turn before normal classification.
        if self._pending_confirm_end:
            self._pending_confirm_end = False
            if is_yes_like(text):
                state.turns += 1
                cov, _hit, _total = self._coverage_stats(node, state)
                self._turns.append(
                    TurnRecord(
                        index=len(self._turns) + 1,
                        node_id=node.node_id,
                        intent="finish_request",
                        probe_type=self._last_probe_type,
                        coverage_after=cov,
                        hit_indexes=sorted(state.hit_indexes),
                        answer_word_count=len(text.split()),
                        started_at=started_at,
                        ended_at=ts,
                        answer_text=text,
                    )
                )
                return self._close_decision(
                    ts,
                    reason="user_finish_confirmed",
                    tone="neutral",
                    intent="finish_request",
                )
            if is_no_like(text):
                question = self._last_question_text or node.seed_question
                self._last_question_ts = ts
                self._reset_silence()
                return self._decision(
                    "repeat",
                    [self._phrases.repeat_prefix(), question],
                    node=node,
                    probe_type=self._last_probe_type,
                    reason="confirm_end_declined",
                    now=ts,
                    tone="neutral",
                )
            # Anything else falls through and is treated as an answer to the current question.

        state.turns += 1
        cls = classify_turn(text)
        if allow_bare_repeat and is_bare_repeat(text):
            cls = cls.model_copy(update={"intent": "repeat_request"})
        if force_answer_closed:
            cls = cls.model_copy(update={"intent": "answer", "answer_closed": True})
        intent = cls.intent
        flags = _flags_dict(cls)

        def _record(probe_asked: ProbeType | None) -> None:
            cov, _hit, _total = self._coverage_stats(node, state)
            self._turns.append(
                TurnRecord(
                    index=len(self._turns) + 1,
                    node_id=node.node_id,
                    intent=intent,
                    hedged=cls.hedged,
                    answer_closed=cls.answer_closed,
                    thin=cls.thin,
                    technical=cls.technical,
                    probe_type=probe_asked,
                    coverage_after=cov,
                    hit_indexes=sorted(state.hit_indexes),
                    answer_word_count=len(text.split()),
                    started_at=started_at,
                    ended_at=ts,
                    answer_text=text,
                )
            )

        # Explicit user control intents first.
        if intent == "finish_request":
            self._pending_confirm_end = True
            self._reset_silence()
            _record(self._last_probe_type)
            return self._decision(
                "confirm_end",
                [self._phrases.confirm_end()],
                node=node,
                probe_type=self._last_probe_type,
                reason="confirm_end",
                now=ts,
                tone="neutral",
                intent=intent,
                flags=flags,
            )

        if intent == "thinking":
            return self.ack_thinking(now=ts)

        if intent == "attention_check":
            question = self._last_question_text or node.seed_question
            self._last_question_ts = ts
            self._reset_silence()
            return self._decision(
                "repeat",
                [self._phrases.attention_ack(), question],
                node=node,
                probe_type=self._last_probe_type,
                reason="attention_check",
                now=ts,
                tone="neutral",
                intent=intent,
                flags=flags,
            )

        if intent == "repeat_request":
            _record(self._last_probe_type)
            question = self._last_question_text or node.seed_question
            self._last_question_ts = ts
            self._reset_silence()
            return self._decision(
                "repeat",
                [self._phrases.repeat_prefix(), question],
                node=node,
                probe_type=self._last_probe_type,
                reason="repeat_request",
                now=ts,
                tone="neutral",
                intent=intent,
                flags=flags,
            )

        if intent == "skip_request":
            _record(self._last_probe_type)
            if self._time_left_s(ts) <= 0:
                return self._close_decision(
                    ts,
                    reason="time_up",
                    prefix=self._phrases.skip_ack(),
                    tone="neutral",
                    intent=intent,
                    flags=flags,
                )
            dec = self._pivot_decision(
                ts,
                reason="user_skip",
                prefix=self._phrases.skip_ack(),
                positive=False,
                intent=intent,
                flags=flags,
            )
            return dec.model_copy(update={"kind": "skip" if dec.kind == "pivot" else dec.kind})

        if intent == "clarify_request":
            clarify_pick = self._next_unused_probe(node, state, "clarify")
            if clarify_pick is not None:
                p_idx, p_text = clarify_pick
                state.used_probes.add(("clarify", p_idx))
                state.probes_used += 1
                state.probe_type_counts["clarify"] += 1
                state.last_probe_type = "clarify"
                self._last_probe_type = "clarify"
                self._last_question_text = p_text
                self._last_question_ts = ts
                self._reset_silence()
                _record("clarify")
                return self._decision(
                    "ask_probe",
                    [p_text],
                    node=node,
                    probe_type="clarify",
                    reason="user_clarify_probe",
                    now=ts,
                    tone="neutral",
                    intent=intent,
                    flags=flags,
                )
            state.probes_used += 1
            question = self._last_question_text or node.seed_question
            self._last_question_ts = ts
            self._reset_silence()
            _record(self._last_probe_type)
            return self._decision(
                "repeat",
                [self._phrases.repeat_prefix(), question],
                node=node,
                probe_type=self._last_probe_type,
                reason="user_clarify_repeat",
                now=ts,
                tone="neutral",
                intent=intent,
                flags=flags,
            )

        # Match signals on answers (and update cumulative hits).
        prev_hit_count = len(state.hit_indexes)
        if intent == "answer":
            sm = match_signals(text, node.expected_signals)
            state.hit_indexes.update(sm.hit_indexes)
        added_new_hit = len(state.hit_indexes) > prev_hit_count
        info_count = count_informative_tokens(text)
        if intent == "answer" and not cls.hedged and info_count >= 8 and not added_new_hit:
            state.consecutive_stalled_answers += 1
        else:
            state.consecutive_stalled_answers = 0

        coverage, _hit, _total = self._coverage_stats(node, state)
        weak_t = self._settings.interview_weak_coverage
        is_weak_or_non = intent in ("dont_know", "ack_only") or (
            intent == "answer" and coverage < weak_t
        )
        if is_weak_or_non:
            self._consecutive_weak_or_non += 1
            if self._consecutive_weak_or_non >= 2:
                self._shorten_next_node = True
        else:
            self._consecutive_weak_or_non = 0

        _record(self._last_probe_type)

        if self._time_left_s(ts) <= 0:
            return self._close_decision(
                ts, reason="time_up", tone="neutral", intent=intent, flags=flags
            )

        max_probes, cap_reason = self._effective_max_probes(node, ts)
        strong_now = self._is_strong_on_node(node, state)

        # dont_know ladder: 1st -> supportive + clarify (or supportive + pivot); 2nd -> pivot.
        if intent == "dont_know":
            state.dont_know_count += 1
            if state.dont_know_count == 1:
                return self._emit_support_or_clarify(
                    node,
                    state,
                    ts=ts,
                    cls=cls,
                    flags=flags,
                    max_probes=max_probes,
                    support_reason="dont_know_support",
                    pivot_reason="dont_know_support_pivot",
                    force_supportive_on_pivot=True,
                )
            return self._pivot_decision(
                ts,
                reason="dont_know_pivot",
                positive=False,
                intent=intent,
                flags=flags,
            )

        # ack_only: answer_closed respects coverage; plain ack follows non-answer ladder.
        if intent == "ack_only":
            if cls.answer_closed:
                if coverage < weak_t and state.probes_used < max_probes:
                    clarify_pick = self._next_unused_probe(node, state, "clarify")
                    if clarify_pick is not None:
                        p_idx, p_text = clarify_pick
                        return self._emit_probe(
                            node,
                            state,
                            ("clarify", p_idx, p_text),
                            reason="answer_closed_clarify",
                            now=ts,
                            tone="neutral",
                            intent=intent,
                            flags=flags,
                        )
                return self._pivot_decision(
                    ts,
                    reason="answer_closed_pivot",
                    positive=strong_now,
                    intent=intent,
                    flags=flags,
                )
            return self._emit_support_or_clarify(
                node,
                state,
                ts=ts,
                cls=cls,
                flags=flags,
                max_probes=max_probes,
                support_reason="ack_only_support",
                pivot_reason="ack_only_pivot",
                force_supportive_on_pivot=False,
            )

        # Answer policy.
        if state.probes_used >= max_probes:
            return self._pivot_decision(
                ts,
                reason=cap_reason,
                positive=strong_now,
                intent=intent,
                flags=flags,
            )

        if cls.answer_closed:
            if coverage >= weak_t:
                return self._pivot_decision(
                    ts,
                    reason="answer_closed_pivot",
                    prefix=override_transition_prefix,
                    positive=strong_now and override_transition_prefix is None,
                    intent=intent,
                    flags=flags,
                )
            clarify_pick = self._next_unused_probe(node, state, "clarify")
            if clarify_pick is not None:
                p_idx, p_text = clarify_pick
                return self._emit_probe(
                    node,
                    state,
                    ("clarify", p_idx, p_text),
                    reason="answer_closed_clarify",
                    now=ts,
                    tone="neutral",
                    intent=intent,
                    flags=flags,
                )
            return self._pivot_decision(
                ts,
                reason="answer_closed_pivot",
                prefix=override_transition_prefix,
                positive=False,
                intent=intent,
                flags=flags,
            )

        if strong_now:
            if state.probes_used == 0:
                pick = self._pick_probe(node, state, _STRONG_PROBE_ORDER, least_used_first=True)
                if pick is not None:
                    return self._emit_probe(
                        node,
                        state,
                        pick,
                        reason="strong_deepen",
                        now=ts,
                        tone="positive",
                        intent=intent,
                        flags=flags,
                    )
            return self._pivot_decision(
                ts,
                reason="strong_coverage_pivot",
                positive=True,
                intent=intent,
                flags=flags,
            )

        if state.consecutive_stalled_answers >= 2:
            return self._pivot_decision(
                ts,
                reason="stalled_pivot",
                positive=False,
                intent=intent,
                flags=flags,
            )

        if coverage < weak_t:
            if cls.hedged:
                return self._emit_support_or_clarify(
                    node,
                    state,
                    ts=ts,
                    cls=cls,
                    flags=flags,
                    max_probes=max_probes,
                    support_reason="hedged_weak_clarify",
                    pivot_reason="hedged_weak_pivot",
                    force_supportive_on_pivot=True,
                )

            pick = self._pick_probe(node, state, _WEAK_PROBE_ORDER)
            if pick is not None:
                return self._emit_probe(
                    node,
                    state,
                    pick,
                    reason="weak_clarify",
                    now=ts,
                    tone="neutral",
                    intent=intent,
                    flags=flags,
                )

            if (
                cls.thin
                and not state.generic_followup_used
                and state.dont_know_count == 0
                and state.probes_used < max_probes
            ):
                state.generic_followup_used = True
                state.probes_used += 1
                followup = self._phrases.generic_followup()
                self._last_question_text = followup
                self._last_question_ts = ts
                self._reset_silence()
                return self._decision(
                    "generic_followup",
                    [followup],
                    node=node,
                    probe_type=self._last_probe_type,
                    reason="thin_generic_followup",
                    now=ts,
                    tone="neutral",
                    intent=intent,
                    flags=flags,
                )

            sup_lead: str | None = None
            if not state.supportive_used:
                state.supportive_used = True
                sup_lead = self._phrases.supportive()
            return self._pivot_decision(
                ts,
                reason="weak_pivot",
                positive=False,
                supportive_lead=sup_lead,
                intent=intent,
                flags=flags,
            )

        pick = self._pick_probe(node, state, _PARTIAL_PROBE_ORDER)
        if pick is not None:
            return self._emit_probe(
                node,
                state,
                pick,
                reason="partial_probe",
                now=ts,
                tone="neutral",
                intent=intent,
                flags=flags,
            )
        return self._pivot_decision(
            ts,
            reason="no_unused_probes",
            positive=False,
            intent=intent,
            flags=flags,
        )

    def _emit_probe(
        self,
        node: QuestionNode,
        state: _NodeState,
        pick: tuple[ProbeType, int, str],
        *,
        reason: str,
        now: float,
        tone: Tone = "neutral",
        intent: TurnIntent | None = None,
        flags: dict[str, bool] | None = None,
    ) -> Decision:
        pt, idx, text = pick
        state.used_probes.add((pt, idx))
        state.probes_used += 1
        state.probe_type_counts[pt] += 1
        state.last_probe_type = pt
        self._last_probe_type = pt
        self._last_question_text = text
        self._last_question_ts = now
        self._reset_silence()
        return self._decision(
            "ask_probe",
            [text],
            node=node,
            probe_type=pt,
            reason=reason,
            now=now,
            tone=tone,
            intent=intent,
            flags=flags,
        )
