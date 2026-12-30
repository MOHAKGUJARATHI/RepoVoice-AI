"""Pure deterministic Probe Controller over an in-memory QuestionGraph (no I/O, no LLM)."""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from app.builder.schemas import QuestionGraph, QuestionNode
from app.config import Settings
from app.interview.intents import TurnIntent, classify_turn
from app.interview.phrases import PhrasePicker, closing, greeting
from app.interview.signal_match import match_signals
from app.voice.speakable import to_caption_text, to_speakable

ProbeType = Literal["clarify", "edge_case", "trade_off", "scale"]
Phase = Literal["greeting", "asking", "closing", "done"]
DecisionKind = Literal["ask_seed", "ask_probe", "support", "pivot", "repeat", "skip", "close"]
Tone = Literal["positive", "neutral"]

TIME_COMPRESSION_SECONDS_PER_NODE = 90.0
_STRONG_PROBE_ORDER: tuple[ProbeType, ...] = ("trade_off", "scale", "edge_case")
_WEAK_PROBE_ORDER: tuple[ProbeType, ...] = ("clarify",)
_PARTIAL_PROBE_ORDER: tuple[ProbeType, ...] = ("edge_case", "trade_off", "clarify", "scale")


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
    coverage: float = 0.0
    signals_hit: int = 0
    signals_total: int = 0
    hit_indexes: list[int] = []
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
    shortened: bool = False
    turns: int = 0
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
        return Decision(
            kind=kind,
            speak_chunks=speak,
            caption_chunks=caption,
            node_id=node_id,
            probe_type=probe_type,
            reason=reason,
            tone=tone,
            coverage=cov,
            signals_hit=hit,
            signals_total=total,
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
    ) -> Decision:
        self._phase = "done"
        close_line = closing(self._graph.meta.project_name)
        chunks = [prefix, close_line] if prefix else [close_line]
        node = self._current_node() if self._nodes else None
        return self._decision(
            "close",
            chunks,
            node=node,
            probe_type=None,
            reason=reason,
            now=now,
            tone=tone,
        )

    def _pivot_decision(
        self,
        now: float,
        reason: str,
        prefix: str | None = None,
        *,
        positive: bool = False,
        supportive_lead: str | None = None,
    ) -> Decision:
        tone: Tone = "positive" if positive else "neutral"
        if self._node_idx + 1 >= len(self._nodes):
            lead_close = supportive_lead if supportive_lead is not None else prefix
            return self._close_decision(
                now,
                reason=f"{reason}_last_node",
                prefix=lead_close,
                tone="neutral",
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
        lead = prefix if prefix is not None else self._phrases.transition(positive=positive)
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

    def on_answer(self, text: str, now: float | None = None) -> Decision:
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
        state.turns += 1
        started_at = self._last_question_ts if self._last_question_ts is not None else ts
        intent = classify_turn(text)

        def _record(probe_asked: ProbeType | None) -> None:
            cov, _hit, _total = self._coverage_stats(node, state)
            self._turns.append(
                TurnRecord(
                    index=len(self._turns) + 1,
                    node_id=node.node_id,
                    intent=intent,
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
            _record(self._last_probe_type)
            return self._close_decision(ts, reason="user_finish", tone="neutral")

        if intent == "repeat_request":
            _record(self._last_probe_type)
            question = self._last_question_text or node.seed_question
            self._last_question_ts = ts
            return self._decision(
                "repeat",
                [self._phrases.repeat_prefix(), question],
                node=node,
                probe_type=self._last_probe_type,
                reason="repeat_request",
                now=ts,
                tone="neutral",
            )

        if intent == "skip_request":
            _record(self._last_probe_type)
            if self._time_left_s(ts) <= 0:
                return self._close_decision(
                    ts, reason="time_up", prefix=self._phrases.skip_ack(), tone="neutral"
                )
            dec = self._pivot_decision(
                ts, reason="user_skip", prefix=self._phrases.skip_ack(), positive=False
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
                _record("clarify")
                return self._decision(
                    "ask_probe",
                    [p_text],
                    node=node,
                    probe_type="clarify",
                    reason="user_clarify_probe",
                    now=ts,
                    tone="neutral",
                )
            state.probes_used += 1
            question = self._last_question_text or node.seed_question
            self._last_question_ts = ts
            _record(self._last_probe_type)
            return self._decision(
                "repeat",
                [self._phrases.repeat_prefix(), question],
                node=node,
                probe_type=self._last_probe_type,
                reason="user_clarify_repeat",
                now=ts,
                tone="neutral",
            )

        # Match signals on answers (and update cumulative hits).
        if intent == "answer":
            sm = match_signals(text, node.expected_signals)
            state.hit_indexes.update(sm.hit_indexes)

        coverage, _hit, _total = self._coverage_stats(node, state)
        is_weak_or_non = (
            intent == "non_answer"
            or (intent == "answer" and coverage < self._settings.interview_weak_coverage)
        )
        if is_weak_or_non:
            self._consecutive_weak_or_non += 1
            if self._consecutive_weak_or_non >= 2:
                self._shorten_next_node = True
        else:
            self._consecutive_weak_or_non = 0

        _record(self._last_probe_type)

        # Stop immediately after recording this turn if time budget ran out.
        if self._time_left_s(ts) <= 0:
            return self._close_decision(ts, reason="time_up", tone="neutral")

        max_probes, cap_reason = self._effective_max_probes(node, ts)
        strong_now = self._is_strong_on_node(node, state)

        if intent == "non_answer":
            if not state.supportive_used and state.probes_used < max_probes:
                clarify_pick = self._next_unused_probe(node, state, "clarify")
                if clarify_pick is not None:
                    p_idx, p_text = clarify_pick
                    state.supportive_used = True
                    state.used_probes.add(("clarify", p_idx))
                    state.probes_used += 1
                    state.probe_type_counts["clarify"] += 1
                    state.last_probe_type = "clarify"
                    self._last_probe_type = "clarify"
                    self._last_question_text = p_text
                    self._last_question_ts = ts
                    return self._decision(
                        "support",
                        [self._phrases.supportive(), p_text],
                        node=node,
                        probe_type="clarify",
                        reason="non_answer_support",
                        now=ts,
                        tone="neutral",
                    )
            return self._pivot_decision(ts, reason="non_answer_pivot", positive=False)

        # Answer policy.
        if state.probes_used >= max_probes:
            return self._pivot_decision(ts, reason=cap_reason, positive=strong_now)

        if strong_now:
            if state.probes_used == 0:
                pick = self._pick_probe(
                    node, state, _STRONG_PROBE_ORDER, least_used_first=True
                )
                if pick is not None:
                    return self._emit_probe(
                        node, state, pick, reason="strong_deepen", now=ts, tone="positive"
                    )
            return self._pivot_decision(ts, reason="strong_coverage_pivot", positive=True)

        if coverage < self._settings.interview_weak_coverage:
            # Weak answer: ONLY unused clarify probe, never escalate to edge_case/trade_off/scale.
            pick = self._pick_probe(node, state, _WEAK_PROBE_ORDER)
            if pick is not None:
                return self._emit_probe(
                    node, state, pick, reason="weak_clarify", now=ts, tone="neutral"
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
            )

        pick = self._pick_probe(node, state, _PARTIAL_PROBE_ORDER)
        if pick is not None:
            return self._emit_probe(
                node, state, pick, reason="partial_probe", now=ts, tone="neutral"
            )
        return self._pivot_decision(ts, reason="no_unused_probes", positive=False)

    def _emit_probe(
        self,
        node: QuestionNode,
        state: _NodeState,
        pick: tuple[ProbeType, int, str],
        *,
        reason: str,
        now: float,
        tone: Tone = "neutral",
    ) -> Decision:
        pt, idx, text = pick
        state.used_probes.add((pt, idx))
        state.probes_used += 1
        state.probe_type_counts[pt] += 1
        state.last_probe_type = pt
        self._last_probe_type = pt
        self._last_question_text = text
        self._last_question_ts = now
        return self._decision(
            "ask_probe",
            [text],
            node=node,
            probe_type=pt,
            reason=reason,
            now=now,
            tone=tone,
        )
