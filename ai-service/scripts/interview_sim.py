"""Text-only deterministic interview simulator for two-regime adaptive turn-taking."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import cast

_AI_SERVICE_ROOT = Path(__file__).resolve().parent.parent
if str(_AI_SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(_AI_SERVICE_ROOT))

from app.config import Settings, get_settings  # noqa: E402
from app.interview.controller import (  # noqa: E402
    ControllerSnapshot,
    Decision,
    InterviewController,
    load_interview_graph,
)
from app.interview.intents import classify_turn, count_informative_tokens  # noqa: E402
from app.interview.turn_taking import (  # noqa: E402
    APOLOGY_MAX_INFO_WORDS,
    BARE_REPEAT_WINDOW_S,
    TurnAggregator,
    TurnPoll,
)


def _format_flags(flags: dict[str, bool]) -> str:
    active = [k for k, v in flags.items() if v]
    return ",".join(active) if active else "-"


def _print_decision(
    label: str,
    dec: Decision,
    *,
    kind_label: str | None = None,
    regime: str | None = None,
    stage: str | None = None,
    silence_ms: int | None = None,
    base_ms: int | None = None,
    rollbacks: int | None = None,
    intent: str | None = None,
    flags: dict[str, bool] | None = None,
) -> None:
    extras: list[str] = []
    if regime is not None:
        extras.append(f"regime={regime}")
    if kind_label is not None:
        extras.append(f"assess={kind_label}")
    if stage is not None:
        extras.append(f"stage={stage}")
    if silence_ms is not None:
        extras.append(f"silence={silence_ms}ms")
    if base_ms is not None:
        extras.append(f"base={base_ms}ms")
    if rollbacks is not None:
        extras.append(f"rb={rollbacks}")
    if intent is not None:
        extras.append(f"intent={intent}")
    if flags is not None:
        extras.append(f"flags={_format_flags(flags)}")
    extra_str = (" " + " ".join(extras)) if extras else ""
    answered_str = ""
    if (
        dec.answered_cov is not None
        and dec.answered_hits is not None
        and dec.answered_total is not None
    ):
        answered_str = (
            f" answered_cov={dec.answered_cov:.2f}"
            f" answered_hits={dec.answered_hits}/{dec.answered_total}"
        )
    print(
        f"[{label}] kind={dec.kind} phase={dec.phase} node={dec.node_index}/{dec.node_total} "
        f"({dec.node_id or '-'}) probe={dec.probe_type or '-'} tone={dec.tone}{answered_str} "
        f"cov={dec.coverage:.2f} signals={dec.signals_hit}/{dec.signals_total} "
        f"time_left={dec.time_left_s:.1f}s reason={dec.reason}{extra_str}"
    )
    print(f"  AI: {' '.join(dec.caption_chunks)}")


class _SimRunner:
    def __init__(self, ctrl: InterviewController, settings: Settings) -> None:
        self.ctrl = ctrl
        self.settings = settings
        self.now = 0.0
        self.agg = TurnAggregator(
            settings,
            clock=lambda: self.now,
            pending_confirm_end_fn=lambda: ctrl.pending_confirm_end,
            peek_coverage_fn=ctrl.peek_coverage,
        )
        self.prev_snap: ControllerSnapshot | None = None
        self.prev_merged: str = ""
        self.prev_started_at: float | None = None
        self.prev_node_key: str | None = None
        self.rollbacks_on_question: int = 0
        self.apology_pending = False
        self.turn_idx = 0

    def _can_rollback(self) -> bool:
        return (
            self.prev_snap is not None
            and self.prev_started_at is not None
            and self.rollbacks_on_question < self.settings.interview_max_rollbacks_per_question
            and (self.now - self.prev_started_at)
            <= self.settings.interview_continuation_window_s + 1e-9
        )

    def advance_until(self, limit_ts: float) -> None:
        while self.ctrl.phase != "done":
            poll = self.agg.poll(now=self.now)
            if poll.state == "idle":
                break
            if poll.next_event == "apology":
                self.apology_pending = False
                ap = self.ctrl.apology_decision(now=self.now)
                self.agg.keep_open_after_apology(now=self.now)
                print(f"  [t={self.now:.2f}s apology after silence]")
                _print_decision(
                    f"turn {self.turn_idx}:apology",
                    ap,
                    kind_label="empty",
                    regime="no_answer",
                    stage="none",
                    base_ms=self.agg.base_ms,
                    rollbacks=self.rollbacks_on_question,
                )
                continue
            if poll.ack_thinking:
                ack = self.ctrl.ack_thinking(now=self.now)
                _print_decision(
                    f"turn {self.turn_idx}:ack",
                    ack,
                    kind_label="thinking",
                    regime=poll.regime,
                    stage=poll.patience_stage,
                    base_ms=self.agg.base_ms,
                    intent="thinking",
                )
            if poll.next_event in ("nudge1", "nudge2") and poll.state == "holding":
                ev = poll.next_event
                dec = self.ctrl.on_patience_event(ev, poll.merged_text, now=self.now)
                if dec is not None:
                    print(f"  [t={self.now:.2f}s ladder -> {ev}]")
                    _print_decision(
                        f"turn {self.turn_idx}:{ev}",
                        dec,
                        kind_label=(poll.assessment.kind if poll.assessment else "empty"),
                        regime="no_answer",
                        stage=ev,
                        base_ms=self.agg.base_ms,
                    )
            elif poll.state == "ready":
                self._dispatch(poll)
                break
            if poll.deadline is None or poll.deadline > limit_ts + 1e-9:
                break
            self.now = poll.deadline

    def _dispatch(self, poll: TurnPoll) -> None:
        kind_label = poll.assessment.kind if poll.assessment else "-"
        if poll.next_event == "move_on":
            self.apology_pending = False
            dec = self.ctrl.on_patience_event("move_on", poll.merged_text, now=self.now)
            if dec is not None:
                self.agg.record_clean_decision()
                print(f"  [t={self.now:.2f}s ladder -> move_on]")
                _print_decision(
                    f"turn {self.turn_idx}:move_on",
                    dec,
                    kind_label=kind_label,
                    regime="no_answer",
                    stage="move_on",
                    base_ms=self.agg.base_ms,
                    rollbacks=self.rollbacks_on_question,
                    intent=dec.intent,
                    flags=dec.flags,
                )
                if dec.kind != "close":
                    self.agg.note_interviewer_finished(now=self.now)
            return

        was_cont = self.apology_pending and poll.is_reopened
        self.apology_pending = False
        since = self.agg.seconds_since_interviewer_ended(self.now)
        allow_bare = since is not None and since <= BARE_REPEAT_WINDOW_S
        snap = self.ctrl.snapshot()
        cls = classify_turn(poll.merged_text)
        print(f"  Merged (t={self.now:.2f}s): {poll.merged_text}")
        dec = self.ctrl.on_answer(
            poll.merged_text,
            now=self.now,
            force_answer_closed=poll.thinking_with_content,
            allow_bare_repeat=allow_bare,
        )
        new_key = f"{dec.node_id}:{dec.probes_used}"
        if was_cont:
            dec = self.ctrl.prefix_with_interrupt_apology(dec)
            self.prev_started_at = self.now
        elif dec.kind not in ("repeat", "nudge", "ack_thinking", "apology"):
            if new_key != self.prev_node_key:
                self.rollbacks_on_question = 0
                self.prev_node_key = new_key
            self.prev_snap = snap
            self.prev_merged = poll.merged_text
            self.prev_started_at = self.now
            self.agg.record_clean_decision()

        _print_decision(
            f"turn {self.turn_idx}",
            dec,
            kind_label=kind_label,
            regime=poll.regime,
            stage=poll.patience_stage,
            silence_ms=poll.silence_ms,
            base_ms=self.agg.base_ms,
            rollbacks=self.rollbacks_on_question,
            intent=("repeat_request" if allow_bare and dec.kind == "repeat" else cls.intent),
            flags=dec.flags,
        )
        if dec.kind != "close":
            self.agg.note_interviewer_finished(now=self.now)

    def handle_barge_in(self, after_s: float) -> None:
        self.now += max(0.0, after_s)
        if self._can_rollback() and self.prev_snap is not None:
            self.ctrl.restore(self.prev_snap)
            self.rollbacks_on_question += 1
            new_base = self.agg.record_rollback()
            self.apology_pending = True
            self.agg.reopen(self.prev_merged, now=self.now)
            print(
                f"  [t={self.now:.2f}s barge_in -> ROLLBACK #{self.rollbacks_on_question} "
                f"base_ms={new_base} (within {self.settings.interview_continuation_window_s:.1f}s)]"
            )
        else:
            print(
                f"  [t={self.now:.2f}s barge_in -> NORMAL (no rollback; "
                f"rb={self.rollbacks_on_question}/{self.settings.interview_max_rollbacks_per_question})]"
            )
            self.apology_pending = False
            self.agg.reset()

    def handle_fragment(self, text: str, pause_s: float, *, final: bool) -> None:
        hangover_s = float(self.settings.interview_vad_hangover_ms) / 1000.0
        eos_ts = self.now + hangover_s
        print(f"  You (t_end={self.now:.2f}s, eos={eos_ts:.2f}s): {text}")
        self.now = eos_ts
        self.agg.add_fragment(text, now=self.now, eos_arrival_ts=eos_ts)
        if self.apology_pending and self.agg.is_reopened:
            new_part = self.agg.new_text
            if new_part and count_informative_tokens(new_part) <= APOLOGY_MAX_INFO_WORDS:
                self.agg.schedule_delayed_apology(now=self.now, eos_arrival_ts=eos_ts)
                target = self.now + (5.0 if final else pause_s)
                self.advance_until(target)
                if not final:
                    self.now = max(self.now, target)
                return
        target = self.now + (30.0 if final else pause_s)
        self.advance_until(target)
        if not final:
            self.now = max(self.now, target)


def _run_script(ctrl: InterviewController, settings: Settings, script_path: Path) -> int:
    raw = cast(object, json.loads(script_path.read_text(encoding="utf-8")))
    if not isinstance(raw, list):
        print("error: script JSON must be a list of objects")
        return 1

    runner = _SimRunner(ctrl, settings)
    start_dec = ctrl.on_start(now=runner.now)
    _print_decision("start", start_dec, base_ms=runner.agg.base_ms)
    runner.agg.note_interviewer_finished(now=runner.now)

    for entry in cast(list[object], raw):
        if ctrl.phase == "done":
            break
        if not isinstance(entry, dict):
            continue
        item = cast(dict[str, object], entry)

        if "barge_in_after_s" in item:
            val = item["barge_in_after_s"]
            after_s = float(val) if isinstance(val, (int, float)) else 0.0
            runner.handle_barge_in(after_s)
            if "say" in item:
                say = str(item["say"])
                final = bool(item.get("final", True))
                pause_val = item.get("pause_s", 0.0)
                pause_s = float(pause_val) if isinstance(pause_val, (int, float)) else 0.0
                runner.handle_fragment(say, pause_s, final=final)
            continue

        if "silence_s" in item:
            runner.turn_idx += 1
            val = item["silence_s"]
            silence_s = float(val) if isinstance(val, (int, float)) else 0.0
            print(f"\n  [silence {silence_s:.1f}s]")
            if not runner.agg.is_holding and not runner.agg.is_ladder_active:
                runner.agg.note_interviewer_finished(now=runner.now)
            end_ts = runner.now + silence_s
            runner.advance_until(end_ts)
            runner.now = max(runner.now, end_ts)
            continue

        if "fragments" in item and isinstance(item["fragments"], list):
            runner.turn_idx += 1
            print("")
            frags = cast(list[dict[str, object]], item["fragments"])
            for f_idx, frag in enumerate(frags):
                say = str(frag.get("say", ""))
                pause_val = frag.get("pause_s", 0.0)
                pause_s = float(pause_val) if isinstance(pause_val, (int, float)) else 0.0
                is_last = f_idx + 1 == len(frags)
                hold_open = bool(frag.get("hold_open", False))
                runner.handle_fragment(say, pause_s, final=is_last and not hold_open)
            continue

        runner.turn_idx += 1
        gap_val = item.get("gap_s", 0.0)
        gap_s = float(gap_val) if isinstance(gap_val, (int, float)) else 0.0
        runner.now += max(0.0, gap_s)
        say = str(item.get("say", ""))
        print("")
        runner.handle_fragment(say, 0.0, final=True)

    print(
        f"\nsummary: turns={len(ctrl.turns)} nodes_covered={ctrl.nodes_covered} "
        f"elapsed_s={runner.now:.2f} base_ms={runner.agg.base_ms}"
    )
    return 0


def _run_interactive(ctrl: InterviewController) -> int:
    start_dec = ctrl.on_start()
    _print_decision("start", start_dec)
    idx = 0
    while ctrl.phase != "done":
        try:
            say = input("\nYou> ")
        except EOFError:
            break
        idx += 1
        cls = classify_turn(say)
        dec = ctrl.on_answer(say)
        _print_decision(f"turn {idx}", dec, intent=cls.intent, flags=dec.flags)
    print(f"\nsummary: turns={len(ctrl.turns)} nodes_covered={ctrl.nodes_covered}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Simulate a deterministic interview over a graph.")
    parser.add_argument("--graph", required=True, help="Path to QuestionGraph JSON.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--script", help="Path to JSON script of candidate answers.")
    mode.add_argument("--interactive", action="store_true", help="Read candidate turns from stdin.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    args = parser.parse_args()

    graph, err = load_interview_graph(args.graph)
    if graph is None:
        print(f"error: failed to load graph ({err})")
        return 1

    settings = get_settings()
    ctrl = InterviewController(graph, settings, rng=random.Random(args.seed))
    if args.script:
        return _run_script(ctrl, settings, Path(args.script))
    return _run_interactive(ctrl)


if __name__ == "__main__":
    raise SystemExit(main())
