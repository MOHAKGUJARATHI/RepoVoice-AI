"""Text-only deterministic interview simulator with patience ladder and interruption recovery."""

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
from app.interview.turn_taking import BARE_REPEAT_WINDOW_S, TurnAggregator  # noqa: E402


def _format_flags(flags: dict[str, bool]) -> str:
    active = [k for k, v in flags.items() if v]
    return ",".join(active) if active else "-"


def _print_decision(
    label: str,
    dec: Decision,
    *,
    kind_label: str | None = None,
    stage: str | None = None,
    hold_ms: float | None = None,
    intent: str | None = None,
    flags: dict[str, bool] | None = None,
) -> None:
    extras: list[str] = []
    if kind_label is not None:
        extras.append(f"assess={kind_label}")
    if stage is not None:
        extras.append(f"stage={stage}")
    if hold_ms is not None:
        extras.append(f"hold={hold_ms:.0f}ms")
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
        self.prev_interrupted_once = False
        self.apology_pending = False
        self.turn_idx = 0

    def advance_until(self, limit_ts: float) -> None:
        while self.ctrl.phase != "done":
            poll = self.agg.poll(now=self.now)
            if poll.state == "idle":
                break
            if poll.ack_thinking:
                ack = self.ctrl.ack_thinking(now=self.now)
                _print_decision(
                    f"turn {self.turn_idx}:ack",
                    ack,
                    kind_label="thinking",
                    stage=poll.patience_stage,
                    hold_ms=poll.held_ms,
                    intent="thinking",
                )
            if poll.next_event in ("nudge1", "nudge2") and poll.state == "holding":
                ev = poll.next_event
                dec = self.ctrl.on_patience_event(ev, poll.merged_text, now=self.now)
                if dec is not None:
                    print(f"  [t={self.now:.1f}s ladder -> {ev}]")
                    _print_decision(
                        f"turn {self.turn_idx}:{ev}",
                        dec,
                        kind_label=(poll.assessment.kind if poll.assessment else "open"),
                        stage=ev,
                        hold_ms=poll.held_ms,
                    )
            elif poll.state == "ready":
                self._dispatch(poll)
                break
            if poll.deadline is None or poll.deadline > limit_ts + 1e-9:
                break
            self.now = poll.deadline

    def _dispatch(self, poll_obj: object) -> None:
        from app.interview.turn_taking import TurnPoll

        poll = cast(TurnPoll, poll_obj)
        kind_label = poll.assessment.kind if poll.assessment else "-"
        if poll.next_event == "move_on":
            self.apology_pending = False
            dec = self.ctrl.on_patience_event("move_on", poll.merged_text, now=self.now)
            if dec is not None:
                print(f"  [t={self.now:.1f}s ladder -> move_on]")
                if poll.merged_text:
                    print(f"  Merged: {poll.merged_text}")
                _print_decision(
                    f"turn {self.turn_idx}:move_on",
                    dec,
                    kind_label=kind_label,
                    stage="move_on",
                    hold_ms=poll.held_ms,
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
        print(f"  Merged: {poll.merged_text}")
        dec = self.ctrl.on_answer(
            poll.merged_text,
            now=self.now,
            allow_bare_repeat=allow_bare,
        )
        if was_cont:
            dec = self.ctrl.prefix_with_interrupt_apology(dec)
        elif dec.kind not in ("repeat", "nudge", "ack_thinking", "apology"):
            self.prev_snap = snap
            self.prev_merged = poll.merged_text
            self.prev_started_at = self.now
            self.prev_interrupted_once = False
        _print_decision(
            f"turn {self.turn_idx}",
            dec,
            kind_label=kind_label,
            stage=poll.patience_stage,
            hold_ms=poll.held_ms,
            intent=("repeat_request" if allow_bare and dec.kind == "repeat" else cls.intent),
            flags=dec.flags,
        )
        if dec.kind != "close":
            self.agg.note_interviewer_finished(now=self.now)

    def handle_barge_in(self, after_s: float) -> None:
        self.now += max(0.0, after_s)
        patience = self.settings.resolve_patience()
        can_rb = (
            self.prev_snap is not None
            and not self.prev_interrupted_once
            and self.prev_started_at is not None
            and (self.now - self.prev_started_at) <= patience.continuation_window_s + 1e-9
        )
        if can_rb and self.prev_snap is not None:
            print(
                f"  [t={self.now:.1f}s barge_in -> ROLLBACK continuation "
                f"(within {patience.continuation_window_s:.1f}s)]"
            )
            self.ctrl.restore(self.prev_snap)
            self.prev_interrupted_once = True
            self.apology_pending = True
            self.agg.reopen(self.prev_merged, now=self.now)
        else:
            print(f"  [t={self.now:.1f}s barge_in -> NORMAL (no rollback)]")
            self.apology_pending = False
            self.agg.reset()

    def handle_fragment(self, text: str, pause_s: float, *, final: bool) -> None:
        print(f"  You: {text}")
        self.agg.add_fragment(text, now=self.now)
        if self.apology_pending and self.agg.is_reopened:
            new_part = self.agg.new_text
            if new_part and count_informative_tokens(new_part) <= 4:
                self.apology_pending = False
                ap = self.ctrl.apology_decision(now=self.now)
                self.agg.keep_open_after_apology(now=self.now)
                _print_decision(
                    f"turn {self.turn_idx}:apology",
                    ap,
                    kind_label="open",
                    stage="none",
                )
                target = self.now + (30.0 if final else pause_s)
                self.advance_until(target)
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
    _print_decision("start", start_dec)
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
        print(f"\n  You (t={runner.now:.1f}s): {say}")
        runner.agg.add_fragment(say, now=runner.now)
        runner.advance_until(runner.now + 30.0)

    print(
        f"\nsummary: turns={len(ctrl.turns)} nodes_covered={ctrl.nodes_covered} "
        f"elapsed_s={runner.now:.1f} patience={settings.resolve_patience().name}"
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
