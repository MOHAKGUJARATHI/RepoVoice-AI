"""Text-only deterministic interview simulator with fake clock and turn-taking."""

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
    Decision,
    InterviewController,
    SilenceStage,
    load_interview_graph,
)
from app.interview.intents import classify_turn  # noqa: E402
from app.interview.turn_taking import TurnAggregator  # noqa: E402

SILENCE_REPEAT_DELAY_S = 12.0
SILENCE_GIVE_UP_DELAY_S = 15.0


def _format_flags(flags: dict[str, bool]) -> str:
    active = [k for k, v in flags.items() if v]
    return ",".join(active) if active else "-"


def _print_decision(
    label: str,
    dec: Decision,
    *,
    completeness: str | None = None,
    hold_ms: float | None = None,
    intent: str | None = None,
    flags: dict[str, bool] | None = None,
) -> None:
    extras: list[str] = []
    if completeness is not None:
        extras.append(f"comp={completeness}")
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


def _drain_turn(
    ctrl: InterviewController,
    agg: TurnAggregator,
    now_box: list[float],
    turn_idx: int,
    step_end_ts: float,
    *,
    last_fragment_label: str,
) -> None:
    _ = last_fragment_label
    while agg.is_holding:
        poll = agg.poll(now=now_box[0])
        if poll.ack_thinking:
            ack = ctrl.ack_thinking(now=now_box[0])
            _print_decision(
                f"turn {turn_idx}:ack",
                ack,
                completeness="thinking",
                hold_ms=poll.held_ms,
                intent="thinking",
            )
        if poll.state == "ready":
            comp_str = poll.completeness.kind if poll.completeness is not None else "-"
            if poll.timed_out_thinking:
                dec = ctrl.on_silence("give_up", now=now_box[0])
                if dec is not None:
                    _print_decision(
                        f"turn {turn_idx}",
                        dec,
                        completeness=comp_str,
                        hold_ms=poll.held_ms,
                        intent=dec.intent,
                        flags=dec.flags,
                    )
            else:
                cls = classify_turn(poll.merged_text)
                print(f"  Merged: {poll.merged_text}")
                dec = ctrl.on_answer(poll.merged_text, now=now_box[0])
                _print_decision(
                    f"turn {turn_idx}",
                    dec,
                    completeness=comp_str,
                    hold_ms=poll.held_ms,
                    intent=cls.intent,
                    flags={
                        "hedged": cls.hedged,
                        "answer_closed": cls.answer_closed,
                        "thin": cls.thin,
                        "technical": cls.technical,
                    },
                )
            break
        if poll.deadline is None or poll.deadline > step_end_ts:
            break
        now_box[0] = poll.deadline


def _run_silence(
    ctrl: InterviewController,
    settings: Settings,
    now_box: list[float],
    silence_s: float,
    turn_idx: int,
) -> None:
    start_ts = now_box[0]
    t_nudge = float(max(0, settings.interview_no_response_s))
    t_repeat = t_nudge + SILENCE_REPEAT_DELAY_S
    t_give_up = t_repeat + SILENCE_GIVE_UP_DELAY_S
    stages: tuple[tuple[float, SilenceStage], ...] = (
        (t_nudge, "nudge"),
        (t_repeat, "repeat"),
        (t_give_up, "give_up"),
    )
    for offset, stage in stages:
        if silence_s >= offset:
            now_box[0] = start_ts + offset
            dec = ctrl.on_silence(stage, now=now_box[0])
            if dec is not None:
                print(f"\n  [silence +{offset:.0f}s -> {stage}]")
                _print_decision(
                    f"turn {turn_idx}:{stage}",
                    dec,
                    intent=dec.intent,
                    flags=dec.flags,
                )
    now_box[0] = max(now_box[0], start_ts + silence_s)


def _run_script(ctrl: InterviewController, settings: Settings, script_path: Path) -> int:
    raw = cast(object, json.loads(script_path.read_text(encoding="utf-8")))
    if not isinstance(raw, list):
        print("error: script JSON must be a list of objects")
        return 1

    now_box = [0.0]
    agg = TurnAggregator(
        settings,
        clock=lambda: now_box[0],
        pending_confirm_end_fn=lambda: ctrl.pending_confirm_end,
    )
    start_dec = ctrl.on_start(now=now_box[0])
    _print_decision("start", start_dec)

    turn_idx = 0
    for entry in cast(list[object], raw):
        if ctrl.phase == "done":
            break
        if not isinstance(entry, dict):
            continue
        item = cast(dict[str, object], entry)

        if "silence_s" in item:
            turn_idx += 1
            silence_val = item["silence_s"]
            silence_s = float(silence_val) if isinstance(silence_val, (int, float)) else 0.0
            _run_silence(ctrl, settings, now_box, silence_s, turn_idx)
            continue

        if "fragments" in item and isinstance(item["fragments"], list):
            turn_idx += 1
            print("")
            frags = cast(list[dict[str, object]], item["fragments"])
            for f_idx, frag in enumerate(frags):
                say = str(frag.get("say", ""))
                pause_val = frag.get("pause_s", 0.0)
                pause_s = float(pause_val) if isinstance(pause_val, (int, float)) else 0.0
                print(f"  You (frag {f_idx + 1}): {say}")
                agg.add_fragment(say, now=now_box[0])
                poll_now = agg.poll(now=now_box[0])
                if poll_now.ack_thinking:
                    ack = ctrl.ack_thinking(now=now_box[0])
                    _print_decision(
                        f"turn {turn_idx}:ack",
                        ack,
                        completeness="thinking",
                        hold_ms=poll_now.held_ms,
                        intent="thinking",
                    )
                if f_idx + 1 < len(frags):
                    target = now_box[0] + pause_s
                    _drain_turn(ctrl, agg, now_box, turn_idx, target, last_fragment_label=say)
                    now_box[0] = max(now_box[0], target)
                else:
                    # Finalize remaining hold after last fragment.
                    _drain_turn(
                        ctrl,
                        agg,
                        now_box,
                        turn_idx,
                        now_box[0] + 60.0,
                        last_fragment_label=say,
                    )
            continue

        # Simple {"say": "...", "gap_s": N}
        turn_idx += 1
        gap_val = item.get("gap_s", 0.0)
        gap_s = float(gap_val) if isinstance(gap_val, (int, float)) else 0.0
        now_box[0] += max(0.0, gap_s)
        say = str(item.get("say", ""))
        print(f"\n  You: {say}")
        agg.add_fragment(say, now=now_box[0])
        _drain_turn(ctrl, agg, now_box, turn_idx, now_box[0] + 60.0, last_fragment_label=say)

    print(
        f"\nsummary: turns={len(ctrl.turns)} nodes_covered={ctrl.nodes_covered} "
        f"elapsed_s={now_box[0]:.1f}"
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
        _print_decision(
            f"turn {idx}",
            dec,
            intent=cls.intent,
            flags={
                "hedged": cls.hedged,
                "answer_closed": cls.answer_closed,
                "thin": cls.thin,
                "technical": cls.technical,
            },
        )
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
