"""Text-only deterministic interview simulator (no network, no audio, no LLM)."""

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

from app.config import get_settings  # noqa: E402
from app.interview.controller import Decision, InterviewController, load_interview_graph  # noqa: E402
from app.interview.intents import classify_turn  # noqa: E402


def _print_decision(label: str, dec: Decision, *, intent: str | None = None) -> None:
    intent_str = f" intent={intent}" if intent is not None else ""
    print(
        f"[{label}] kind={dec.kind} phase={dec.phase} node={dec.node_index}/{dec.node_total} "
        f"({dec.node_id or '-'}) probe={dec.probe_type or '-'} tone={dec.tone} "
        f"cov={dec.coverage:.2f} signals={dec.signals_hit}/{dec.signals_total} "
        f"time_left={dec.time_left_s:.1f}s reason={dec.reason}{intent_str}"
    )
    print(f"  AI: {' '.join(dec.caption_chunks)}")


def _run_script(ctrl: InterviewController, script_path: Path) -> int:
    raw = cast(object, json.loads(script_path.read_text(encoding="utf-8")))
    if not isinstance(raw, list):
        print("error: script JSON must be a list of {\"say\": \"...\"} objects")
        return 1

    start_dec = ctrl.on_start()
    _print_decision("start", start_dec)

    for idx, entry in enumerate(cast(list[object], raw), start=1):
        if ctrl.phase == "done":
            break
        if not isinstance(entry, dict):
            continue
        say = str(cast(dict[str, object], entry).get("say", ""))
        intent = classify_turn(say)
        print(f"\n  You: {say}")
        dec = ctrl.on_answer(say)
        _print_decision(f"turn {idx}", dec, intent=intent)

    print(f"\nsummary: turns={len(ctrl.turns)} nodes_covered={ctrl.nodes_covered}")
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
        intent = classify_turn(say)
        dec = ctrl.on_answer(say)
        _print_decision(f"turn {idx}", dec, intent=intent)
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

    ctrl = InterviewController(graph, get_settings(), rng=random.Random(args.seed))
    if args.script:
        return _run_script(ctrl, Path(args.script))
    return _run_interactive(ctrl)


if __name__ == "__main__":
    raise SystemExit(main())
