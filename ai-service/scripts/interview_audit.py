"""Offline calibration auditor and dev JSONL turn-log viewer (no network, no LLM)."""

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
from app.interview.controller import InterviewController, load_interview_graph  # noqa: E402
from app.interview.intents import classify_turn  # noqa: E402
from app.interview.signal_match import match_signals  # noqa: E402


def _band_for_coverage(coverage: float, strong_t: float, weak_t: float) -> str:
    if coverage >= strong_t:
        return "strong"
    if coverage < weak_t:
        return "weak"
    return "partial"


def _audit_fixture(fixture_path: Path) -> int:
    raw = cast(dict[str, object], json.loads(fixture_path.read_text(encoding="utf-8")))
    graph_rel = str(raw.get("graph_path", "tests/fixtures/graph_sample.json"))
    graph_path = Path(graph_rel)
    if not graph_path.is_file():
        graph_path = _AI_SERVICE_ROOT / graph_rel
    graph, err = load_interview_graph(str(graph_path))
    if graph is None:
        print(f"error: failed to load graph ({err})")
        return 1

    settings = get_settings()
    strong_t = settings.interview_strong_coverage
    weak_t = settings.interview_weak_coverage
    nodes_by_id = {n.node_id: n for n in graph.nodes}
    samples = cast(list[dict[str, object]], raw.get("samples", []))

    tune_total = tune_ok = hold_total = hold_ok = 0
    mismatches: list[str] = []

    print(
        f"audit: fixture={fixture_path} strong>={strong_t:.2f} weak<{weak_t:.2f} "
        f"samples={len(samples)}"
    )
    print(
        f"{'id':<14} {'split':<7} {'node':<16} {'cov':>5} {'hits':<10} "
        f"{'got':<8} {'exp':<8} {'ok':<3} {'decision':<22} {'tone':<8}"
    )
    print("-" * 112)

    for item in samples:
        sid = str(item.get("id", ""))
        split = str(item.get("split", "tune"))
        node_id = str(item.get("node_id", ""))
        expected = str(item.get("expected_band", ""))
        answer = str(item.get("answer", ""))
        node = nodes_by_id.get(node_id)
        if node is None:
            print(f"warning: unknown node_id={node_id}")
            continue

        sm = match_signals(answer, node.expected_signals)
        got = _band_for_coverage(sm.coverage, strong_t, weak_t)
        ok = got == expected

        single_graph = graph.model_copy(update={"nodes": [node], "order": [node.node_id]})
        ctrl = InterviewController(single_graph, settings, rng=random.Random(42))
        ctrl.on_start(now=0.0)
        dec = ctrl.on_answer(answer, now=10.0)
        dec_label = f"{dec.kind}:{dec.probe_type or '-'}"

        if split == "holdout":
            hold_total += 1
            if ok:
                hold_ok += 1
        else:
            tune_total += 1
            if ok:
                tune_ok += 1

        if not ok:
            mismatches.append(f"{sid} ({split}): got={got} exp={expected} cov={sm.coverage:.2f}")

        print(
            f"{sid:<14} {split:<7} {node_id:<16} {sm.coverage:>5.2f} {sm.hit_indexes!s:<10} "
            f"{got:<8} {expected:<8} {'Y' if ok else 'N':<3} {dec_label:<22} {dec.tone:<8}"
        )

    tune_pct = (tune_ok / tune_total * 100.0) if tune_total else 0.0
    hold_pct = (hold_ok / hold_total * 100.0) if hold_total else 0.0
    all_total = tune_total + hold_total
    all_ok = tune_ok + hold_ok
    all_pct = (all_ok / all_total * 100.0) if all_total else 0.0

    print("\nsummary:")
    print(f"  tune_agreement:    {tune_ok}/{tune_total} ({tune_pct:.1f}%)")
    print(f"  holdout_agreement: {hold_ok}/{hold_total} ({hold_pct:.1f}%)")
    print(f"  overall_agreement: {all_ok}/{all_total} ({all_pct:.1f}%)")
    if mismatches:
        print("mismatches:")
        for mm in mismatches:
            print(f"  - {mm}")
    else:
        print("mismatches: none")
    return 0


def _print_log(log_path: Path) -> int:
    if not log_path.is_file():
        print("error: log file not found")
        return 1
    print(
        f"{'turn':>4} {'node':<18} {'intent':<14} {'cov':>5} {'hits':<10} "
        f"{'decision':<18} {'tone':<8} answer"
    )
    print("-" * 112)
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = cast(dict[str, object], json.loads(line))
        turn = str(rec.get("turn", ""))
        node_id = str(rec.get("node_id", "-"))
        intent = str(rec.get("intent", ""))
        cov_val = rec.get("coverage", 0.0)
        cov = float(cov_val) if isinstance(cov_val, (int, float)) else 0.0
        hits = str(rec.get("hit_indexes", []))
        dec = f"{rec.get('decision_kind', '')}:{rec.get('probe_type') or '-'}"
        tone = str(rec.get("tone", "-"))
        ans = str(rec.get("answer_text", ""))[:100].replace("\n", " ")
        print(
            f"{turn:>4} {node_id:<18} {intent:<14} {cov:>5.2f} {hits:<10} "
            f"{dec:<18} {tone:<8} {ans}"
        )
    return 0


def _audit_intents(fixture_path: Path) -> int:
    raw = cast(dict[str, object], json.loads(fixture_path.read_text(encoding="utf-8")))
    samples = cast(list[dict[str, object]], raw.get("samples", []))
    per_intent_total: dict[str, int] = {}
    per_intent_ok: dict[str, int] = {}
    tune_total = tune_ok = hold_total = hold_ok = 0
    flag_total = flag_ok = 0
    false_finish = 0
    false_dk_on_tech = 0
    confusions: list[str] = []

    for item in samples:
        sid = str(item.get("id", ""))
        split = str(item.get("split", "tune"))
        text = str(item.get("text", ""))
        exp_intent = str(item.get("intent", ""))
        exp_flags = cast(dict[str, object], item.get("flags", {}))

        cls = classify_turn(text)
        got_intent = cls.intent
        ok = got_intent == exp_intent

        per_intent_total[exp_intent] = per_intent_total.get(exp_intent, 0) + 1
        if ok:
            per_intent_ok[exp_intent] = per_intent_ok.get(exp_intent, 0) + 1

        if split == "holdout":
            hold_total += 1
            if ok:
                hold_ok += 1
        else:
            tune_total += 1
            if ok:
                tune_ok += 1

        if not ok:
            confusions.append(f"{sid} ({split}): exp={exp_intent} got={got_intent} text={text!r}")
        if got_intent == "finish_request" and exp_intent != "finish_request":
            false_finish += 1
        if (
            got_intent == "dont_know"
            and exp_intent == "answer"
            and bool(exp_flags.get("technical"))
        ):
            false_dk_on_tech += 1

        for fk in ("hedged", "answer_closed", "thin", "technical"):
            if fk in exp_flags:
                flag_total += 1
                got_v = bool(getattr(cls, fk))
                exp_v = bool(exp_flags[fk])
                if got_v == exp_v:
                    flag_ok += 1
                else:
                    confusions.append(
                        f"{sid} ({split}) flag {fk}: exp={exp_v} got={got_v} text={text!r}"
                    )

    print(f"intent audit: fixture={fixture_path} samples={len(samples)}")
    print(f"{'intent':<18} {'ok':>4} {'total':>6} {'acc':>7}")
    print("-" * 40)
    for intent_name in sorted(per_intent_total):
        tot = per_intent_total[intent_name]
        ok_n = per_intent_ok.get(intent_name, 0)
        pct = (ok_n / tot * 100.0) if tot else 0.0
        print(f"{intent_name:<18} {ok_n:>4} {tot:>6} {pct:>6.1f}%")

    tune_pct = (tune_ok / tune_total * 100.0) if tune_total else 0.0
    hold_pct = (hold_ok / hold_total * 100.0) if hold_total else 0.0
    all_total = tune_total + hold_total
    all_ok = tune_ok + hold_ok
    all_pct = (all_ok / all_total * 100.0) if all_total else 0.0
    flag_pct = (flag_ok / flag_total * 100.0) if flag_total else 0.0

    print("\nsummary:")
    print(f"  tune_accuracy:             {tune_ok}/{tune_total} ({tune_pct:.1f}%)")
    print(f"  holdout_accuracy:          {hold_ok}/{hold_total} ({hold_pct:.1f}%)")
    print(f"  overall_accuracy:          {all_ok}/{all_total} ({all_pct:.1f}%)")
    print(f"  flag_accuracy:             {flag_ok}/{flag_total} ({flag_pct:.1f}%)")
    print(f"  false_finish_request:      {false_finish}")
    print(f"  false_dont_know_technical: {false_dk_on_tech}")
    if confusions:
        print("confusions:")
        for c in confusions:
            print(f"  - {c}")
    else:
        print("confusions: none")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit signal matching or print dev turn logs.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fixture", help="Path to calibration_answers.json fixture.")
    mode.add_argument("--intents", help="Path to intents.json calibration fixture.")
    mode.add_argument("--log", help="Path to JSONL interview dev turn log.")
    args = parser.parse_args()

    if args.fixture:
        return _audit_fixture(Path(args.fixture))
    if args.intents:
        return _audit_intents(Path(args.intents))
    return _print_log(Path(args.log))


if __name__ == "__main__":
    raise SystemExit(main())
