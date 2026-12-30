import random
import re
from pathlib import Path

from app.builder.schemas import QuestionGraph
from app.config import Settings
from app.interview.controller import InterviewController, load_interview_graph
from app.interview.phrases import (
    NEUTRAL_TRANSITION_POOL,
    PRAISE_WORDS,
    PhrasePicker,
    closing,
    greeting,
)

FIXTURE_GRAPH = Path(__file__).parent / "fixtures" / "graph_sample.json"


def _load_sample() -> QuestionGraph:
    graph, err = load_interview_graph(str(FIXTURE_GRAPH))
    assert err is None
    assert graph is not None
    return graph


def _contains_praise(text: str) -> bool:
    words = {w for w in re.split(r"[^a-z]+", text.lower()) if w}
    return bool(words & PRAISE_WORDS)


def test_phrases_no_immediate_repeat_tone_and_greeting() -> None:
    picker = PhrasePicker(rng=random.Random(123))
    for fn in (
        picker.supportive,
        lambda: picker.transition(positive=True),
        lambda: picker.transition(positive=False),
        picker.repeat_prefix,
        picker.skip_ack,
    ):
        prev = fn()
        for _ in range(15):
            cur = fn()
            assert cur != prev
            assert "..." not in cur
            prev = cur

    for line in NEUTRAL_TRANSITION_POOL:
        assert not _contains_praise(line)
    assert greeting("Sample Task API") == (
        "Hi, thanks for joining. Let's start with your Sample Task API."
    )
    assert greeting(None) == "Hi, thanks for joining. Let's get started."
    assert not _contains_praise(closing("Sample Task API"))


def test_controller_strong_answer_positive_tone_and_determinism() -> None:
    g = _load_sample()
    s = Settings(interview_max_minutes=10, interview_max_probes_per_node=3)

    def _run_once() -> list[tuple[str, str | None, str, str]]:
        t = [0.0]
        ctrl = InterviewController(g, s, clock=lambda: t[0], rng=random.Random(7))
        seq: list[tuple[str, str | None, str, str]] = []
        d0 = ctrl.on_start()
        seq.append((d0.kind, d0.probe_type, d0.reason, d0.tone))
        t[0] += 10.0
        d1 = ctrl.on_answer(
            "Requests enter Express routes, middleware verifies JWT tokens, "
            "and we store tasks in MongoDB."
        )
        seq.append((d1.kind, d1.probe_type, d1.reason, d1.tone))
        t[0] += 10.0
        d2 = ctrl.on_answer("We chose MongoDB for flexible task documents early on.")
        seq.append((d2.kind, d2.probe_type, d2.reason, d2.tone))
        return seq

    run_a = _run_once()
    run_b = _run_once()
    assert run_a == run_b
    assert run_a[0] == ("ask_seed", None, "start_seed", "neutral")
    assert run_a[1][0] == "ask_probe"
    assert run_a[1][1] in ("trade_off", "scale", "edge_case")
    assert run_a[1][3] == "positive"
    assert run_a[2][0] == "pivot"
    assert run_a[2][2] == "strong_coverage_pivot"
    assert run_a[2][3] == "positive"


def test_weak_policy_never_escalates_and_two_weak_shorten_next_node() -> None:
    g = _load_sample()
    s = Settings(interview_max_minutes=10, interview_max_probes_per_node=3)
    ctrl = InterviewController(g, s, clock=lambda: 0.0, rng=random.Random(1))
    ctrl.on_start()

    # 1st weak answer -> ONLY clarify (never edge_case/trade_off/scale)
    d1 = ctrl.on_answer("I spent most of the week adjusting button colors and spacing.")
    assert d1.kind == "ask_probe"
    assert d1.probe_type == "clarify"
    assert d1.tone == "neutral"

    # 2nd consecutive weak answer -> neutral pivot (NO praise!), supportive lead, shorten next node
    d2 = ctrl.on_answer("We also updated navbar font sizes and mobile padding.")
    assert d2.kind == "pivot"
    assert d2.node_id == "code-auth-guard"
    assert d2.tone == "neutral"
    assert d2.reason == "weak_pivot"
    assert not _contains_praise(d2.speak_chunks[0])

    # Next node (code-auth-guard) is shortened to max 1 probe because of 2 consecutive weak turns!
    d3 = ctrl.on_answer("We tweaked card shadows on the frontend settings screen.")
    assert d3.kind == "ask_probe"
    assert d3.probe_type == "clarify"
    assert d3.probes_used == 1
    d4 = ctrl.on_answer("We picked a clean palette for the sidebar icons.")
    assert d4.kind == "pivot"
    assert d4.reason == "consecutive_weak_cap"
    assert d4.node_id == "code-rate-limit"
    assert not _contains_praise(d4.speak_chunks[0])


def test_controller_non_answer_neutral_tone_repeat_skip_finish_and_signals_low() -> None:
    g = _load_sample()
    s = Settings(interview_max_minutes=10, interview_max_probes_per_node=3)
    ctrl = InterviewController(g, s, clock=lambda: 0.0, rng=random.Random(2))
    ctrl.on_start()

    # repeat_request consumes NO probe
    rep = ctrl.on_answer("Can you repeat that please?")
    assert rep.kind == "repeat"
    assert rep.probes_used == 0
    assert rep.tone == "neutral"

    # first non_answer -> supportive + clarify
    sup = ctrl.on_answer("I don't know much about that overall flow.")
    assert sup.kind == "support"
    assert sup.probe_type == "clarify"
    assert sup.tone == "neutral"
    assert len(sup.speak_chunks) == 2

    # second non_answer on same node -> neutral pivot with NO praise word
    piv = ctrl.on_answer("I'm still not sure how that works.")
    assert piv.kind == "pivot"
    assert piv.node_id == "code-auth-guard"
    assert piv.tone == "neutral"
    assert not _contains_praise(piv.speak_chunks[0])

    # clarify_request uses unused clarify probe and counts as probe
    cl = ctrl.on_answer("What do you mean by that question?")
    assert cl.kind == "ask_probe"
    assert cl.probe_type == "clarify"
    assert cl.probes_used == 1

    # skip_request -> neutral skip ack + pivot to code-rate-limit (signals_low=True)
    sk = ctrl.on_answer("Let's move on to the next question.")
    assert sk.kind == "skip"
    assert sk.tone == "neutral"
    assert not _contains_praise(sk.speak_chunks[0])
    assert sk.node_id == "code-rate-limit"

    # code-rate-limit has signals_low=True -> max 1 probe, then closes on last node!
    p1 = ctrl.on_answer("It checks saved request count against quota and returns 429 error.")
    assert p1.kind == "ask_probe"
    assert p1.probes_used == 1
    end = ctrl.on_answer("We would move counters into Redis for multi-instance limits.")
    assert end.kind == "close"
    assert end.phase == "done"
    assert "last_node" in end.reason

    # finish_request closes immediately
    ctrl2 = InterviewController(g, s, clock=lambda: 0.0, rng=random.Random(3))
    ctrl2.on_start()
    fin = ctrl2.on_answer("End the interview")
    assert fin.kind == "close"
    assert fin.reason == "user_finish"
    assert fin.tone == "neutral"


def test_controller_time_compression_and_time_up() -> None:
    g = _load_sample()
    s = Settings(interview_max_minutes=10, interview_max_probes_per_node=3)
    now = [0.0]
    ctrl = InterviewController(g, s, clock=lambda: now[0], rng=random.Random(5))
    ctrl.on_start(now=0.0)

    # Jump to 8 min elapsed -> 120s left / 3 remaining nodes = 40s/node (< 90s) -> cap 1 probe!
    now[0] = 480.0
    d1 = ctrl.on_answer("The app handles requests normally and sends responses back.")
    assert d1.kind == "ask_probe"
    assert d1.probes_used == 1
    d2 = ctrl.on_answer("Still unsure about the exact authentication sequence here.")
    assert d2.kind == "pivot"
    assert d2.reason == "time_compressed"
    assert d2.tone == "neutral"

    # Jump past 10 min budget -> closes immediately after current answer!
    now[0] = 605.0
    d3 = ctrl.on_answer("It verifies tokens using an environment secret.")
    assert d3.kind == "close"
    assert d3.reason == "time_up"
    assert d3.tone == "neutral"


def test_load_interview_graph_errors(tmp_path: Path) -> None:
    assert load_interview_graph(None) == (None, None)
    assert load_interview_graph("") == (None, None)
    assert load_interview_graph(str(tmp_path / "missing.json")) == (None, "graph_file_missing")
    bad = tmp_path / "bad.json"
    bad.write_text("{not valid json", encoding="utf-8")
    assert load_interview_graph(str(bad)) == (None, "graph_validation_error")
    empty = tmp_path / "empty.json"
    empty.write_text(
        '{"nodes":[],"order":[],"meta":{"mode":"github","builder_stats":{},"created_at":"t"}}',
        encoding="utf-8",
    )
    assert load_interview_graph(str(empty)) == (None, "graph_empty")
