import random
import re
from pathlib import Path

from app.builder.schemas import QuestionGraph
from app.config import Settings
from app.interview.controller import InterviewController, load_interview_graph
from app.interview.phrases import (
    ACK_THINKING_POOL,
    APOLOGY_POOL,
    CONFIRM_END_POOL,
    GENERIC_FOLLOWUP_POOL,
    INTERRUPT_PREFIX_POOL,
    MOVE_ON_POOL,
    NEUTRAL_TRANSITION_POOL,
    NUDGE2_POOL,
    NUDGE_POOL,
    PRAISE_WORDS,
    SILENCE_REPEAT_PREFIX_POOL,
    WRAP_UP_HINT_POOL,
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
        picker.ack_thinking,
        picker.confirm_end,
        picker.wrap_up_hint,
        picker.generic_followup,
        picker.nudge,
        picker.nudge2,
        picker.move_on,
        picker.apology,
        picker.interrupt_prefix,
        picker.silence_repeat_prefix,
    ):
        prev = fn()
        for _ in range(15):
            cur = fn()
            assert cur != prev
            assert "..." not in cur
            prev = cur

    for pool in (
        NEUTRAL_TRANSITION_POOL,
        ACK_THINKING_POOL,
        CONFIRM_END_POOL,
        WRAP_UP_HINT_POOL,
        GENERIC_FOLLOWUP_POOL,
        NUDGE_POOL,
        NUDGE2_POOL,
        MOVE_ON_POOL,
        APOLOGY_POOL,
        INTERRUPT_PREFIX_POOL,
        SILENCE_REPEAT_PREFIX_POOL,
    ):
        for line in pool:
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

    # 2nd consecutive weak (non-thin) answer -> neutral pivot (NO praise!), shorten next node
    d2 = ctrl.on_answer(
        "We also updated navbar font sizes, mobile padding, header colors, "
        "footer layout, sidebar icons, button shadows, and page margins."
    )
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


def test_confirm_end_flow_yes_no_and_answer_fallthrough() -> None:
    g = _load_sample()
    s = Settings(interview_max_minutes=10, interview_max_probes_per_node=3)
    ctrl = InterviewController(g, s, clock=lambda: 0.0, rng=random.Random(3))
    ctrl.on_start()

    c1 = ctrl.on_answer("End the interview")
    assert c1.kind == "confirm_end"
    assert c1.tone == "neutral"
    assert ctrl.pending_confirm_end is True

    # Declining repeats current question
    decl = ctrl.on_answer("no, continue")
    assert decl.kind == "repeat"
    assert decl.reason == "confirm_end_declined"
    assert ctrl.pending_confirm_end is False

    # Answering normally after confirm_end falls through as an answer
    ctrl.on_answer("stop the interview")
    ans = ctrl.on_answer(
        "Requests enter Express routes, verify JWT tokens, and store tasks in MongoDB."
    )
    assert ans.kind == "ask_probe"
    assert ans.tone == "positive"

    # Confirming closes cleanly
    c2 = ctrl.on_answer("end the interview")
    assert c2.kind == "confirm_end"
    fin = ctrl.on_answer("yes end it")
    assert fin.kind == "close"
    assert fin.reason == "user_finish_confirmed"
    assert fin.tone == "neutral"


def test_dont_know_ladder_and_wrap_up_hint_once() -> None:
    g = _load_sample()
    s = Settings(interview_max_minutes=10, interview_max_probes_per_node=3)
    ctrl = InterviewController(g, s, clock=lambda: 0.0, rng=random.Random(2))
    ctrl.on_start()

    # 1st dont_know on node -> supportive + clarify
    sup = ctrl.on_answer("I don't know.")
    assert sup.kind == "support"
    assert sup.probe_type == "clarify"
    assert sup.tone == "neutral"
    assert len(sup.speak_chunks) == 2

    # 2nd dont_know on node -> neutral pivot (2 consecutive -> next node shortened)
    piv = ctrl.on_answer("not aware")
    assert piv.kind == "pivot"
    assert piv.reason == "dont_know_pivot"
    assert piv.node_id == "code-auth-guard"
    assert piv.tone == "neutral"
    assert not _contains_praise(piv.speak_chunks[0])

    # 3rd consecutive dont_know on node 2 -> supportive + clarify
    d3 = ctrl.on_answer("no clue")
    assert d3.kind == "support"

    # 4th consecutive dont_know -> wrap_up_hint REPLACES transition phrase (no stacking)
    d4 = ctrl.on_answer("my teammate did that")
    assert d4.kind == "pivot"
    assert d4.caption_chunks[0] in WRAP_UP_HINT_POOL
    assert len(d4.caption_chunks) == 2
    for trans in NEUTRAL_TRANSITION_POOL:
        assert trans not in d4.caption_chunks[0]
    assert d4.answered_cov == 0.0
    assert d4.answered_hits == 0
    assert d4.answered_total == 3
    assert d4.node_id == "code-rate-limit"


def test_thin_answer_generic_followup_and_hedged_and_answer_closed() -> None:
    g = _load_sample()
    s = Settings(interview_max_minutes=10, interview_max_probes_per_node=3)

    # Overview has 1 clarify probe; 1st thin weak answer uses it, 2nd triggers generic_followup
    ctrl = InterviewController(g, s, clock=lambda: 0.0, rng=random.Random(4))
    ctrl.on_start()
    d1 = ctrl.on_answer("authcontroller.js handles the logic")
    assert d1.kind == "ask_probe"
    assert d1.probe_type == "clarify"
    d2 = ctrl.on_answer("router.js calls handler")
    assert d2.kind == "generic_followup"
    assert d2.reason == "thin_generic_followup"
    assert d2.tone == "neutral"
    assert d2.caption_chunks[0] in GENERIC_FOLLOWUP_POOL

    # Hedged weak answer -> supportive + clarify
    ctrl_h = InterviewController(g, s, clock=lambda: 0.0, rng=random.Random(4))
    ctrl_h.on_start()
    dh = ctrl_h.on_answer("I think maybe it does something on the frontend settings page.")
    assert dh.kind == "support"
    assert dh.reason == "hedged_weak_clarify"

    # answer_closed with strong coverage -> positive pivot, NO deepening probe
    ctrl_c = InterviewController(g, s, clock=lambda: 0.0, rng=random.Random(4))
    ctrl_c.on_start()
    dc = ctrl_c.on_answer(
        "Requests enter Express routes, verify JWT tokens, and save tasks in MongoDB. I am done."
    )
    assert dc.kind == "pivot"
    assert dc.reason == "answer_closed_pivot"
    assert dc.tone == "positive"
    assert dc.answered_cov == 1.0
    assert dc.answered_hits == 3
    assert dc.answered_total == 3
    assert dc.coverage == 0.0

    # answer_closed with weak coverage -> at most unused clarify
    ctrl_cw = InterviewController(g, s, clock=lambda: 0.0, rng=random.Random(4))
    ctrl_cw.on_start()
    dcw = ctrl_cw.on_answer("I adjusted navbar spacing. I am done.")
    assert dcw.kind == "ask_probe"
    assert dcw.reason == "answer_closed_clarify"
    assert dcw.tone == "neutral"


def test_on_silence_stages_once_per_question() -> None:
    g = _load_sample()
    s = Settings(interview_max_minutes=10, interview_max_probes_per_node=3)
    ctrl = InterviewController(g, s, clock=lambda: 0.0, rng=random.Random(6))
    ctrl.on_start()

    nudge = ctrl.on_silence("nudge", now=12.0)
    assert nudge is not None and nudge.kind == "nudge" and nudge.tone == "neutral"
    assert nudge.caption_chunks[0] in NUDGE_POOL
    assert ctrl.on_silence("nudge", now=13.0) is None

    rep = ctrl.on_silence("repeat", now=24.0)
    assert rep is not None and rep.kind == "repeat" and rep.reason == "silence_repeat"
    assert rep.caption_chunks[0] in SILENCE_REPEAT_PREFIX_POOL
    assert ctrl.on_silence("repeat", now=25.0) is None

    give = ctrl.on_silence("give_up", now=39.0)
    assert give is not None and give.kind == "support" and give.reason == "silence_give_up_support"
    # New question resets silence stages so nudge can fire again
    nudge2 = ctrl.on_silence("nudge", now=51.0)
    assert nudge2 is not None and nudge2.kind == "nudge"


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


def test_snapshot_restore_preserves_phrase_picker_and_rolls_back_turn() -> None:
    g = _load_sample()
    s = Settings(interview_max_minutes=10, interview_max_probes_per_node=3)
    ctrl = InterviewController(g, s, clock=lambda: 0.0, rng=random.Random(11))
    ctrl.on_start(now=0.0)

    ap1 = ctrl.apology_decision(now=1.0).caption_chunks[0]
    snap = ctrl.snapshot()
    d1 = ctrl.on_answer(
        "Requests enter Express routes, verify JWT tokens, and save tasks in MongoDB.",
        now=5.0,
    )
    assert d1.probes_used == 1
    assert len(ctrl.turns) == 1

    # Roll back: turns, probes, and coverage revert; PhrasePicker does NOT revert.
    ctrl.restore(snap)
    assert len(ctrl.turns) == 0
    assert ctrl.peek_coverage("") == 0.0
    ap2 = ctrl.apology_decision(now=6.0).caption_chunks[0]
    assert ap2 != ap1

    # Patience move_on with 8+ informative tokens treats as answer_closed answer.
    mo = ctrl.on_patience_event(
        "move_on",
        "Express routes handle requests, auth middleware verifies JWT tokens, "
        "and tasks persist inside MongoDB.",
        now=20.0,
    )
    assert mo is not None
    assert mo.kind == "pivot"
    assert mo.answered_cov == 1.0
    assert mo.caption_chunks[0] in MOVE_ON_POOL


def test_stalled_pivot_after_two_consecutive_substantive_no_new_hit() -> None:
    g = _load_sample()
    s = Settings(interview_max_minutes=10, interview_max_probes_per_node=3)
    ctrl = InterviewController(g, s, clock=lambda: 0.0, rng=random.Random(3))
    ctrl.on_start(now=0.0)

    stall_1 = (
        "The dashboard uses clean cards with responsive spacing, pleasant typography, "
        "clear headings, dark borders, and readable colors across every screen."
    )
    stall_2 = (
        "We arranged components inside tidy folders, picked consistent icons, "
        "aligned buttons properly, added subtle shadows, and kept the palette minimal."
    )
    d1 = ctrl.on_answer(stall_1, now=5.0)
    assert d1.kind == "ask_probe"
    assert d1.reason == "weak_clarify"

    d2 = ctrl.on_answer(stall_2, now=10.0)
    assert d2.kind == "pivot"
    assert d2.reason == "stalled_pivot"
    assert d2.tone == "neutral"


def test_stalled_pivot_skips_when_previous_hedged_or_dont_know() -> None:
    g = _load_sample()
    s = Settings(interview_max_minutes=10, interview_max_probes_per_node=3)

    # Hedged first answer must NOT arm stalled_pivot on the next answer.
    ctrl_h = InterviewController(g, s, clock=lambda: 0.0, rng=random.Random(3))
    ctrl_h.on_start(now=0.0)
    hedged = (
        "I think maybe the screen displays friendly labels with neat alignment, "
        "balanced margins, subtle hover accents, and comfortable padding."
    )
    unhedged = (
        "The interface shows crisp icons alongside tidy spacing, structured columns, "
        "clear contrast, smooth transitions, and compact cards."
    )
    d1 = ctrl_h.on_answer(hedged, now=5.0)
    assert d1.reason == "hedged_weak_clarify"
    d2 = ctrl_h.on_answer(unhedged, now=10.0)
    assert d2.reason != "stalled_pivot"

    # dont_know first answer must NOT arm stalled_pivot on the next answer.
    ctrl_dk = InterviewController(g, s, clock=lambda: 0.0, rng=random.Random(3))
    ctrl_dk.on_start(now=0.0)
    dk1 = ctrl_dk.on_answer("I don't know", now=5.0)
    assert dk1.reason == "dont_know_support"
    dk2 = ctrl_dk.on_answer(unhedged, now=10.0)
    assert dk2.reason != "stalled_pivot"


def test_stalled_pivot_after_partial_hit_then_two_flat_answers() -> None:
    g = _load_sample()
    # Mirror live node 6: 5 signals so hitting 3/5 stays partial (0.6) across 3 distinct probes.
    node = g.nodes[0].model_copy(
        update={
            "expected_signals": [
                "express routes handle requests",
                "auth middleware verifies jwt",
                "mongodb stores user tasks",
                "error handler returns json",
                "rate limiter blocks bursts",
            ],
            "probes": g.nodes[0].probes.model_copy(
                update={
                    "clarify": ["Can you clarify the error path?"],
                    "edge_case": ["What happens on an invalid payload?"],
                    "trade_off": ["What trade-off did you accept here?"],
                }
            ),
        }
    )
    g5 = g.model_copy(update={"nodes": [node, *g.nodes[1:]]})
    s = Settings(interview_max_minutes=10, interview_max_probes_per_node=3)
    ctrl = InterviewController(g5, s, clock=lambda: 0.0, rng=random.Random(3))
    ctrl.on_start(now=0.0)

    # First answer hits 3/5 signals (0.6, partial) -> edge_case probe, stall counter = 0.
    p1 = ctrl.on_answer(
        "Express routes handle requests, auth middleware verifies jwt, "
        "and mongodb stores user tasks.",
        now=5.0,
    )
    assert p1.kind == "ask_probe"
    assert p1.probe_type == "edge_case"
    assert p1.signals_hit == 3

    # Two consecutive substantive (8+ info tokens) answers with 0 new hits -> stalled_pivot.
    flat_1 = (
        "The dashboard uses clean cards with responsive spacing, pleasant typography, "
        "clear headings, dark borders, and readable colors across every screen."
    )
    flat_2 = (
        "We arranged components inside tidy folders, picked consistent icons, "
        "aligned buttons properly, added subtle shadows, and kept the palette minimal."
    )
    p2 = ctrl.on_answer(flat_1, now=10.0)
    assert p2.kind == "ask_probe"
    assert p2.reason == "partial_probe"
    assert p2.signals_hit == 3

    p3 = ctrl.on_answer(flat_2, now=15.0)
    assert p3.kind == "pivot"
    assert p3.reason == "stalled_pivot"
    assert p3.tone == "neutral"


def test_soft_finish_and_attention_check() -> None:
    from app.interview.phrases import ATTENTION_ACK_POOL

    g = _load_sample()
    s = Settings(interview_max_minutes=10, interview_max_probes_per_node=3)
    ctrl = InterviewController(g, s, clock=lambda: 0.0, rng=random.Random(7))
    start = ctrl.on_start(now=0.0)
    seed_q = start.caption_chunks[-1]

    # "Hello. I'm done here." -> confirm_end (NOT weak_clarify).
    cf = ctrl.on_answer("Hello. I'm done here.", now=2.0)
    assert cf.kind == "confirm_end"
    assert cf.reason == "confirm_end"
    assert cf.intent == "finish_request"
    assert ctrl.pending_confirm_end is True

    # Decline ending -> resumes the same question.
    dec = ctrl.on_answer("No, continue.", now=4.0)
    assert dec.reason == "confirm_end_declined"

    # attention_check -> pool ack (no immediate repeat) + repeat last question, 0 probes used.
    ac1 = ctrl.on_answer("Hello?", now=6.0)
    assert ac1.kind == "repeat"
    assert ac1.reason == "attention_check"
    assert ac1.probes_used == 0
    assert ac1.caption_chunks[0] in ATTENTION_ACK_POOL
    assert ac1.caption_chunks[1] == seed_q

    ac2 = ctrl.on_answer("Can you hear me?", now=8.0)
    assert ac2.kind == "repeat"
    assert ac2.reason == "attention_check"
    assert ac2.probes_used == 0
    assert ac2.caption_chunks[0] in ATTENTION_ACK_POOL
    assert ac2.caption_chunks[0] != ac1.caption_chunks[0]
    assert ac2.caption_chunks[1] == seed_q
