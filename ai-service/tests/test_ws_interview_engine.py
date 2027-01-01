import asyncio
import json
import logging
import threading
from collections.abc import AsyncIterator
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, Protocol, Self, cast

from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
from pydantic import SecretStr
from pytest import LogCaptureFixture
from starlette.testclient import WebSocketTestSession

from app.config import Settings
from app.voice.stt_stream import SttEvent, UtteranceComplete
from app.voice.tts_stream import FlushBudget
from app.voice.ws_auth import mint_ws_token
from app.voice.ws_handler import SessionRegistry, handle_interview_ws

TEST_SECRET = "ws-engine-secret"
VALID_ORIGIN = "http://localhost:5173"
FIXTURE_GRAPH = Path(__file__).parent / "fixtures" / "graph_sample.json"


class _WsTestClient(Protocol):
    def websocket_connect(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
    ) -> AbstractContextManager[WebSocketTestSession]: ...


class _FakeClockScheduler:
    """Thread-safe deterministic clock + asyncio delay scheduler for TestClient WS tests."""

    def __init__(self, start: float = 0.0) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._now = start
        self._waiters: list[tuple[float, asyncio.AbstractEventLoop, asyncio.Event]] = []

    def now(self) -> float:
        with self._lock:
            return self._now

    async def sleep(self, delay: float) -> None:
        if delay <= 0:
            await asyncio.sleep(0)
            return
        loop = asyncio.get_running_loop()
        ev = asyncio.Event()
        with self._cond:
            target = self._now + delay
            entry = (target, loop, ev)
            self._waiters.append(entry)
            self._cond.notify_all()
        try:
            await ev.wait()
        finally:
            with self._cond:
                if entry in self._waiters:
                    self._waiters.remove(entry)
                self._cond.notify_all()

    def wait_for_pending(self, expected_delay: float, timeout: float = 2.0) -> None:
        with self._cond:
            ok = self._cond.wait_for(
                lambda: any(abs((w[0] - self._now) - expected_delay) < 1e-6 for w in self._waiters),
                timeout=timeout,
            )
            assert ok, (
                f"Timed out waiting for timer delay={expected_delay}s; "
                f"pending={[round(w[0] - self._now, 3) for w in self._waiters]}"
            )

    def advance(self, delta_s: float) -> None:
        with self._cond:
            self._now += delta_s
            due = [w for w in self._waiters if w[0] <= self._now + 1e-9]
            for entry in due:
                self._waiters.remove(entry)
            for _target, loop, ev in due:
                if not loop.is_closed():
                    loop.call_soon_threadsafe(ev.set)
            self._cond.notify_all()


class _FakeStt:
    def __init__(self) -> None:
        self._q: asyncio.Queue[SttEvent | None] = asyncio.Queue()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        self._q.put_nowait(None)

    async def send_audio(self, pcm: bytes) -> None:
        _ = pcm

    async def finalize(self) -> None:
        pass

    def emit(self, event: SttEvent) -> None:
        self._q.put_nowait(event)

    async def events(self) -> AsyncIterator[SttEvent]:
        while True:
            item = await self._q.get()
            if item is None:
                return
            yield item


class _FakeTts:
    def __init__(self, *, hold_event: asyncio.Event | None = None) -> None:
        self.spoken: list[str] = []
        self.cleared = 0
        self.connect_ms = 5.0
        self.sample_rate = 16000
        self.reconnect_count = 0
        self.flush_budget = FlushBudget()
        self._q: asyncio.Queue[str | None] = asyncio.Queue()
        self._hold_event = hold_event

    async def connect(self) -> None:
        return None

    async def send_speak(self, text: str) -> None:
        self.spoken.append(text)
        self.flush_budget.record_flush()
        self._q.put_nowait(text)

    async def recv_chunk(self) -> AsyncIterator[bytes]:
        item = await self._q.get()
        if item is None:
            return
        if self._hold_event is not None:
            await self._hold_event.wait()
        yield b"\x01\x00" * 160

    def speak(self, text: str) -> AsyncIterator[bytes]:
        async def _gen() -> AsyncIterator[bytes]:
            await self.send_speak(text)
            async for frame in self.recv_chunk():
                yield frame

        return _gen()

    async def clear(self) -> None:
        self.cleared += 1

    async def close(self) -> None:
        self._q.put_nowait(None)


def _collect_until(
    ws: WebSocketTestSession,
    stop_type: str,
    *,
    stop_state: str | None = None,
    stop_reason: str | None = None,
    max_events: int = 50,
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for _ in range(max_events):
        msg = cast(dict[str, Any], ws.receive())
        if msg.get("type") == "websocket.send":
            if "text" in msg and isinstance(msg["text"], str):
                parsed = cast(dict[str, Any], json.loads(msg["text"]))
                events.append(parsed)
                if (
                    parsed.get("type") == stop_type
                    and (stop_state is None or parsed.get("state") == stop_state)
                    and (stop_reason is None or parsed.get("reason") == stop_reason)
                ):
                    return events
            continue
    return events


def _default_settings(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "service_token": SecretStr(TEST_SECRET),
        "client_origin": VALID_ORIGIN,
        "interview_graph_path": str(FIXTURE_GRAPH),
        "interview_grace_complete_ms": 700,
        "interview_grace_medium_ms": 1500,
        "interview_grace_incomplete_ms": 3000,
        "interview_grace_command_ms": 800,
        "interview_grace_thinking_ms": 20000,
        "interview_no_response_s": 12,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _make_app(
    settings: Settings,
    stt: _FakeStt,
    tts: _FakeTts,
    sched: _FakeClockScheduler,
) -> FastAPI:
    app = FastAPI()
    registry = SessionRegistry()

    @app.websocket("/ws/interview/{session_id}")
    async def _ws(websocket: WebSocket, session_id: str) -> None:
        await handle_interview_ws(
            websocket=websocket,
            session_id=session_id,
            settings=settings,
            registry=registry,
            stt_factory=lambda: stt,
            llm_chain=None,
            tts_factory=lambda: tts,
            clock=sched.now,
            scheduler=sched,
        )

    return app


def test_ws_engine_greeting_probes_state_end_and_clean_logs(
    caplog: LogCaptureFixture,
) -> None:
    """Engine speaks greeting+seed, emits state/grace_ms/turn_gap_ms, logs no text."""
    settings = _default_settings()
    sched = _FakeClockScheduler()
    stt = _FakeStt()
    tts = _FakeTts()
    client = cast(_WsTestClient, cast(object, TestClient(_make_app(settings, stt, tts, sched))))
    token = mint_ws_token("eng-1", TEST_SECRET, ttl_seconds=60)
    secret_answer = (
        "Requests enter express routes, middleware verifies JWT, and we store in MongoDB."
    )

    caplog.set_level(logging.INFO)
    with client.websocket_connect(
        f"/ws/interview/eng-1?token={token}",
        headers={"Origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        start_events = _collect_until(ws, "status", stop_state="listening")
        assert any(e.get("type") == "interview_state" for e in start_events)
        assert any(
            e.get("type") == "reply_chunk" and e.get("kind") == "opener"
            for e in start_events
        )
        lat_start = next(e for e in start_events if e.get("type") == "latency")
        assert lat_start["decision_ms"] is not None
        assert len(tts.spoken) == 2

        stt.emit(UtteranceComplete(text=secret_answer, source="finalize"))
        hold_ev = _collect_until(ws, "interview_state")
        st_hold = next(e for e in hold_ev if e.get("type") == "interview_state")
        assert st_hold["waiting_for"] == "continuation"
        assert st_hold["completeness"] == "complete"

        sched.wait_for_pending(0.7)
        sched.advance(0.7)
        t1_events = _collect_until(ws, "status", stop_state="listening")
        st1 = next(e for e in t1_events if e.get("type") == "interview_state")
        assert st1["node_id"] == "overview"
        assert st1["coverage"] == 1.0
        assert st1["waiting_for"] == "answer"
        assert st1["probe_state"] in ("trade_off", "scale", "edge_case")
        lat1 = next(e for e in t1_events if e.get("type") == "latency")
        assert lat1["decision_ms"] is not None
        assert lat1["grace_ms"] == 700.0
        assert lat1["turn_gap_ms"] == 700.0

        ws.send_json({"type": "end"})
        end_events = _collect_until(ws, "interview_end")
        end_msg = next(e for e in end_events if e.get("type") == "interview_end")
        assert end_msg["turns"] == 1
        assert end_msg["nodes_covered"] == 1

    assert secret_answer not in caplog.text
    assert "Sample Task API" not in caplog.text


def test_ws_engine_pause_merges_two_fragments_into_one_answer() -> None:
    """Two fragments separated by 1.8 s pause merge into ONE answer via fake clock."""
    settings = _default_settings()
    sched = _FakeClockScheduler()
    stt = _FakeStt()
    tts = _FakeTts()
    client = cast(_WsTestClient, cast(object, TestClient(_make_app(settings, stt, tts, sched))))
    token = mint_ws_token("eng-merge", TEST_SECRET, ttl_seconds=60)

    with client.websocket_connect(
        f"/ws/interview/eng-merge?token={token}",
        headers={"Origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        _collect_until(ws, "status", stop_state="listening")

        # Fragment 1 (incomplete -> 3.0 s grace)
        stt.emit(UtteranceComplete(text="Requests enter Express routes and", source="finalize"))
        ev1 = _collect_until(ws, "interview_state")
        st1 = next(e for e in ev1 if e.get("type") == "interview_state")
        assert st1["waiting_for"] == "continuation"
        assert st1["completeness"] == "incomplete"

        # Wait 1.8 s (still well inside 3.0 s incomplete grace), then resume
        sched.wait_for_pending(3.0)
        sched.advance(1.8)
        ws.send_json({"type": "speech_start"})
        _collect_until(ws, "interview_state")

        # Fragment 2 completes the sentence (-> 0.7 s complete grace)
        stt.emit(
            UtteranceComplete(
                text="middleware verifies JWT before saving tasks in MongoDB.",
                source="finalize",
            )
        )
        ev2 = _collect_until(ws, "interview_state")
        st2 = next(e for e in ev2 if e.get("type") == "interview_state")
        assert st2["waiting_for"] == "continuation"
        assert st2["completeness"] == "complete"

        sched.wait_for_pending(0.7)
        sched.advance(0.7)
        t_events = _collect_until(ws, "status", stop_state="listening")
        states = [e for e in t_events if e.get("type") == "interview_state"]
        answer_states = [s for s in states if s.get("waiting_for") == "answer"]
        assert len(answer_states) == 1
        assert answer_states[0]["coverage"] == 1.0
        assert answer_states[0]["probe_state"] in ("trade_off", "scale", "edge_case")

        ws.send_json({"type": "end"})
        end_events = _collect_until(ws, "interview_end")
        end_msg = next(e for e in end_events if e.get("type") == "interview_end")
        assert end_msg["turns"] == 1


def test_ws_engine_thinking_ack_once_and_confirm_end_flow() -> None:
    """Thinking emits ack_thinking once and keeps holding; finish_request confirms."""
    settings = _default_settings()
    sched = _FakeClockScheduler()
    stt = _FakeStt()
    tts = _FakeTts()
    client = cast(_WsTestClient, cast(object, TestClient(_make_app(settings, stt, tts, sched))))
    token = mint_ws_token("eng-think", TEST_SECRET, ttl_seconds=60)

    with client.websocket_connect(
        f"/ws/interview/eng-think?token={token}",
        headers={"Origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        _collect_until(ws, "status", stop_state="listening")

        # Thinking cue -> one ack_thinking, keeps holding (20 s grace)
        stt.emit(UtteranceComplete(text="let me think", source="finalize"))
        ack_events = _collect_until(ws, "interview_state", stop_reason="ack_thinking")
        ack_st = next(e for e in ack_events if e.get("reason") == "ack_thinking")
        assert ack_st["waiting_for"] == "continuation"
        assert ack_st["completeness"] == "thinking"

        # Second thinking cue does NOT emit a second ack_thinking
        stt.emit(UtteranceComplete(text="one second", source="finalize"))
        st2_events = _collect_until(ws, "interview_state")
        assert not any(e.get("reason") == "ack_thinking" for e in st2_events)

        # Resume with explicit finish_request -> 800 ms command grace -> confirm_end
        stt.emit(UtteranceComplete(text="end the interview", source="finalize"))
        _collect_until(ws, "interview_state")
        sched.wait_for_pending(0.8)
        sched.advance(0.8)
        ce_events = _collect_until(ws, "interview_state", stop_reason="confirm_end")
        assert any(e.get("reason") == "confirm_end" for e in ce_events)

        # Confirm with yes -> 800 ms command grace -> interview_end
        stt.emit(UtteranceComplete(text="yes end it", source="finalize"))
        _collect_until(ws, "interview_state")
        sched.wait_for_pending(0.8)
        sched.advance(0.8)
        end_events = _collect_until(ws, "interview_end")
        assert any(e.get("type") == "interview_end" for e in end_events)


def test_ws_engine_silence_escalation_stages() -> None:
    """Silence escalation fires nudge (+12s) -> repeat (+12s) -> give_up (+15s)."""
    settings = _default_settings(interview_no_response_s=12)
    sched = _FakeClockScheduler()
    stt = _FakeStt()
    tts = _FakeTts()
    client = cast(_WsTestClient, cast(object, TestClient(_make_app(settings, stt, tts, sched))))
    token = mint_ws_token("eng-sil", TEST_SECRET, ttl_seconds=60)

    with client.websocket_connect(
        f"/ws/interview/eng-sil?token={token}",
        headers={"Origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        _collect_until(ws, "status", stop_state="listening")

        ws.send_json({"type": "playback_ended"})
        sched.wait_for_pending(12.0)
        sched.advance(12.0)
        nudge_ev = _collect_until(ws, "interview_state", stop_reason="silence_nudge")
        assert any(e.get("reason") == "silence_nudge" for e in nudge_ev)

        sched.wait_for_pending(12.0)
        sched.advance(12.0)
        rep_ev = _collect_until(ws, "interview_state", stop_reason="silence_repeat")
        assert any(e.get("reason") == "silence_repeat" for e in rep_ev)

        sched.wait_for_pending(15.0)
        sched.advance(15.0)
        give_ev = _collect_until(ws, "interview_state", stop_reason="silence_give_up_support")
        assert any(e.get("reason") == "silence_give_up_support" for e in give_ev)


def test_ws_engine_invalid_graph_falls_back_to_legacy(caplog: LogCaptureFixture) -> None:
    """Invalid INTERVIEW_GRAPH_PATH logs reason code only and falls back to legacy mode."""
    settings = Settings(
        service_token=SecretStr(TEST_SECRET),
        client_origin=VALID_ORIGIN,
        interview_graph_path="/nonexistent/graph.json",
    )
    sched = _FakeClockScheduler()
    stt = _FakeStt()
    tts = _FakeTts()
    client = cast(_WsTestClient, cast(object, TestClient(_make_app(settings, stt, tts, sched))))
    token = mint_ws_token("eng-fb", TEST_SECRET, ttl_seconds=60)

    caplog.set_level(logging.WARNING)
    with client.websocket_connect(
        f"/ws/interview/eng-fb?token={token}",
        headers={"Origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        events = _collect_until(ws, "status")
        assert not any(e.get("type") == "interview_state" for e in events)
        assert events[-1] == {"type": "status", "state": "listening"}

    assert "graph_file_missing" in caplog.text


def test_ws_engine_barge_in_cancels_timers_and_keeps_question_asked() -> None:
    """Barge-in clears TTS, cancels pending timers, and keeps the interrupted probe counted."""
    settings = _default_settings()
    sched = _FakeClockScheduler()
    stt = _FakeStt()
    hold = asyncio.Event()
    tts = _FakeTts(hold_event=hold)
    client = cast(_WsTestClient, cast(object, TestClient(_make_app(settings, stt, tts, sched))))
    token = mint_ws_token("eng-bi", TEST_SECRET, ttl_seconds=60)

    with client.websocket_connect(
        f"/ws/interview/eng-bi?token={token}",
        headers={"Origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        _collect_until(ws, "interview_state")
        ws.send_json({"type": "barge_in"})
        hold.set()
        _collect_until(ws, "status")
        assert tts.cleared >= 1

        stt.emit(
            UtteranceComplete(
                text=(
                    "Requests enter Express routes, verify JWT tokens, "
                    "and store tasks in MongoDB."
                ),
                source="finalize",
            )
        )
        _collect_until(ws, "interview_state")
        sched.wait_for_pending(0.7)
        sched.advance(0.7)
        t1_events = _collect_until(ws, "interview_state", stop_reason="strong_deepen")
        st1 = next(e for e in t1_events if e.get("reason") == "strong_deepen")
        assert st1["probes_used"] == 1
        assert st1["tone"] == "positive"


def test_ws_engine_turn_log_off_vs_on(
    tmp_path: Path,
    monkeypatch: Any,
    caplog: LogCaptureFixture,
) -> None:
    """Dev turn log writes enriched JSONL only when INTERVIEW_TURN_LOG=true."""
    monkeypatch.chdir(tmp_path)
    secret_ans = "Unique canary answer about Express routes verifying JWT and MongoDB tasks."

    sched_off = _FakeClockScheduler()
    s_off = _default_settings(interview_turn_log=False)
    stt_off = _FakeStt()
    tts_off = _FakeTts()
    c_off = cast(
        _WsTestClient,
        cast(object, TestClient(_make_app(s_off, stt_off, tts_off, sched_off))),
    )
    with c_off.websocket_connect(
        f"/ws/interview/log-off?token={mint_ws_token('log-off', TEST_SECRET, 60)}",
        headers={"Origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        _collect_until(ws, "status", stop_state="listening")
        stt_off.emit(UtteranceComplete(text=secret_ans, source="finalize"))
        _collect_until(ws, "interview_state")
        sched_off.wait_for_pending(0.7)
        sched_off.advance(0.7)
        _collect_until(ws, "status", stop_state="listening")
    assert not (tmp_path / "probe_results").exists()

    caplog.clear()
    caplog.set_level(logging.INFO)
    sched_on = _FakeClockScheduler()
    s_on = _default_settings(interview_turn_log=True)
    stt_on = _FakeStt()
    tts_on = _FakeTts()
    c_on = cast(
        _WsTestClient,
        cast(object, TestClient(_make_app(s_on, stt_on, tts_on, sched_on))),
    )
    with c_on.websocket_connect(
        f"/ws/interview/log-on?token={mint_ws_token('log-on', TEST_SECRET, 60)}",
        headers={"Origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        _collect_until(ws, "status", stop_state="listening")
        stt_on.emit(UtteranceComplete(text=secret_ans, source="finalize"))
        _collect_until(ws, "interview_state")
        sched_on.wait_for_pending(0.7)
        sched_on.advance(0.7)
        _collect_until(ws, "status", stop_state="listening")

    logs = list((tmp_path / "probe_results").glob("interview_log_*.jsonl"))
    assert len(logs) == 1
    lines = logs[0].read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    rec = cast(dict[str, Any], json.loads(lines[0]))
    assert rec["turn"] == 1
    assert rec["node_id"] == "overview"
    assert rec["answer_text"] == secret_ans
    assert rec["tone"] == "positive"
    assert rec["completeness"] == "complete"
    assert rec["grace_ms"] == 700.0
    assert rec["fragments_count"] == 1
    assert rec["turn_gap_ms"] == 700.0
    assert rec["answered_cov"] == 1.0
    assert isinstance(rec["flags"], dict)
    assert len(rec["expected_signals"]) == 3
    assert secret_ans not in caplog.text
