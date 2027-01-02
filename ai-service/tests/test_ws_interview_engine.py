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
                lambda: any(
                    abs((w[0] - self._now) - expected_delay) < 1e-4 for w in self._waiters
                ),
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
    max_events: int = 80,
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


def test_ws_answer_then_2s_and_clean_logs(caplog: LogCaptureFixture) -> None:
    """Substantive answer uses answer regime with adaptive silence & hangover math."""
    settings = _default_settings()
    sched = _FakeClockScheduler(start=1.0)
    stt = _FakeStt()
    tts = _FakeTts()
    client = cast(_WsTestClient, cast(object, TestClient(_make_app(settings, stt, tts, sched))))
    token = mint_ws_token("eng-1", TEST_SECRET, ttl_seconds=60)
    secret_answer = (
        "Requests enter express routes, auth middleware verifies the JWT token, "
        "and tasks are stored inside MongoDB database."
    )

    caplog.set_level(logging.INFO)
    with client.websocket_connect(
        f"/ws/interview/eng-1?token={token}",
        headers={"Origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        start_events = _collect_until(ws, "status", stop_state="listening")
        lat_start = next(e for e in start_events if e.get("type") == "latency")
        assert lat_start["decision_ms"] is not None
        assert lat_start["processing_ms"] is not None
        assert lat_start["base_ms"] == 2000

        # Strong coverage (1.0) -> 2000 - 500 = 1500 ms; minus 350 ms hangover -> 1.15 s from eos
        stt.emit(UtteranceComplete(text=secret_answer, source="finalize"))
        hold = _collect_until(ws, "interview_state")
        st_hold = next(e for e in hold if e.get("type") == "interview_state")
        assert st_hold["waiting_for"] == "continuation"
        assert st_hold["regime"] == "answer"
        assert st_hold["silence_ms"] == 1500
        assert st_hold["base_ms"] == 2000
        assert st_hold["next_action_in_ms"] == 1150

        sched.wait_for_pending(1.15)
        sched.advance(1.15)
        t1_events = _collect_until(ws, "status", stop_state="listening")
        st1 = next(e for e in t1_events if e.get("type") == "interview_state")
        assert st1["coverage"] == 1.0
        assert st1["waiting_for"] == "answer"
        lat1 = next(e for e in t1_events if e.get("type") == "latency")
        assert lat1["processing_ms"] == 0.0
        assert lat1["grace_ms"] == 1500.0
        assert lat1["turn_gap_ms"] == 1500.0

    assert secret_answer not in caplog.text
    assert "Sample Task API" not in caplog.text


def test_ws_asr_period_and_trailing_and_merge() -> None:
    """Fragment with ASR period (1.5s pause) merges cleanly with zero mid-pause decision."""
    settings = _default_settings()
    sched = _FakeClockScheduler(start=1.0)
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

        # Fragment 1: 9 info tokens (>=8 -> base 2000 ms); 1.65 s left after 350 ms hangover
        stt.emit(
            UtteranceComplete(
                text="Requests enter express routes and hit auth middleware layer first.",
                source="finalize",
            )
        )
        _collect_until(ws, "interview_state")
        sched.wait_for_pending(1.65)
        sched.advance(1.5)
        ws.send_json({"type": "speech_start"})
        _collect_until(ws, "interview_state")

        # Fragment 2 arrives immediately at t=2.5 -> t_end_est clamped to speech_start (2.5),
        # strong coverage -> 1500 ms -> pending delay 1.5 s
        stt.emit(
            UtteranceComplete(
                text="Then it verifies the JWT token and saves tasks in MongoDB.",
                source="finalize",
            )
        )
        _collect_until(ws, "interview_state")
        sched.wait_for_pending(1.5)
        sched.advance(1.5)
        t_ev = _collect_until(ws, "status", stop_state="listening")
        answers = [
            e
            for e in t_ev
            if e.get("type") == "interview_state" and e.get("waiting_for") == "answer"
        ]
        assert len(answers) == 1
        assert answers[0]["coverage"] == 1.0


def test_ws_no_answer_ladder_8_14_20() -> None:
    """No-answer regime fires nudge1 at 8 s, nudge2 at 14 s, move_on at 20 s."""
    settings = _default_settings()
    sched = _FakeClockScheduler(start=1.0)
    stt = _FakeStt()
    tts = _FakeTts()
    client = cast(_WsTestClient, cast(object, TestClient(_make_app(settings, stt, tts, sched))))
    token = mint_ws_token("eng-ladder", TEST_SECRET, ttl_seconds=60)

    with client.websocket_connect(
        f"/ws/interview/eng-ladder?token={token}",
        headers={"Origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        _collect_until(ws, "status", stop_state="listening")

        ws.send_json({"type": "playback_ended"})
        sched.wait_for_pending(8.0)
        sched.advance(8.0)
        n1 = _collect_until(ws, "interview_state", stop_reason="patience_nudge1")
        assert any(
            e.get("regime") == "no_answer" and e.get("patience_stage") == "nudge1"
            for e in n1
        )

        sched.wait_for_pending(6.0)
        sched.advance(6.0)
        n2 = _collect_until(ws, "interview_state", stop_reason="patience_nudge2")
        assert any(e.get("patience_stage") == "nudge2" for e in n2)

        sched.wait_for_pending(6.0)
        sched.advance(6.0)
        mo = _collect_until(ws, "interview_state", stop_reason="patience_move_on_support")
        assert any(e.get("patience_stage") == "move_on" for e in mo)


def test_ws_thinking_with_content_ack_then_20s_deadline() -> None:
    """Thinking with prior substantive content acks immediately and waits 20 s."""
    settings = _default_settings()
    sched = _FakeClockScheduler(start=1.0)
    stt = _FakeStt()
    tts = _FakeTts()
    client = cast(_WsTestClient, cast(object, TestClient(_make_app(settings, stt, tts, sched))))
    token = mint_ws_token("eng-thk", TEST_SECRET, ttl_seconds=60)

    with client.websocket_connect(
        f"/ws/interview/eng-thk?token={token}",
        headers={"Origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        _collect_until(ws, "status", stop_state="listening")

        stt.emit(
            UtteranceComplete(
                text="Requests enter express routes and middleware verifies JWT, let me think",
                source="finalize",
            )
        )
        ack_ev = _collect_until(ws, "interview_state", stop_reason="ack_thinking")
        assert any(e.get("regime") == "answer" for e in ack_ev)

        sched.wait_for_pending(19.65)
        sched.advance(19.65)
        t_ev = _collect_until(ws, "interview_state", stop_reason="answer_closed_pivot")
        assert any(e.get("reason") == "answer_closed_pivot" for e in t_ev)


def test_ws_rollback_delayed_apology_max_rollbacks_and_window() -> None:
    """Rollback raises base_ms, delays apology 1.2 s, respects max rollbacks and 3.5 s window."""
    settings = _default_settings(interview_max_rollbacks_per_question=2)
    sched = _FakeClockScheduler(start=1.0)
    stt = _FakeStt()
    tts = _FakeTts()
    client = cast(_WsTestClient, cast(object, TestClient(_make_app(settings, stt, tts, sched))))
    token = mint_ws_token("eng-rb", TEST_SECRET, ttl_seconds=60)

    with client.websocket_connect(
        f"/ws/interview/eng-rb?token={token}",
        headers={"Origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        _collect_until(ws, "status", stop_state="listening")

        stt.emit(
            UtteranceComplete(
                text=(
                    "Requests enter express routes, auth middleware verifies the JWT token, "
                    "and tasks are stored inside MongoDB database."
                ),
                source="finalize",
            )
        )
        _collect_until(ws, "interview_state")
        sched.wait_for_pending(1.15)
        sched.advance(1.15)
        _collect_until(ws, "status", stop_state="listening")

        # 1st rollback at +1.5 s -> base_ms 2000 -> 2600
        sched.advance(1.5)
        ws.send_json({"type": "barge_in"})
        rb1 = _collect_until(ws, "interview_state", stop_reason="rollback_continuation")
        st_rb1 = next(e for e in rb1 if e.get("reason") == "rollback_continuation")
        assert st_rb1["rollbacks"] == 1
        assert st_rb1["base_ms"] == 2600
        _collect_until(ws, "status", stop_state="listening")

        # Short interruption -> waits APOLOGY_AFTER_MS (1.2 s - 0.35 s hangover = 0.85 s)
        stt.emit(UtteranceComplete(text="sorry wait I wasn't done", source="finalize"))
        _collect_until(ws, "interview_state")
        sched.wait_for_pending(0.85)
        sched.advance(0.85)
        ap_ev = _collect_until(ws, "interview_state", stop_reason="interrupt_apology")
        assert any(e.get("reason") == "interrupt_apology" for e in ap_ev)
        _collect_until(ws, "status", stop_state="listening")

        # Beyond window (> 3.5 s) -> no rollback!
        sched.advance(5.0)
        ws.send_json({"type": "barge_in"})
        ev = _collect_until(ws, "status", stop_state="listening")
        assert not any(e.get("reason") == "rollback_continuation" for e in ev)


def test_ws_engine_bare_repeat_command_grace_800ms() -> None:
    """Bare 'sorry' within 6 s triggers repeat with 800 ms command grace (0.45 s after eos)."""
    settings = _default_settings()
    sched = _FakeClockScheduler(start=1.0)
    stt = _FakeStt()
    tts = _FakeTts()
    client = cast(_WsTestClient, cast(object, TestClient(_make_app(settings, stt, tts, sched))))
    token = mint_ws_token("eng-rep", TEST_SECRET, ttl_seconds=60)

    with client.websocket_connect(
        f"/ws/interview/eng-rep?token={token}",
        headers={"Origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        _collect_until(ws, "status", stop_state="listening")
        ws.send_json({"type": "playback_ended"})

        sched.advance(2.0)
        stt.emit(UtteranceComplete(text="sorry", source="finalize"))
        hold = _collect_until(ws, "interview_state")
        st_hold = next(e for e in hold if e.get("type") == "interview_state")
        assert st_hold["completeness"] == "closed"
        assert st_hold["silence_ms"] == 800

        sched.wait_for_pending(0.45)
        sched.advance(0.45)
        rep = _collect_until(ws, "interview_state", stop_reason="repeat_request")
        st_rep = next(e for e in rep if e.get("reason") == "repeat_request")
        assert st_rep["probes_used"] == 0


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


def test_ws_engine_turn_log_includes_base_ms(
    tmp_path: Path,
    monkeypatch: Any,
    caplog: LogCaptureFixture,
) -> None:
    """Dev turn log writes base_ms and enriched metrics only when INTERVIEW_TURN_LOG=true."""
    monkeypatch.chdir(tmp_path)
    secret_ans = (
        "Requests enter express routes, auth middleware verifies the JWT token, "
        "and tasks are stored inside MongoDB database."
    )
    sched = _FakeClockScheduler(start=1.0)
    settings = _default_settings(interview_turn_log=True)
    stt = _FakeStt()
    tts = _FakeTts()
    client = cast(_WsTestClient, cast(object, TestClient(_make_app(settings, stt, tts, sched))))

    caplog.set_level(logging.INFO)
    with client.websocket_connect(
        f"/ws/interview/log-on?token={mint_ws_token('log-on', TEST_SECRET, 60)}",
        headers={"Origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        _collect_until(ws, "status", stop_state="listening")
        stt.emit(UtteranceComplete(text=secret_ans, source="finalize"))
        _collect_until(ws, "interview_state")
        sched.wait_for_pending(1.15)
        sched.advance(1.15)
        _collect_until(ws, "status", stop_state="listening")

    logs = list((tmp_path / "probe_results").glob("interview_log_*.jsonl"))
    assert len(logs) == 1
    rec = cast(dict[str, Any], json.loads(logs[0].read_text(encoding="utf-8").strip()))
    assert rec["base_ms"] == 2000
    assert rec["grace_ms"] == 1500.0
    assert rec["hold_ms"] == 1500.0
    assert rec["total_turn_ms"] == 1150.0
    assert rec["fragments_count"] == 1
    assert rec["completeness"] == "answer"
    assert rec["answered_cov"] == 1.0
    assert secret_ans not in caplog.text


def test_ws_merged_fragments_six_second_gap_reports_last_fragment_hold(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """2-fragment merge with a 6 s gap reports hold_ms from fragment 2, total_turn_ms > 6000."""
    monkeypatch.chdir(tmp_path)
    settings = _default_settings(interview_turn_log=True)
    stt = _FakeStt()
    tts = _FakeTts()
    sched = _FakeClockScheduler(start=10.0)
    client = cast(_WsTestClient, cast(object, TestClient(_make_app(settings, stt, tts, sched))))
    with client.websocket_connect(
        f"/ws/interview/merge-gap?token={mint_ws_token('merge-gap', TEST_SECRET, 60)}",
        headers={"Origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        _collect_until(ws, "status", stop_state="listening")

        # Fragment 1 at t=10.0 (empty/no_answer).
        stt.emit(UtteranceComplete(text="um", source="finalize"))
        _collect_until(ws, "interview_state")

        # 6 s gap before fragment 2 at t=16.0 (t_end_est = 15.65; short -> 3000 ms).
        sched.advance(6.0)
        stt.emit(UtteranceComplete(text="It checks the cookie first.", source="finalize"))
        hold_ev = _collect_until(ws, "interview_state")
        st_hold = next(e for e in hold_ev if e.get("type") == "interview_state")
        assert st_hold["fragments_count"] == 2
        assert st_hold["next_action_in_ms"] == 2650

        sched.wait_for_pending(2.65)
        sched.advance(2.65)
        done_ev = _collect_until(ws, "status", stop_state="listening")
        lat = next(e for e in done_ev if e.get("type") == "latency")
        st_done = next(e for e in done_ev if e.get("type") == "interview_state")

        assert lat["hold_ms"] == 3000.0
        assert lat["grace_ms"] == 3000.0
        assert lat["total_turn_ms"] == 8650.0
        assert lat["fragments_count"] == 2
        assert st_done["hold_ms"] == 3000.0
        assert st_done["total_turn_ms"] == 8650.0
        assert st_done["fragments_count"] == 2

    logs = list((tmp_path / "probe_results").glob("interview_log_*.jsonl"))
    assert len(logs) == 1
    rec = cast(dict[str, Any], json.loads(logs[0].read_text(encoding="utf-8").strip()))
    assert rec["hold_ms"] == 3000.0
    assert rec["grace_ms"] == 3000.0
    assert rec["total_turn_ms"] == 8650.0
    assert rec["fragments_count"] == 2
