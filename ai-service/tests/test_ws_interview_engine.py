import asyncio
import json
import logging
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
    max_events: int = 40,
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for _ in range(max_events):
        msg = cast(dict[str, Any], ws.receive())
        if msg.get("type") == "websocket.send":
            if "text" in msg and isinstance(msg["text"], str):
                parsed = cast(dict[str, Any], json.loads(msg["text"]))
                events.append(parsed)
                if parsed.get("type") == stop_type and (
                    stop_state is None or parsed.get("state") == stop_state
                ):
                    return events
            continue
    return events


def _make_app(
    settings: Settings,
    stt: _FakeStt,
    tts: _FakeTts,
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
        )

    return app


def test_ws_engine_greeting_probes_state_end_and_clean_logs(
    caplog: LogCaptureFixture,
) -> None:
    """Engine speaks greeting+seed, emits state/decision_ms, ends cleanly, logs no text."""
    settings = Settings(
        service_token=SecretStr(TEST_SECRET),
        client_origin=VALID_ORIGIN,
        interview_graph_path=str(FIXTURE_GRAPH),
    )
    stt = _FakeStt()
    tts = _FakeTts()
    client = cast(_WsTestClient, cast(object, TestClient(_make_app(settings, stt, tts))))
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
        t1_events = _collect_until(ws, "status", stop_state="listening")
        st1 = next(e for e in t1_events if e.get("type") == "interview_state")
        assert st1["node_id"] == "overview"
        assert st1["coverage"] == 1.0
        assert st1["probe_state"] in ("trade_off", "scale", "edge_case")
        lat1 = next(e for e in t1_events if e.get("type") == "latency")
        assert lat1["decision_ms"] is not None

        # Client sends early "end" -> closing line + interview_end
        ws.send_json({"type": "end"})
        end_events = _collect_until(ws, "interview_end")
        end_msg = next(e for e in end_events if e.get("type") == "interview_end")
        assert end_msg["turns"] == 1
        assert end_msg["nodes_covered"] == 1

    # Logs must NEVER contain answer text or question text!
    assert secret_answer not in caplog.text
    assert "Sample Task API" not in caplog.text


def test_ws_engine_invalid_graph_falls_back_to_legacy(caplog: LogCaptureFixture) -> None:
    """Invalid INTERVIEW_GRAPH_PATH logs reason code only and falls back to legacy mode."""
    settings = Settings(
        service_token=SecretStr(TEST_SECRET),
        client_origin=VALID_ORIGIN,
        interview_graph_path="/nonexistent/graph.json",
    )
    stt = _FakeStt()
    tts = _FakeTts()
    client = cast(_WsTestClient, cast(object, TestClient(_make_app(settings, stt, tts))))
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


def test_ws_engine_barge_in_counts_question_as_asked() -> None:
    """Barge-in clears TTS while keeping the interrupted probe counted as asked."""
    settings = Settings(
        service_token=SecretStr(TEST_SECRET),
        client_origin=VALID_ORIGIN,
        interview_graph_path=str(FIXTURE_GRAPH),
    )
    stt = _FakeStt()
    hold = asyncio.Event()
    tts = _FakeTts(hold_event=hold)
    client = cast(_WsTestClient, cast(object, TestClient(_make_app(settings, stt, tts))))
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
        t1_events = _collect_until(ws, "interview_state")
        st1 = next(e for e in t1_events if e.get("type") == "interview_state")
        assert st1["probes_used"] == 1
        assert st1["tone"] in ("positive", "neutral")


def test_ws_engine_turn_log_off_vs_on(
    tmp_path: Path,
    monkeypatch: Any,
    caplog: LogCaptureFixture,
) -> None:
    """Dev turn log writes JSONL only when INTERVIEW_TURN_LOG=true and never logs answer text."""
    monkeypatch.chdir(tmp_path)
    secret_ans = "Unique canary answer about Express routes verifying JWT and MongoDB tasks."

    # Flag OFF -> no probe_results log created
    s_off = Settings(
        service_token=SecretStr(TEST_SECRET),
        client_origin=VALID_ORIGIN,
        interview_graph_path=str(FIXTURE_GRAPH),
        interview_turn_log=False,
    )
    stt_off = _FakeStt()
    tts_off = _FakeTts()
    c_off = cast(_WsTestClient, cast(object, TestClient(_make_app(s_off, stt_off, tts_off))))
    with c_off.websocket_connect(
        f"/ws/interview/log-off?token={mint_ws_token('log-off', TEST_SECRET, 60)}",
        headers={"Origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        _collect_until(ws, "status", stop_state="listening")
        stt_off.emit(UtteranceComplete(text=secret_ans, source="finalize"))
        _collect_until(ws, "status", stop_state="listening")
    assert not (tmp_path / "probe_results").exists()

    # Flag ON -> writes 1 JSONL line to probe_results/interview_log_*.jsonl, NOT normal logs
    caplog.clear()
    caplog.set_level(logging.INFO)
    s_on = Settings(
        service_token=SecretStr(TEST_SECRET),
        client_origin=VALID_ORIGIN,
        interview_graph_path=str(FIXTURE_GRAPH),
        interview_turn_log=True,
    )
    stt_on = _FakeStt()
    tts_on = _FakeTts()
    c_on = cast(_WsTestClient, cast(object, TestClient(_make_app(s_on, stt_on, tts_on))))
    with c_on.websocket_connect(
        f"/ws/interview/log-on?token={mint_ws_token('log-on', TEST_SECRET, 60)}",
        headers={"Origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        _collect_until(ws, "status", stop_state="listening")
        stt_on.emit(UtteranceComplete(text=secret_ans, source="finalize"))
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
    assert len(rec["expected_signals"]) == 3
    assert secret_ans not in caplog.text
