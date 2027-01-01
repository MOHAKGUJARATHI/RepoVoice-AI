import asyncio
import json
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, Protocol, Self, cast

from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
from pydantic import SecretStr
from pytest import LogCaptureFixture
from starlette.testclient import WebSocketTestSession

from app.config import Settings
from app.voice import ws_handler as ws_handler_mod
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


def _fast_settings(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "service_token": SecretStr(TEST_SECRET),
        "client_origin": VALID_ORIGIN,
        "interview_graph_path": str(FIXTURE_GRAPH),
        "interview_grace_complete_ms": 20,
        "interview_grace_medium_ms": 40,
        "interview_grace_incomplete_ms": 80,
        "interview_grace_thinking_ms": 20000,
        "interview_no_response_s": 12,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _make_app(
    settings: Settings,
    stt: _FakeStt,
    tts: _FakeTts,
    *,
    clock: Callable[[], float] | None = None,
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
            clock=clock,
        )

    return app


def test_ws_engine_greeting_probes_state_end_and_clean_logs(
    caplog: LogCaptureFixture,
) -> None:
    """Engine speaks greeting+seed, emits state/grace_ms/turn_gap_ms, logs no text."""
    settings = _fast_settings()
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
        hold_ev = _collect_until(ws, "interview_state")
        st_hold = next(e for e in hold_ev if e.get("type") == "interview_state")
        assert st_hold["waiting_for"] == "continuation"
        assert st_hold["completeness"] == "complete"

        t1_events = _collect_until(ws, "status", stop_state="listening")
        st1 = next(e for e in t1_events if e.get("type") == "interview_state")
        assert st1["node_id"] == "overview"
        assert st1["coverage"] == 1.0
        assert st1["waiting_for"] == "answer"
        assert st1["probe_state"] in ("trade_off", "scale", "edge_case")
        lat1 = next(e for e in t1_events if e.get("type") == "latency")
        assert lat1["decision_ms"] is not None
        assert lat1["grace_ms"] is not None
        assert lat1["turn_gap_ms"] is not None

        # Client sends early "end" -> closing line + interview_end
        ws.send_json({"type": "end"})
        end_events = _collect_until(ws, "interview_end")
        end_msg = next(e for e in end_events if e.get("type") == "interview_end")
        assert end_msg["turns"] == 1
        assert end_msg["nodes_covered"] == 1

    # Logs must NEVER contain answer text or question text!
    assert secret_answer not in caplog.text
    assert "Sample Task API" not in caplog.text


def test_ws_engine_pause_merges_two_fragments_into_one_answer() -> None:
    """Two fragments within incomplete grace merge into ONE controller answer turn."""
    settings = _fast_settings(
        interview_grace_complete_ms=20,
        interview_grace_incomplete_ms=250,
    )
    stt = _FakeStt()
    tts = _FakeTts()
    client = cast(_WsTestClient, cast(object, TestClient(_make_app(settings, stt, tts))))
    token = mint_ws_token("eng-merge", TEST_SECRET, ttl_seconds=60)

    with client.websocket_connect(
        f"/ws/interview/eng-merge?token={token}",
        headers={"Origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        _collect_until(ws, "status", stop_state="listening")

        # Fragment 1 (incomplete) -> holds
        stt.emit(UtteranceComplete(text="Requests enter Express routes and", source="finalize"))
        ev1 = _collect_until(ws, "interview_state")
        st1 = next(e for e in ev1 if e.get("type") == "interview_state")
        assert st1["waiting_for"] == "continuation"
        assert st1["completeness"] == "incomplete"

        # Candidate resumes with speech_start and Fragment 2 (completes the answer)
        ws.send_json({"type": "speech_start"})
        stt.emit(
            UtteranceComplete(
                text="middleware verifies JWT before saving tasks in MongoDB.",
                source="finalize",
            )
        )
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
    settings = _fast_settings(
        interview_grace_complete_ms=20,
        interview_grace_thinking_ms=5000,
    )
    stt = _FakeStt()
    tts = _FakeTts()
    client = cast(_WsTestClient, cast(object, TestClient(_make_app(settings, stt, tts))))
    token = mint_ws_token("eng-think", TEST_SECRET, ttl_seconds=60)

    with client.websocket_connect(
        f"/ws/interview/eng-think?token={token}",
        headers={"Origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        _collect_until(ws, "status", stop_state="listening")

        # Thinking cue -> one ack_thinking, keeps holding
        stt.emit(UtteranceComplete(text="let me think", source="finalize"))
        ack_events = _collect_until(ws, "interview_state", stop_reason="ack_thinking")
        ack_st = next(e for e in ack_events if e.get("reason") == "ack_thinking")
        assert ack_st["waiting_for"] == "continuation"
        assert ack_st["completeness"] == "thinking"

        # Second thinking cue does NOT emit a second ack_thinking
        stt.emit(UtteranceComplete(text="one second", source="finalize"))
        st2_events = _collect_until(ws, "interview_state")
        assert not any(e.get("reason") == "ack_thinking" for e in st2_events)

        # Resume with explicit finish_request -> confirm_end
        stt.emit(UtteranceComplete(text="end the interview", source="finalize"))
        ce_events = _collect_until(ws, "interview_state", stop_reason="confirm_end")
        assert any(e.get("reason") == "confirm_end" for e in ce_events)

        # Confirm with yes -> interview_end
        stt.emit(UtteranceComplete(text="yes end it", source="finalize"))
        end_events = _collect_until(ws, "interview_end")
        assert any(e.get("type") == "interview_end" for e in end_events)


def test_ws_engine_silence_escalation_stages(monkeypatch: Any) -> None:
    """Silence escalation fires nudge -> repeat -> give_up after playback_ended."""
    monkeypatch.setattr(ws_handler_mod, "SILENCE_REPEAT_DELAY_S", 0.02)
    monkeypatch.setattr(ws_handler_mod, "SILENCE_GIVE_UP_DELAY_S", 0.02)
    settings = _fast_settings(interview_no_response_s=0)
    stt = _FakeStt()
    tts = _FakeTts()
    client = cast(_WsTestClient, cast(object, TestClient(_make_app(settings, stt, tts))))
    token = mint_ws_token("eng-sil", TEST_SECRET, ttl_seconds=60)

    with client.websocket_connect(
        f"/ws/interview/eng-sil?token={token}",
        headers={"Origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        _collect_until(ws, "status", stop_state="listening")

        ws.send_json({"type": "playback_ended"})
        nudge_ev = _collect_until(ws, "interview_state", stop_reason="silence_nudge")
        assert any(e.get("reason") == "silence_nudge" for e in nudge_ev)
        rep_ev = _collect_until(ws, "interview_state", stop_reason="silence_repeat")
        assert any(e.get("reason") == "silence_repeat" for e in rep_ev)
        give_ev = _collect_until(ws, "interview_state", stop_reason="silence_give_up_support")
        assert any(e.get("reason") == "silence_give_up_support" for e in give_ev)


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


def test_ws_engine_barge_in_cancels_timers_and_keeps_question_asked() -> None:
    """Barge-in clears TTS, cancels pending timers, and keeps the interrupted probe counted."""
    settings = _fast_settings(interview_grace_complete_ms=20)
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
        t1_events = _collect_until(ws, "interview_state", stop_reason="strong_deepen")
        st1 = next(e for e in t1_events if e.get("reason") == "strong_deepen")
        assert st1["probes_used"] == 1
        assert st1["tone"] == "positive"


def test_ws_engine_turn_log_off_vs_on(
    tmp_path: Path,
    monkeypatch: Any,
    caplog: LogCaptureFixture,
) -> None:
    """Dev turn log writes JSONL only when INTERVIEW_TURN_LOG=true and never logs answer text."""
    monkeypatch.chdir(tmp_path)
    secret_ans = "Unique canary answer about Express routes verifying JWT and MongoDB tasks."

    s_off = _fast_settings(interview_turn_log=False)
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

    caplog.clear()
    caplog.set_level(logging.INFO)
    s_on = _fast_settings(interview_turn_log=True)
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
