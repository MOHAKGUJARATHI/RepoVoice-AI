import asyncio
import logging
import threading
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractContextManager
from typing import Any, Protocol, Self, cast

import pytest
from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
from pydantic import SecretStr
from pytest import LogCaptureFixture
from starlette.testclient import WebSocketTestSession
from starlette.websockets import WebSocketDisconnect

from app.config import Settings, get_settings
from app.voice.stt_stream import (
    InterimTranscript,
    SttError,
    SttEvent,
    UtteranceComplete,
)
from app.voice.ws_auth import mint_ws_token
from app.voice.ws_handler import SessionRegistry, handle_interview_ws

TEST_SECRET = "stt-ws-test-secret"
VALID_ORIGIN = "http://localhost:5173"


class _WsTestClient(Protocol):
    def websocket_connect(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
    ) -> AbstractContextManager[WebSocketTestSession]: ...


class _FakeSttSession:
    def __init__(
        self,
        events: list[SttEvent] | None = None,
        *,
        emit_on_audio: list[SttEvent] | None = None,
        connect_error: Exception | None = None,
        hold_open: bool = False,
    ) -> None:
        self._queue: asyncio.Queue[SttEvent | None] = asyncio.Queue()
        for event in events or []:
            self._queue.put_nowait(event)
        self._emit_on_audio = list(emit_on_audio or [])
        if not hold_open:
            self._queue.put_nowait(None)
        self._connect_error = connect_error
        self.received_audio: list[bytes] = []
        self.finalize_count = 0
        self.finalized = threading.Event()
        self.entered = False
        self.exited = False

    async def __aenter__(self) -> Self:
        if self._connect_error is not None:
            raise self._connect_error
        self.entered = True
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.exited = True
        self._queue.put_nowait(None)

    async def send_audio(self, pcm: bytes) -> None:
        self.received_audio.append(pcm)
        for event in self._emit_on_audio:
            self._queue.put_nowait(event)
        self._emit_on_audio.clear()

    async def finalize(self) -> None:
        self.finalize_count += 1
        self.finalized.set()

    async def events(self) -> AsyncIterator[SttEvent]:
        while True:
            item = await self._queue.get()
            if item is None:
                return
            yield item


def _make_app(
    session: _FakeSttSession,
    *,
    clock: Callable[[], float] | None = None,
) -> FastAPI:
    test_app = FastAPI()
    registry = SessionRegistry()
    settings = Settings(service_token=SecretStr(TEST_SECRET), client_origin=VALID_ORIGIN)
    test_app.dependency_overrides[get_settings] = lambda: settings

    @test_app.websocket("/ws/interview/{session_id}")
    async def _ws(websocket: WebSocket, session_id: str) -> None:
        await handle_interview_ws(
            websocket=websocket,
            session_id=session_id,
            settings=settings,
            registry=registry,
            stt_factory=lambda: session,
            clock=clock,
        )

    return test_app


def test_ws_stt_forwards_audio_emits_transcript_utterance_and_latency(
    caplog: LogCaptureFixture,
) -> None:
    """STT mode emits interim transcript, utterance, thinking, latency, listening, and cleans up."""
    fake = _FakeSttSession(
        emit_on_audio=[
            InterimTranscript(text="I built"),
            UtteranceComplete(text="I built the webhook.", source="speech_final"),
        ],
        hold_open=True,
    )
    client = cast(_WsTestClient, cast(object, TestClient(_make_app(fake))))
    token = mint_ws_token("sess-stt-ok", TEST_SECRET, 60)

    with (
        caplog.at_level(logging.DEBUG),
        client.websocket_connect(
            f"/ws/interview/sess-stt-ok?token={token}",
            headers={"origin": VALID_ORIGIN},
        ) as ws,
    ):
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "status", "state": "listening"}
        ws.send_bytes(b"\x01\x02" * 320)

        assert ws.receive_json() == {"type": "transcript", "text": "I built", "final": False}
        assert ws.receive_json() == {"type": "utterance", "text": "I built the webhook."}
        assert ws.receive_json() == {"type": "status", "state": "thinking"}

        latency = cast(dict[str, Any], ws.receive_json())
        assert latency["type"] == "latency"
        assert isinstance(latency["stt_ms"], float)
        assert latency["llm_ms"] is None
        assert latency["tts_ms"] is None
        assert latency["total_ms"] is None

        assert ws.receive_json() == {"type": "status", "state": "listening"}
        ws.send_json({"type": "end"})

    assert fake.entered is True
    assert fake.exited is True
    assert len(fake.received_audio) == 1
    for record in caplog.records:
        msg = record.getMessage()
        assert "I built" not in msg
        assert "webhook" not in msg
        assert TEST_SECRET not in msg
        assert token not in msg


def test_ws_stt_connect_failure_returns_error_and_closes_1011() -> None:
    """STT connection failure sends stt_unavailable and closes with 1011."""
    fake = _FakeSttSession(connect_error=RuntimeError("boom"))
    client = cast(_WsTestClient, cast(object, TestClient(_make_app(fake))))
    token = mint_ws_token("sess-stt-fail", TEST_SECRET, 60)

    with client.websocket_connect(
        f"/ws/interview/sess-stt-fail?token={token}",
        headers={"origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "error", "code": "stt_unavailable"}
        with pytest.raises(WebSocketDisconnect) as exc_info:
            ws.receive_json()
        assert exc_info.value.code == 1011


def test_ws_stt_runtime_error_returns_error_closes_1011_and_cleans_up() -> None:
    """SttError event sends stt_unavailable, closes with 1011, and exits STT session."""
    fake = _FakeSttSession(events=[SttError(code="connection_closed")])
    client = cast(_WsTestClient, cast(object, TestClient(_make_app(fake))))
    token = mint_ws_token("sess-stt-err", TEST_SECRET, 60)

    with client.websocket_connect(
        f"/ws/interview/sess-stt-err?token={token}",
        headers={"origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "status", "state": "listening"}
        assert ws.receive_json() == {"type": "error", "code": "stt_unavailable"}
        with pytest.raises(WebSocketDisconnect) as exc_info:
            ws.receive_json()
        assert exc_info.value.code == 1011

    assert fake.exited is True


def test_ws_stt_end_of_speech_only_marks_timer() -> None:
    """In STT mode, client end_of_speech only marks TurnTimer (no loopback/status/turn end)."""
    class _ManualSttSession(_FakeSttSession):
        def emit(self, event: SttEvent) -> None:
            self._queue.put_nowait(event)

    fake = _ManualSttSession(hold_open=True)
    now_box = [10.0]
    app = _make_app(fake, clock=lambda: now_box[0])
    client = cast(_WsTestClient, cast(object, TestClient(app)))
    token = mint_ws_token("sess-stt-eos", TEST_SECRET, 60)

    with client.websocket_connect(
        f"/ws/interview/sess-stt-eos?token={token}",
        headers={"origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "status", "state": "listening"}

        ws.send_bytes(b"\x01\x02" * 320)
        ws.send_json({"type": "end_of_speech"})
        assert fake.finalized.wait(timeout=2.0)
        # Advance injectable clock deterministically instead of sleeping.
        now_box[0] = 10.05
        # Streaming continues cleanly after end_of_speech (e.g. silence padding).
        ws.send_bytes(b"\x00\x00" * 320)

        fake.emit(UtteranceComplete(text="Payment webhook verified.", source="finalize"))
        # First message must be utterance — proving end_of_speech sent no status/loopback.
        assert ws.receive_json() == {"type": "utterance", "text": "Payment webhook verified."}
        assert ws.receive_json() == {"type": "status", "state": "thinking"}
        latency = cast(dict[str, Any], ws.receive_json())
        assert latency["type"] == "latency"
        assert isinstance(latency["stt_ms"], float)
        assert latency["stt_ms"] == 50.0
        assert ws.receive_json() == {"type": "status", "state": "listening"}
        ws.send_json({"type": "end"})

    assert fake.finalize_count == 1
    assert len(fake.received_audio) == 2
    assert fake.exited is True
